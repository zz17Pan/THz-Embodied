"""Integration contract for explicit supported geometry and parent-local mount."""
import copy

import numpy as np
import pytest

from thz_embodied.config import preset, validate_config
from thz_embodied.robot_geometry import default_mount, default_robot, mount_pose, ROBOT_IDS
from thz_embodied.world import World, rotation_z, ray_targets


def config_v2():
    c = preset()
    c["schema"] = "thz-embodied-config-v2"
    assert "mount_m" not in c["world"] and "load" not in c["world"]
    c["world"].update(rx_mount=default_mount(), robot=default_robot())
    c["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "common",
                  "common_phase_rad": 0., "hardware_phase_std_rad": 0.}
    c["rf"].update(phase_rate_radps=0., delay_skew_s=0.)
    return c


@pytest.mark.parametrize("parent", ["base", "carriage"])
def test_explicit_installation_pose_velocity_and_rays(parent):
    c = config_v2()
    c["world"]["rx_mount"]["parent"] = parent
    c["world"]["rx_mount"]["rotation_matrix"] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    world = World(c)
    for t in (.7, 6.75, 9.75, 13., 18., 23.5):
        snap = world.at(t)
        reference, rot = mount_pose(c["world"]["rx_mount"], snap.root, rotation_z(snap.heading), snap.lift)
        np.testing.assert_allclose(snap.rx_reference, reference, atol=1e-14)
        np.testing.assert_allclose(snap.rx_rotation_world, rot, atol=1e-14)
        np.testing.assert_allclose(snap.rx, world.rx_local @ rot.T+reference, atol=1e-14)
        eps = 1e-6
        v = (world.at(t+eps).rx_reference-world.at(t-eps).rx_reference)/(2*eps)
        np.testing.assert_allclose(snap.rx_reference_velocity, v, atol=1e-6)
        np.testing.assert_allclose(ray_targets(snap), reference+world.rx_local @ rot.T, atol=1e-14)
        assert world.robot_ids == ROBOT_IDS
        assert world.part_roles[10] == "pallet_deck"


def test_cargo_intervention_preserves_installation_and_geometry_identity_changes():
    c = config_v2()
    a = World(c)
    c["world"]["robot"]["cargo"] = False
    b = World(c)
    assert a.geometry_id != b.geometry_id
    for t in (0., 6.75, 13.7, 23.5):
        p, q = a.at(t), b.at(t)
        for field in ("rx", "rx_reference", "rx_reference_velocity", "rx_rotation_world"):
            np.testing.assert_array_equal(getattr(p, field), getattr(q, field))
        assert 6 in {box[0] for box in p.boxes} and 6 not in {box[0] for box in q.boxes}
        assert {10, 11, 12, 13} <= {box[0] for box in q.boxes}


def test_v2_requires_explicit_phase_and_rejects_old_mount_semantics():
    c = config_v2()
    assert validate_config(c) == c
    old_mount = copy.deepcopy(c)
    old_mount["world"]["mount_m"] = [0., 0., 1.1]
    with pytest.raises(ValueError):
        validate_config(old_mount)
    del c["phase"]
    with pytest.raises(ValueError, match="phase"):
        validate_config(c)


def test_v2_roles_all_robot_parts_remain_in_reference_aisle():
    world = World(config_v2())
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    for t in np.linspace(0, 24, 49):
        for ident, center, size, rot in world.at(float(t)).boxes:
            if ident in world.robot_ids:
                vertices = (corners*size) @ rot.T+center
                assert vertices[:, 0].min() > -1.8 and vertices[:, 0].max() < 3.3
