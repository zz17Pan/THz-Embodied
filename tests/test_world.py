import copy
import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.world import World, rotation_z, segment_box_hit, visibility


def test_shared_geometry_and_sampling():
    cfg = preset("quickstart")
    world = World(cfg)
    snap = world.at(0.7)
    mount = cfg["world"]["rx_mount"]
    offset = np.array([.45, 0., .74+snap.lift])+mount["translation_m"]
    expected = (world.rx_local @ np.asarray(mount["rotation_matrix"]).T + offset) @ rotation_z(snap.heading).T + snap.root
    np.testing.assert_allclose(snap.rx, expected)
    eps = 1e-5
    np.testing.assert_allclose((world.at(0.7+eps).root-world.at(0.7-eps).root)/(2*eps), snap.velocity, atol=1e-8)
    cfg2 = copy.deepcopy(cfg)
    cfg2["sampling"]["frames"] = 21
    np.testing.assert_array_equal(World(cfg2).at(0.7).rx, snap.rx)
    assert len(np.unique(snap.rx, axis=0)) == 4
    with pytest.raises(ValueError):
        world.tx[0, 0] = 9


def test_segment_and_cache():
    assert segment_box_hit(np.array([-2., 0, 0]), np.array([2., 0, 0]), np.zeros(3), np.ones(3), np.eye(3)) == pytest.approx(.375)
    assert segment_box_hit(np.array([-2., 2, 0]), np.array([2., 2, 0]), np.zeros(3), np.ones(3), np.eye(3)) is None
    world = World(preset("quickstart"))
    snap = world.at(0)
    result = visibility(world, snap)
    tx = world.tx.reshape(len(world.centers),1,-1,3)
    weights = 1/np.sum((snap.rx[None,:,None,:]-tx)**2, axis=-1)
    np.testing.assert_allclose(result["eta"], (weights*(result["hit"] == -1)).sum((1,2))/weights.sum((1,2)))
    with pytest.raises(ValueError, match="cache"):
        visibility(world, snap, cache={**result, "geometry_id": "wrong"})


def test_reject_bad_config_and_motion_bounds():
    cfg = preset("quickstart")
    for time in np.linspace(0, 24, 241):
        snap = World(cfg).at(time)
        assert np.linalg.norm(snap.velocity) <= cfg["world"]["speed_mps"] + 1e-9
        assert abs(snap.yaw_rate) <= cfg["world"]["turn_rate_radps"] + 1e-9
    cfg["array"]["rx_shape"] = [0, 2]
    with pytest.raises(ValueError):
        World(cfg)


def test_reference_motion_clearance_lift_and_rotation():
    c = preset()
    world = World(c)
    for t in np.linspace(0,24,97):
        s = world.at(float(t))
        eps = 1e-5
        if t > eps:
            lift_rate = (world.at(t+eps).lift-world.at(t-eps).lift)/(2*eps)
            assert abs(lift_rate) <= c["world"]["lift_rate_mps"]+1e-7
        # Racks occupy x <= -1.8 or x >= 3.3; all robot vertices stay in aisle.
        for ident,p,size,r in s.boxes:
            if ident in world.robot_ids:
                corners = np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])*size
                vertices = corners@r.T+p
                assert vertices[:,0].min() > -1.8
                assert vertices[:,0].max() < 3.3
        distances = np.linalg.norm(s.rx[:,None]-s.rx[None,:],axis=-1)
        np.testing.assert_allclose(distances,np.linalg.norm(world.rx_local[:,None]-world.rx_local[None,:],axis=-1),atol=1e-14)
    np.testing.assert_allclose(world.at(25).root,c["world"]["root_start_m"])


@pytest.mark.parametrize("mount", [[0., 0., 1.1], [.2, .1, 1.1]])
def test_rx_reference_analytic_velocity_matches_independent_difference(mount):
    c = preset()
    # Preserve the same base-frame zero-lift offset using parent-local syntax.
    c["world"]["rx_mount"]["translation_m"] = (np.asarray(mount)-[.45, 0., .74]).tolist()
    world = World(c)
    w = c["world"]
    travel = 1.5*w["route_length_m"]/w["speed_mps"]
    lifting = 1.5*w["lift_height_m"]/w["lift_rate_mps"]
    turning = 1.5*np.pi/w["turn_rate_radps"]
    end = 2*travel+lifting+turning
    # Include all boundaries, each motion interior and the final stationary state.
    times = [0., .7, travel, travel+lifting/2, travel+lifting,
             travel+lifting+turning/2, travel+lifting+turning,
             travel+lifting+turning+.7, end, end+1]
    for time in times:
        snap = world.at(time)
        np.testing.assert_allclose(snap.rx_reference, snap.rx.mean(axis=0), atol=1e-14)
        np.testing.assert_array_equal(snap.root_velocity, snap.velocity)
        # At segment boundaries a centered derivative straddles two cubics.
        eps = 1e-6
        left, right = max(0., time-eps), time+eps
        numerical = (world.at(right).rx.mean(axis=0)-world.at(left).rx.mean(axis=0))/(right-left)
        np.testing.assert_allclose(snap.rx_reference_velocity, numerical, atol=1e-6)
        lift_numerical = (world.at(right).lift-world.at(left).lift)/(right-left)
        assert snap.lift_rate == pytest.approx(lift_numerical, abs=1e-6)
        with pytest.raises(ValueError):
            snap.rx_reference_velocity[0] = 123.
    mid_lift = world.at(travel+lifting/2)
    np.testing.assert_array_equal(mid_lift.root_velocity, np.zeros(3))
    np.testing.assert_allclose(mid_lift.rx_reference_velocity, [0., 0., w["lift_rate_mps"]], atol=1e-14)
    mid_turn = world.at(travel+lifting+turning/2)
    # heading = pi/2, yaw rate peaks. z x Rz(pi/2)*mount = [-mx,-my,0].
    np.testing.assert_allclose(mid_turn.rx_reference_velocity,
                               [-w["turn_rate_radps"]*mount[0], -w["turn_rate_radps"]*mount[1], 0.], atol=1e-14)
    c["sampling"].update(frames=7, dt_s=.25)
    np.testing.assert_array_equal(World(c).at(travel+lifting/2).rx_reference_velocity,
                                  mid_lift.rx_reference_velocity)
