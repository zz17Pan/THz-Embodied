"""Physical support and installation contracts for the new procedural proxy."""
import copy
import itertools

import numpy as np
import pytest


def api():
    import importlib.util
    assert importlib.util.find_spec("thz_embodied.robot_geometry") is not None, "robot geometry contract missing"
    from thz_embodied import robot_geometry
    return robot_geometry


def bounds(part):
    return part.center - part.size/2, part.center + part.size/2


def overlap(a, b):
    alo, ahi = bounds(a)
    blo, bhi = bounds(b)
    return np.maximum(0., np.minimum(ahi, bhi)-np.maximum(alo, blo))


@pytest.mark.parametrize("lift", [0., .3, .6])
def test_forks_support_pallet_cargo_contacts_deck_and_no_solid_penetration(lift):
    g = api()
    parts = g.robot_parts(g.default_robot(), lift)
    by_id = {p.ident: p for p in parts}
    assert len(by_id) == len(parts)
    assert not {7, 8} & set(by_id)  # These IDs belong to the racks.
    deck, cargo = by_id[10], by_id[6]
    for fork_id in (4, 5):
        fork = by_id[fork_id]
        assert np.prod(overlap(fork, deck)[:2]) > .03
        assert bounds(fork)[1][2] == pytest.approx(bounds(deck)[0][2], abs=1e-14)
        for support_id in (11, 12, 13):
            assert np.prod(overlap(fork, by_id[support_id])) == 0
    assert bounds(cargo)[0][2] == pytest.approx(bounds(deck)[1][2], abs=1e-14)
    assert np.all(bounds(cargo)[0][:2] >= bounds(deck)[0][:2])
    assert np.all(bounds(cargo)[1][:2] <= bounds(deck)[1][:2])
    for a, b in itertools.combinations(parts, 2):
        assert np.prod(overlap(a, b)) < 1e-15, (a.role, b.role)


def test_pallet_and_cargo_are_independent_and_invalid_support_is_rejected():
    g = api()
    robot = g.default_robot()
    robot["cargo"] = False
    ids = {p.ident for p in g.robot_parts(robot, 0)}
    assert 6 not in ids and {10, 11, 12, 13} <= ids
    robot["pallet"] = False
    assert not {6, 10, 11, 12, 13} & {p.ident for p in g.robot_parts(robot, 0)}
    robot["cargo"] = True
    with pytest.raises(ValueError, match="pallet"):
        g.robot_parts(robot, 0)


@pytest.mark.parametrize("time_case", [(0., 0.), (0., .6), (np.pi/2, .6), (np.pi, .6)])
def test_mount_on_supported_carrier_above_bracket_and_rigid_geometry(time_case):
    g = api()
    yaw, lift = time_case
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    root = np.array([1.25, 3., 0.])
    local = np.array([[-.00025, 0., -.00025], [.00025, 0., -.00025],
                      [-.00025, 0., .00025], [.00025, 0., .00025]])
    reference, orientation = g.mount_pose(g.default_mount(), root, rot, lift)
    rx = g.receiver_elements(reference, orientation, local)
    np.testing.assert_allclose(reference, root + rot @ np.array([.45, -.32, 1.051749481145+lift]))
    np.testing.assert_allclose(rx.mean(axis=0), reference, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(rx[:, None]-rx[None], axis=-1),
                               np.linalg.norm(local[:, None]-local[None], axis=-1), atol=1e-14)
    body_rx = (rx-root) @ rot
    parts = g.robot_parts(g.default_robot(), lift)
    bracket = next(p for p in parts if p.role == "antenna_bracket")
    lo, hi = bounds(bracket)
    np.testing.assert_allclose(body_rx[:, 1], lo[1], atol=1e-14)
    assert np.all(body_rx[:, [0, 2]] > lo[[0, 2]])
    assert np.all(body_rx[:, 0] < hi[0])
    assert np.all(body_rx[:, 2] > hi[2])
    carrier = g.receiver_carrier(lift)
    bottom, top = bounds(carrier)
    np.testing.assert_allclose(bottom[2], hi[2], atol=1e-14)
    assert np.all(bottom[:2] >= lo[:2]-1e-14) and np.all(top[:2] <= hi[:2]+1e-14)
    assert np.all(body_rx[:, 2] < top[2])
    for p in parts:
        lo, hi = bounds(p)
        assert not np.any(np.all((body_rx > lo+1e-12) & (body_rx < hi-1e-12), axis=1)), p.role


def test_mount_pose_has_no_cargo_input_and_base_does_not_lift():
    g = api()
    mount = g.default_mount()
    r0, _ = g.mount_pose(mount, [0., 0., 0.], np.eye(3), 0.)
    r1, _ = g.mount_pose(mount, [0., 0., 0.], np.eye(3), .6)
    np.testing.assert_allclose(r1-r0, [0., 0., .6])
    mount["parent"] = "base"
    b0, _ = g.mount_pose(mount, [0., 0., 0.], np.eye(3), 0.)
    b1, _ = g.mount_pose(mount, [0., 0., 0.], np.eye(3), .6)
    np.testing.assert_array_equal(b0, b1)
    robot = g.default_robot()
    before = {p.ident: p for p in g.robot_parts(robot, 0)}
    robot["cargo_size_m"][2] = 1.2
    after = {p.ident: p for p in g.robot_parts(robot, 0)}
    for ident in before.keys()-{6}:
        np.testing.assert_array_equal(before[ident].center, after[ident].center)
        np.testing.assert_array_equal(before[ident].size, after[ident].size)


@pytest.mark.parametrize("bad", [np.diag([1., 1., -1.]), np.diag([1., 2., 1.]),
                                  np.full((3, 3), np.nan), np.ones((2, 2))])
def test_invalid_installation_rotation_rejected(bad):
    g = api()
    mount = g.default_mount()
    mount["rotation_matrix"] = bad.tolist()
    with pytest.raises(ValueError, match="rotation"):
        g.mount_pose(mount, [0., 0., 0.], np.eye(3), 0.)


def test_static_extrinsic_composition_and_input_isolation():
    g = api()
    mount = g.default_mount()
    mount["rotation_matrix"] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    original = copy.deepcopy(mount)
    ref, rot = g.mount_pose(mount, [0., 0., 0.], np.diag([-1., -1., 1.]), .2)
    expected = np.diag([-1., -1., 1.]) @ np.asarray(mount["rotation_matrix"])
    np.testing.assert_array_equal(rot, expected)
    local = np.array([[-.1, 0., 0.], [.1, 0., 0.]])
    np.testing.assert_allclose(g.receiver_elements(ref, rot, local), local @ expected.T+ref)
    assert mount == original


@pytest.mark.parametrize("change", ["overhang", "negative", "boolean", "unknown"])
def test_invalid_robot_dimensions_and_fields_rejected(change):
    g = api()
    robot = g.default_robot()
    if change == "overhang":
        robot["cargo_size_m"][0] = 2.
    elif change == "negative":
        robot["cargo_size_m"][2] = -.1
    elif change == "boolean":
        robot["pallet"] = 1
    else:
        robot["hidden"] = True
    with pytest.raises(ValueError):
        g.robot_parts(robot, 0.)
