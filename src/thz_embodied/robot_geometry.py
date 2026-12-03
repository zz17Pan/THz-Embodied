"""Procedural forklift geometry in metres, with +x forward, +y left and +z up.

Oriented boxes represent the opaque parts. The three pallet runners leave spaces for the forks, which touch the deck underside."""
from dataclasses import dataclass

import numpy as np

ROBOT_SCHEMA = "thz-forklift-proxy-v2"
GEOMETRY_RULE = "supported-forklift-v2"
CARRIAGE_ORIGIN_M = (.45, 0., .74)  # Base coordinates at zero lift.
PART_ROLES = {1: "chassis", 2: "mast", 3: "carriage", 4: "fork_right",
              5: "fork_left", 6: "cargo", 7: "rack_left", 8: "rack_right",
              9: "antenna_bracket", 10: "pallet_deck", 11: "pallet_runner_right",
              12: "pallet_runner_center", 13: "pallet_runner_left"}
ROBOT_IDS = frozenset(PART_ROLES)-{7, 8}


def default_robot():
    return {"schema": ROBOT_SCHEMA, "pallet": True, "cargo": True,
            "cargo_size_m": [.54, .60, .65]}


def default_mount():
    # The vertical dielectric carrier extends above the bracket (see GEOMETRY.md).
    return {"parent": "carriage", "translation_m": [0., -.32, .311749481145],
            "rotation_matrix": np.eye(3).tolist()}


def _array(value, shape, name):
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "fiu" or not np.all(np.isfinite(raw)):
        raise ValueError("invalid " + name)
    return np.array(raw, dtype=float, copy=True)


def rotation(value):
    r = _array(value, (3, 3), "rotation")
    if not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-12) or not np.isclose(
            np.linalg.det(r), 1., rtol=0, atol=1e-12):
        raise ValueError("rotation must belong to SO(3)")
    return r


def validate_mount(mount):
    if (not isinstance(mount, dict) or set(mount) != {"parent", "translation_m", "rotation_matrix"}
            or mount["parent"] not in ("base", "carriage")):
        raise ValueError("invalid receiver mount")
    _array(mount["translation_m"], (3,), "mount translation")
    rotation(mount["rotation_matrix"])


def validate_robot(robot):
    if (not isinstance(robot, dict) or set(robot) != {"schema", "pallet", "cargo", "cargo_size_m"}
            or robot["schema"] != ROBOT_SCHEMA):
        raise ValueError("invalid robot geometry schema")
    if type(robot["pallet"]) is not bool or type(robot["cargo"]) is not bool:
        raise ValueError("pallet/cargo presence must be boolean")
    if robot["cargo"] and not robot["pallet"]:
        raise ValueError("cargo requires supporting pallet")
    size = _array(robot["cargo_size_m"], (3,), "cargo size")
    if np.any(size <= 0) or size[0] > .60 or size[1] > .72:
        raise ValueError("cargo must have positive size and fit the pallet footprint")


def _lift(value):
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, float, np.integer, np.floating)) or
            not np.isfinite(value) or value < 0):
        raise ValueError("lift must be finite nonnegative")
    return float(value)


@dataclass(frozen=True)
class Part:
    ident: int
    role: str
    center: np.ndarray
    size: np.ndarray
    parent: str


def receiver_carrier(lift):
    """Return the RF-transparent array board in body coordinates, in metres.

    The front face is at y = −0.32 m. The reference aperture fits within the 4 mm width and 3.5 mm height as the carriage moves."""
    return Part(14, "dielectric_array_carrier", np.array([.45,-.319,1.05175+_lift(lift)]),
                np.array([.004,.002,.0035]), "carriage")


def robot_parts(robot, lift):
    """Part boxes in base axes; carriage-origin translation already composed."""
    validate_robot(robot)
    lift = _lift(lift)
    # The part bounds follow the pallet and board support dimensions.
    specs = [
        (1, [-.105, 0., .2], [.79, .65, .4], "base"),
        (2, [.35, 0., 1.], [.12, .50, 1.2], "base"),
        (3, [.45, 0., .74], [.08, .60, .62], "carriage"),
        (4, [.82, -.20, .50], [.66, .08, .06], "carriage"),
        (5, [.82, .20, .50], [.66, .08, .06], "carriage"),
        (9, [.45, -.31, 1.03], [.04, .02, .04], "carriage"),
    ]
    if robot["pallet"]:
        specs.append((10, [.80, 0., .55], [.60, .72, .04], "carriage"))
        for ident, y in ((11, -.32), (12, 0.), (13, .32)):
            specs.append((ident, [.80, y, .465], [.60, .08, .13], "carriage"))
    if robot["cargo"]:
        size = np.asarray(robot["cargo_size_m"], dtype=float)
        specs.append((6, [.80, 0., .57+size[2]/2], size, "carriage"))
    result = []
    for ident, center, size, parent in sorted(specs):
        p, dimensions = np.array(center, dtype=float), np.array(size, dtype=float)
        if parent == "carriage":
            p[2] += lift
        p.setflags(write=False)
        dimensions.setflags(write=False)
        result.append(Part(ident, PART_ROLES[ident], p, dimensions, parent))
    return tuple(result)


def mount_offset(mount, lift):
    """Return reference offset in base axes; translation_m is parent-local."""
    validate_mount(mount)
    lift = _lift(lift)
    offset = np.array(mount["translation_m"], dtype=float)
    if mount["parent"] == "carriage":
        offset += CARRIAGE_ORIGIN_M
        offset[2] += lift
    return offset


def mount_pose(mount, root_world_m, body_rotation_world, lift):
    """Explicit physical pose composition, without reading a trajectory or time."""
    root = _array(root_world_m, (3,), "root position")
    body = rotation(body_rotation_world)
    offset = mount_offset(mount, lift)
    return root + body @ offset, body @ rotation(mount["rotation_matrix"])


def receiver_elements(reference_world_m, rotation_world, local_elements_m):
    """Place the local receiver elements at the supplied reference position and orientation."""
    reference = _array(reference_world_m, (3,), "receiver reference")
    r = rotation(rotation_world)
    local = np.asarray(local_elements_m)
    if local.ndim != 2 or local.shape[0] == 0 or local.shape[1] != 3:
        raise ValueError("local receiver elements must have shape [N,3]")
    local = _array(local, local.shape, "local receiver elements")
    return local @ r.T + reference
