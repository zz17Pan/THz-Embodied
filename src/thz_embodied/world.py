"""Z-up world geometry for arrays, visibility and continuous-time sensors.

The uniform planar arrays use centred coordinates with x varying fastest. Smoothstep primitives determine motion speed and duration."""
from dataclasses import dataclass
import numpy as np
from .config import C0, digest, validate_config, array_spacing
from .motion import primitive_durations, path_state
from .robot_geometry import (robot_parts, mount_pose, mount_offset, receiver_elements,
                             PART_ROLES, ROBOT_IDS, GEOMETRY_RULE)

RAY_RULE = "tx-rx-pair-v1-open-target-16eps32"


def ray_target_inset_m(origin, target):
    """Compute the open-target roundoff guard in metres.

    Bullet uses float32 coordinates. The guard is sixteen float32 epsilons times the largest coordinate or segment scale. Intersections before the guard block the ray."""
    o, t = np.asarray(origin, dtype=float), np.asarray(target, dtype=float)
    if o.shape != (3,) or t.shape != (3,) or not np.all(np.isfinite([o, t])):
        raise ValueError("ray endpoints must be finite 3-vectors")
    distance = float(np.linalg.norm(t-o))
    inset = 16*np.finfo(np.float32).eps*max(1., float(np.max(np.abs([o, t]))), distance)
    if distance <= 2*inset:
        raise ValueError("ray is too short for float32 endpoint resolution")
    return float(inset)


def frozen(a):
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def upa(shape, spacing):
    nz, nx = shape
    dz, dx = spacing
    x, z = np.meshgrid((np.arange(nx)-(nx-1)/2)*dx, (np.arange(nz)-(nz-1)/2)*dz)
    return np.stack([x.ravel(), np.zeros(nx*nz), z.ravel()], axis=1)


@dataclass(frozen=True)
class Snapshot:
    time: float
    root: np.ndarray
    root_velocity: np.ndarray
    heading: float
    yaw_rate: float
    lift: float
    task: int
    rx: np.ndarray
    boxes: tuple
    rx_reference: np.ndarray
    rx_reference_velocity: np.ndarray
    lift_rate: float
    rx_rotation_world: np.ndarray

    @property
    def velocity(self):
        """Chassis translation velocity in world coordinates."""
        return self.root_velocity


def smooth(t, duration):
    u = np.clip(t/duration, 0, 1)
    return u*u*(3-2*u), (6*u*(1-u)/duration if 0 < t < duration else 0.)


class World:
    def __init__(self, config, *, streaming=False):
        self.config = validate_config(config, streaming=streaming)
        a, w, rf = (self.config[n] for n in ("array", "world", "rf"))
        center_spacing, spacing = array_spacing(a, rf["fc_hz"])
        centers = upa(a["bs_shape"], center_spacing) + a["bs_center_m"]
        local = upa(a["tx_shape"], spacing)
        self.centers = frozen(centers)
        self.tx = frozen((centers[:, None, :] + local[None, :, :]).reshape(-1, 3))
        self.tx_ids = frozen(np.repeat(np.arange(len(centers)), len(local)))
        self.rx_local = frozen(upa(a["rx_shape"], spacing))
        self.modern = self.config["schema"] == "thz-embodied-config-v2"
        self.robot_ids = ROBOT_IDS if self.modern else frozenset((1, 2, 3, 4, 5, 6))
        self.part_roles = dict(PART_ROLES)
        rules = {"world": "world-v2", "robot": GEOMETRY_RULE, "roles": PART_ROLES} if self.modern else "world-v1"
        layout = w.get("layout", "open-aisle")
        fixtures = {"rack-end": ([.46, 1.48, 1.05], [.32, .62, 2.10]),
                    "pallet-stack": ([1.22, 1.10, .80], [.90, .65, 1.60])}
        self.fixtures = ()
        if layout in fixtures:
            center, size = fixtures[layout]
            self.fixtures = ((15, frozen(center), frozen(size), frozen(np.eye(3))),)
            self.part_roles[15] = layout
        self.geometry_id = digest({"array": a, "world": w, "fc": rf["fc_hz"], "rules": rules,
                                   "ray_rule": RAY_RULE})

    def at(self, time):
        if not np.isfinite(time) or time < 0:
            raise ValueError("time must be finite nonnegative")
        w = self.config["world"]
        length = w["route_length_m"]
        durations = primitive_durations(w)
        travel, turn, lift_duration = (durations[key] for key in ("travel_out_s", "turn_s", "lift_s"))
        heading, rate, lift, lift_rate = 0., 0., 0., 0.
        u, du = 1., 0.
        if time <= travel:
            u, du = smooth(time, travel)
            task = 0
        elif time <= travel+lift_duration:
            h, dh = smooth(time-travel, lift_duration)
            lift, lift_rate = w["lift_height_m"]*h, w["lift_height_m"]*dh
            task = 1
        elif time <= travel+lift_duration+turn:
            h, dh = smooth(time-travel-lift_duration, turn)
            heading, rate = np.pi*h, np.pi*dh
            lift, task = w["lift_height_m"], 2
        else:
            v, dv = smooth(time-travel-lift_duration-turn, travel)
            u, du = 1-v, -dv
            heading, lift, task = np.pi, w["lift_height_m"], (3 if dv else 4)
        displacement, velocity, tangent, steering = path_state(w.get("route", "straight"), length, u, du)
        root = np.asarray(w["root_start_m"]) + displacement
        heading += tangent
        rate += steering
        rot = rotation_z(heading)
        if self.modern:
            mount = w["rx_mount"]
            rx_reference, rx_rotation = mount_pose(mount, root, rot, lift)
            rx = receiver_elements(rx_reference, rx_rotation, self.rx_local)
            offset = rot @ mount_offset(mount, lift)
            parent_lift_rate = lift_rate if mount["parent"] == "carriage" else 0.
            rx_reference_velocity = (velocity + rate*np.cross([0., 0., 1.], offset)
                                     + np.array([0., 0., parent_lift_rate]))
        else:
            # This schema stores mount offsets in base coordinates.
            rx_rotation = rot
            rx = (self.rx_local + w["mount_m"]) @ rot.T + root
            rx[:, 2] += lift
            rotated_mount = np.asarray(w["mount_m"]) @ rot.T
            rx_reference = root + rotated_mount + np.array([0., 0., lift])
            rx_reference_velocity = (velocity + rate*np.cross([0., 0., 1.], rotated_mount)
                                     + np.array([0., 0., lift_rate]))
        # Original procedural proxy roles; explicit development dimensions.
        specs = [(1, [0, 0, .2], [1., .65, .4]),
                 (2, [.35, 0, .8], [.12, .5, 1.2]),
                 (3, [.38, 0, .6+lift], [.1, .6, .2]),
                 (4, [.65, -.2, .5+lift], [.6, .08, .06]),
                 (5, [.65, .2, .5+lift], [.6, .08, .06])]
        if self.modern:
            specs = [(p.ident, p.center, p.size) for p in robot_parts(w["robot"], lift)]
        elif w["load"]:
            specs.append((6, [0, -.45, .95+lift], [.7, .35, .65]))
        boxes = [(i, frozen(np.asarray(p) @ rot.T+root), frozen(size), frozen(rot)) for i, p, size in specs]
        # Procedural warehouse racks; root route remains within the open aisle.
        boxes += [(7, frozen([-2, 3.5, 1]), frozen([.4, 5, 2]), frozen(np.eye(3))),
                  (8, frozen([3.5, 3.5, 1]), frozen([.4, 5, 2]), frozen(np.eye(3)))]
        return Snapshot(float(time), frozen(root), frozen(velocity), heading, rate, lift, task,
                        frozen(rx), tuple(boxes)+self.fixtures, frozen(rx_reference),
                        frozen(rx_reference_velocity), lift_rate, frozen(rx_rotation))


def segment_box_hit(origin, target, center, size, rotation):
    inset = ray_target_inset_m(origin, target)
    distance = float(np.linalg.norm(np.asarray(target)-np.asarray(origin)))
    p = (np.asarray(origin)-center) @ rotation
    d = (np.asarray(target)-np.asarray(origin)) @ rotation
    lo, hi = 0., 1.
    for axis in range(3):
        if abs(d[axis]) < 1e-14:
            if abs(p[axis]) > size[axis]/2:
                return None
        else:
            a, b = sorted(((-size[axis]/2-p[axis])/d[axis], (size[axis]/2-p[axis])/d[axis]))
            lo, hi = max(lo, a), min(hi, b)
            if lo > hi:
                return None
    return lo if hi > 1e-8 and lo < 1-inset/distance else None


def ray_targets(snapshot):
    """Physical Rx endpoints in element order."""
    return snapshot.rx


def box_entry(origin, delta, half_size):
    """Slab entry fractions for broadcast local segments, infinity for misses."""
    parallel = abs(delta) < 1e-14
    safe = np.where(parallel, 1., delta)
    a, b = (-half_size-origin)/safe, (half_size-origin)/safe
    lo = np.maximum(0., np.max(np.where(parallel, -np.inf, np.minimum(a,b)), axis=-1))
    hi = np.minimum(1., np.min(np.where(parallel, np.inf, np.maximum(a,b)), axis=-1))
    missed = np.any(parallel & (abs(origin) > half_size), axis=-1)
    return np.where((lo <= hi) & (hi > 1e-8) & ~missed, lo, np.inf)


def pair_geometry(world, snap):
    tx = world.tx.reshape(len(world.centers), 1, -1, 3)
    rx = snap.rx[None, :, None, :]
    distance = np.linalg.norm(rx-tx, axis=-1)
    scale = np.maximum(np.max(abs(tx),axis=-1), np.max(abs(rx),axis=-1))
    inset = 16*np.finfo(np.float32).eps*np.maximum(1., np.maximum(scale, distance))
    if np.any(distance <= 2*inset) or not np.all(np.isfinite(distance)):
        raise ValueError("invalid physical ray endpoints")
    return tx, rx, distance, 1-inset/distance


def retained_energy(mask, distance):
    weights = 1./np.square(distance)
    reference = weights.sum(axis=(1,2))
    if not np.all(np.isfinite(reference) & (reference > 0)):
        raise ValueError("invalid unobstructed reference energy")
    return (weights * mask).sum(axis=(1,2))/reference


def visibility(world, snapshot, cache=None, backend=None):
    tx, rx, distance, limit = pair_geometry(world, snapshot)
    identity = digest([world.geometry_id, RAY_RULE, snapshot.time, world.tx.tolist(),
                       snapshot.rx.tolist(), [[i,p.tolist(),s.tolist(),r.tolist()]
                       for i,p,s,r in snapshot.boxes]])
    if cache is not None:
        if cache.get("geometry_id") != identity:
            raise ValueError("visibility cache geometry mismatch")
        hit = np.asarray(cache["hit"])
        mask = np.asarray(cache["B"])
        if (hit.shape != distance.shape or hit.dtype.kind != "i" or
                not np.isin(hit, [-1]+[b[0] for b in snapshot.boxes]).all() or
                mask.dtype != bool or not np.array_equal(mask,hit == -1) or
                not np.array_equal(cache["eta"], retained_energy(mask, distance))):
            raise ValueError("visibility cache data mismatch")
    elif backend is not None:
        hit = backend.cast_pairs(tx, rx, limit)
    else:
        hit = np.full(distance.shape, -1, dtype=np.int16)
        closest = limit.copy()
        for ident, center, size, rotation in sorted(snapshot.boxes, key=lambda b:b[0]):
            origin = (tx-center) @ rotation
            delta = (rx-tx) @ rotation
            entry = box_entry(origin, delta, size/2)
            nearer = entry < closest
            hit[nearer], closest[nearer] = ident, entry[nearer]
    mask = hit == -1
    return {"eta": retained_energy(mask, distance), "hit": hit, "B": mask,
            "geometry_id": identity, "ray_origin": world.tx, "ray_target": snapshot.rx}
