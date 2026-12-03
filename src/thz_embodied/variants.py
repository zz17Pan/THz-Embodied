"""Small physical recipes and public-only paired arrival-delay variants."""
import copy
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from .clocks import delivery_frames, shift_arrivals
from .config import canonical, digest, load_config, validate_config
from .motion import primitive_durations, ROUTES
from .observations import ObservationReader, EVENT_FIELDS, validate_arrays, validate_observations

MOTION_FIELDS = ("root_start_m", "route_length_m", "speed_mps", "turn_rate_radps",
                 "lift_height_m", "lift_rate_mps")


def _numbers(value):
    """Canonical SI numbers for identity, including signed zero in nested mounts."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_numbers(v) for v in value]
    if type(value) in (int, float):
        return float(value) if value != 0 else 0.0
    return value


def trajectory_record(config, *, historical=False):
    """Identify a receiver trajectory by its chassis motion, route and fixed mount. Payload and radio settings may vary within a trajectory group."""
    world = config["world"]
    motion = {key: copy.deepcopy(world[key]) for key in MOTION_FIELDS}
    # Normalize numeric recipe representations (e.g. 3 and 3.0).
    motion = {key: ([float(x) for x in value] if isinstance(value, list) else float(value))
              for key, value in motion.items()}
    if world.get("route", "straight") != "straight":
        motion["route"] = world["route"]
        motion["angle_rad"] = ROUTES[world["route"]][1]
    mount = world.get("rx_mount", {"legacy_mount_m": world.get("mount_m")})
    physical = {"motion": motion, "mount": copy.deepcopy(mount)}
    rule = "smoothstep_receiver_parent_v1" if historical else "smoothstep_receiver_parent_v2"
    if not historical:
        physical = _numbers(physical)
    return {"rule": rule, "physical_config": physical,
            "fingerprint": digest([rule, physical]),
            "durations": primitive_durations(world)}


def physical_parent(config, *, group_id=None, **motion_changes):
    """Build a complete-task recipe and assign its physical trajectory group. Use the parent ID to keep related episodes in the same training, validation or test split."""
    if set(motion_changes) - (set(MOTION_FIELDS) | {"route"}):
        raise ValueError("only explicit physical motion parameters may define a parent")
    c = load_config(config)
    if "route" in motion_changes and "route_length_m" not in motion_changes:
        route = motion_changes["route"]
        if route not in ROUTES:
            raise ValueError("unsupported world.route")
        motion_changes["route_length_m"] = ROUTES[route][0]
    c["world"].update(copy.deepcopy(motion_changes))
    c["sampling"] = {"dt_s": c["sampling"]["dt_s"], "window": "complete_task"}
    c.setdefault("storage", {"channel_chunk_frames": 1})
    if group_id is not None:
        c["parent_id"] = group_id
    if c["schema"] == "thz-embodied-config-v1" and group_id is None:
        c["parent_id"] = "motion-" + trajectory_record(c)["fingerprint"]
    return validate_config(c, streaming=True)


def delayed_arrays(observations, additional_delay_s):
    """Add a nonnegative delay to received events, bin their first deliveries and keep arrivals within the observation window."""
    if (type(additional_delay_s) not in (int, float) or
            not np.isfinite(additional_delay_s) or additional_delay_s < 0):
        raise ValueError("additional delay must be finite nonnegative seconds")
    result = {key: value.copy() for key, value in observations.items()}
    times = result["time_s"]
    arrival = shift_arrivals(times, result["event_arrival_s"], additional_delay_s)
    if not np.all(np.isfinite(arrival)):
        raise ValueError("delayed arrival overflow")
    frame = delivery_frames(times, arrival)
    keep = frame < len(times)
    for key in EVENT_FIELDS:
        result[key] = result[key][keep]
    result["event_arrival_s"] = arrival[keep]
    result["event_frame"] = frame[keep].astype(np.int64)
    result["event_age_s"] = times[frame[keep]] - result["event_source_s"]
    return result


def delay_observations(source, output, additional_delay_s):
    """Write the shifted schedule and metadata as an observation pair."""
    source = Path(source)
    if not (source/"observations.json").is_file():
        raise ValueError("delay variants require explicit public observation metadata")
    reader = ObservationReader(source)
    obs = delayed_arrays(reader.read(), additional_delay_s)
    meta = reader.metadata
    validate_arrays(obs, meta)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".delay-", suffix=".staging", dir=output.parent))
    np.savez_compressed(stage/"observations.npz", **obs)
    meta["archive_sha256"] = hashlib.sha256((stage/"observations.npz").read_bytes()).hexdigest()
    (stage/"observations.json").write_bytes(canonical(meta)+b"\n")
    report = validate_observations(stage)
    # Publish the staged files to a fresh destination.
    if output.exists():
        raise FileExistsError(output)
    os.rename(stage, output)
    return dict(report, output=str(output), additional_delay_s=additional_delay_s,
                source_archive_sha256=reader.metadata["archive_sha256"],
                unavailable_after_shift=len(reader.read()["event_frame"])-len(obs["event_frame"]),
                channel_copied=False)
