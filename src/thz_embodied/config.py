"""Strict, portable configuration and independently keyed random streams."""
import copy
import hashlib
import json
import re
from pathlib import Path
import numpy as np

C0 = 299792458.0
ROOT_FIELDS = {"schema", "name", "backend", "seed", "parent_id", "array", "world",
               "sampling", "rf", "probe", "data", "events"}
SECTION_FIELDS = {
    "array": {"bs_shape", "tx_shape", "rx_shape", "bs_spacing_m", "bs_center_m"},
    "sampling": {"frames", "dt_s"},
    "rf": {"fc_hz", "bandwidth_hz", "tones", "phase_rate_radps", "delay_skew_s"},
    "probe": {"power_w", "noise_variance", "comb_offset"},
    "data": {"streams", "rx_rf_chains", "power_w"},
    "events": {"period_s", "noise_std", "delay_s", "jitter_s", "dropout"},
}
WORLD_FIELDS = {"root_start_m", "route_length_m", "speed_mps", "turn_rate_radps",
                "lift_rate_mps", "lift_height_m"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def seed_for(seed, parent, domain):
    return int.from_bytes(hashlib.sha256(canonical([seed, parent, domain])).digest()[:8], "big")


def preset(name="quickstart"):
    from .journal import compact_recipe, journal_config
    return journal_config() if name == "twc-journal" else compact_recipe(name)


def load_config(source, *, preset_name="twc-journal"):
    """Read a complete recipe or overlay a partial JSON object on the TWC benchmark."""
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("configuration must be a JSON object")
    if "schema" in source:
        return copy.deepcopy(source)
    from .journal import base_recipe
    from .motion import ROUTES
    c = base_recipe() if preset_name == "twc-journal" else preset(preset_name)
    full_band_w = c["data"]["power_w"] * c["rf"]["tones"]

    def overlay(target, changes):
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                overlay(target[key], value)
            else:
                target[key] = copy.deepcopy(value)
    if isinstance(source.get("array"), dict):
        for spacing in ("bs_spacing", "element_spacing"):
            for unit, other in (("_m", "_lambda"), ("_lambda", "_m")):
                if spacing+unit in source["array"] and spacing+other not in source["array"]:
                    c["array"].pop(spacing+other, None)
    overlay(c, source)
    sampling = source.get("sampling", {})
    if "frames" in sampling and "window" not in sampling:
        c["sampling"].pop("window", None)
    world = source.get("world", {})
    if "route" in world and "route_length_m" not in world and world["route"] in ROUTES:
        c["world"]["route_length_m"] = ROUTES[world["route"]][0]
    if "tones" in source.get("rf", {}) and "power_w" not in source.get("data", {}):
        tones = c["rf"]["tones"]
        if type(tones) is not int or tones < 1:
            raise ValueError("tones must be a positive integer")
        c["data"]["power_w"] = full_band_w/tones
    if ("rf" in source or "array" in source or "probe" in source) and "power_w" not in source.get("probe", {}):
        from .reference import reference_snr
        c["probe"]["power_w"] = reference_snr(c, snr_db=[5.])["pilot_power_w_per_active_tone"][0]
    return c


def realization_key(config):
    """A fixed key reproduces random draws across physical grouping migrations."""
    return config.get("realization_id", config["parent_id"])


def validate_config(config, *, streaming=False, archived=False):
    c = load_config(config)
    if (not isinstance(c, dict) or set(c)-{"channel", "phase", "storage", "realization_id"} != ROOT_FIELDS or
            c["schema"] not in ("thz-embodied-config-v1", "thz-embodied-config-v2")):
        raise ValueError("unknown or incomplete configuration schema")
    modern = c["schema"] == "thz-embodied-config-v2"
    if modern and "phase" not in c:
        raise ValueError("config-v2 requires explicit phase policy")
    if not modern and ("storage" in c or "plan" in c["probe"] or set(c["array"]) != SECTION_FIELDS["array"]):
        raise ValueError("extended array/probe/storage requires config-v2")
    if "channel" in c:
        from .twc_config import validate_channel
        validate_channel(c["channel"])
    sections = dict(SECTION_FIELDS, world=WORLD_FIELDS | (
        {"robot", "rx_mount"} if modern else {"load", "mount_m"}))
    for section, fields in sections.items():
        actual = set(c[section]) if isinstance(c[section], dict) else set()
        if section == "world" and modern:
            from .motion import ROUTES
            for field, choices in (("route", ROUTES), ("layout", ("open-aisle", "rack-end", "pallet-stack"))):
                if field in actual:
                    if not isinstance(c[section][field], str) or c[section][field] not in choices:
                        raise ValueError("unsupported world." + field)
                    actual.remove(field)
        if section == "array":
            actual -= {"element_spacing_lambda", "element_spacing_m"}
            if "bs_spacing_lambda" in actual:
                actual = (actual - {"bs_spacing_lambda"}) | {"bs_spacing_m"}
                if "bs_spacing_m" in c[section]:
                    raise ValueError("choose only one centre spacing unit")
        if section == "probe":
            actual -= {"plan", "snr_db_levels"}
        if section == "sampling" and modern and c[section].get("window") == "complete_task":
            actual = (actual - {"window"}) | {"frames"}
        if not isinstance(c[section], dict) or actual != fields:
            raise ValueError(f"unknown or missing {section} fields")
    if modern:
        from .robot_geometry import validate_robot, validate_mount
        validate_robot(c["world"]["robot"])
        validate_mount(c["world"]["rx_mount"])
    canonical(c)
    from .phase import resolve_policy
    resolve_policy(c)
    for section, names in {
        "rf": ["fc_hz", "bandwidth_hz"],
        "world": ["route_length_m", "speed_mps", "turn_rate_radps", "lift_rate_mps", "lift_height_m"],
        "sampling": ["dt_s"], "probe": ["power_w"], "data": ["power_w"],
    }.items():
        for name in names:
            x = c[section][name]
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or x <= 0:
                raise ValueError(f"{section}.{name} must be finite positive")
    if c["sampling"].get("window") == "complete_task":
        from .motion import complete_task_frames
        frames = complete_task_frames(c["world"], c["sampling"]["dt_s"])
        if archived and c["sampling"].get("frames", frames) != frames:
            raise ValueError("complete_task frames disagree with physical duration; omit frames to derive")
        c["sampling"]["frames"] = frames
    for section, name in [("rf", "tones"), ("sampling", "frames"), ("data", "streams"), ("data", "rx_rf_chains")]:
        if type(c[section][name]) is not int or c[section][name] <= 0:
            raise ValueError(f"{name} must be positive integer")
    if type(c["seed"]) is not int or c["seed"] < 0:
        raise ValueError("seed must be nonnegative integer")
    if not isinstance(c["parent_id"], str) or not c["parent_id"]:
        raise ValueError("parent_id required")
    if "realization_id" in c and (not isinstance(c["realization_id"], str) or not c["realization_id"]):
        raise ValueError("realization_id must be a nonempty string")
    if "snr_db_levels" in c["probe"]:
        levels = c["probe"]["snr_db_levels"]
        if not isinstance(levels, list) or not levels or any(
                type(x) not in (int, float) or not np.isfinite(x) for x in levels):
            raise ValueError("snr_db_levels must be a nonempty list of finite numbers")
    for name in ("bs_shape", "tx_shape", "rx_shape"):
        shape = c["array"][name]
        if len(shape) != 2 or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError("array shape must be two positive integers [z,x]")
    array_spacing(c["array"], c["rf"]["fc_hz"])
    if "plan" in c["probe"]:
        from .probing import validate_plan
        validate_plan(c["probe"]["plan"], c["array"])
    positions = [("array", "bs_center_m"), ("world", "root_start_m")]
    if not modern:
        positions.append(("world", "mount_m"))
    for section, name in positions:
        if np.asarray(c[section][name]).shape != (3,) or not np.all(np.isfinite(c[section][name])):
            raise ValueError("position must be finite xyz")
    for section, name in [("probe", "noise_variance"), ("rf", "phase_rate_radps"), ("rf", "delay_skew_s")]:
        if not np.isfinite(c[section][name]) or c[section][name] < 0:
            raise ValueError("variance/rate/skew must be nonnegative")
    e = c["events"]
    for name in ("period_s", "noise_std", "delay_s", "jitter_s"):
        if len(e[name]) != 5 or not np.all(np.isfinite(e[name])) or np.any(np.asarray(e[name]) < 0):
            raise ValueError("event settings require five nonnegative values")
    if min(e["period_s"]) <= 0 or not 0 <= e["dropout"] <= 1:
        raise ValueError("invalid event period/dropout")
    if c["backend"] not in ("analytic", "habitat"):
        raise ValueError("backend must be analytic or habitat; no fallback")
    if not modern and type(c["world"]["load"]) is not bool:
        raise ValueError("load must be boolean")
    if type(c["probe"]["comb_offset"]) is not int:
        raise ValueError("comb offset must be integer")
    k = int(np.prod(c["array"]["bs_shape"]))
    nr = int(np.prod(c["array"]["rx_shape"]))
    if not 1 <= c["data"]["streams"] <= min(k, nr, c["data"]["rx_rf_chains"]) or c["data"]["rx_rf_chains"] > nr:
        raise ValueError("Ns must be <= min(K,Nr,Lr), Lr <= Nr")
    if c["rf"]["bandwidth_hz"] >= 2*c["rf"]["fc_hz"]:
        raise ValueError("frequency grid must be positive")
    if c["sampling"]["frames"] > 128 and "storage" not in c and not streaming:
        raise ValueError("long sequences require bounded channel storage")
    if (c["sampling"]["frames"]-1)*c["sampling"]["dt_s"]/min(e["period_s"]) > 100000:
        raise ValueError("sensor sample budget exceeded")
    for name in ("bs_center_m",):
        if not np.all(np.isfinite(c["array"][name])):
            raise ValueError("nonfinite array geometry")
    estimate = c["sampling"]["frames"] * c["rf"]["tones"] * nr * k * int(np.prod(c["array"]["tx_shape"])) * 16
    if "storage" in c:
        storage = c["storage"]
        if (not isinstance(storage, dict) or set(storage) != {"channel_chunk_frames"} or
                type(storage["channel_chunk_frames"]) is not int or storage["channel_chunk_frames"] < 1):
            raise ValueError("invalid channel chunk size")
        # Limit the channel buffer and the workspaces for one frame.
        frame_bytes = estimate // c["sampling"]["frames"]
        if not streaming and frame_bytes * (storage["channel_chunk_frames"] + 4) > 500_000_000:
            raise ValueError("channel chunk/workspace exceeds 500MB reference budget")
    elif not streaming and estimate * 3 > 500_000_000:
        raise ValueError("estimated channel/workspace exceeds 500MB reference budget")
    if modern and not archived and (c["parent_id"] == "auto" or re.fullmatch(r"motion-[a-f0-9]{64}", c["parent_id"])):
        from .variants import trajectory_record
        c["parent_id"] = "motion-" + trajectory_record(c)["fingerprint"]
    resources = resource_estimate(c, streaming=streaming)
    if resources["estimated_working_bytes"] > 750_000_000:
        raise ValueError("channel plus resident metadata/workspace exceeds 750MB execution budget")
    return c


def resource_estimate(config, *, streaming=False):
    """Estimate array memory and output sizes for a resolved configuration.

    The estimate counts pilot, data, path and geometry arrays, their stacking copies and the frame or block used to compute H."""
    c = config
    q, m = c["sampling"]["frames"], c["rf"]["tones"]
    k = int(np.prod(c["array"]["bs_shape"]))
    nr = int(np.prod(c["array"]["rx_shape"]))
    nt = k * int(np.prod(c["array"]["tx_shape"]))
    ns = c["data"]["streams"]
    frame = m * nr * nt * 16
    pilot = q * k * ((m+k-1)//k) * 40
    data = q * (32*m*ns + 16*(nt+nr)*ns + 16*ns*ns + 8*m)
    geometry_paths = q * (4096 + nr*24 + k*2048 + 3*nr*nt)
    duration = (q-1)*c["sampling"]["dt_s"]
    events = sum(int(duration/p)+1 for p in c["events"]["period_s"]) * (512+4*len(c["parent_id"]))
    if streaming:
        # Sequence schedules, LSF/path tables and event clocks are resident.
        paths = q*(k*(1+c.get("channel", {}).get("max_nlos", 0))*96+1200)
        return {"channel_frame_bytes": frame, "channel_bytes_written": 0,
                "estimated_working_bytes": 5*frame+3*(paths+events)+nr*nt*256,
                "full_channel_bytes": frame*q, "feature_output_bytes": None,
                "feature_output_basis": "depends on selected fields, events and transform",
                "uncompressed_output_budget_bytes": None}
    resident = pilot + data + geometry_paths + events
    working_h = frame*(c["storage"]["channel_chunk_frames"]+4) if "storage" in c else frame*q*3
    return {"channel_bytes": frame*q, "full_channel_bytes": frame*q, "channel_bytes_written": frame*q, "channel_frame_bytes": frame,
            "resident_arrays_budget_bytes": resident,
            "estimated_working_bytes": working_h+3*resident,
            "uncompressed_output_budget_bytes": frame*q+resident+q*256,
            "replay_extra_channel_disk_bytes": 0}


def array_spacing(array, fc_hz):
    """Resolve [z,x] spacings once. Metres stay fixed; lambda units track fc."""
    wavelength = C0/fc_hz
    result = []
    for prefix, default in (("bs_spacing", None), ("element_spacing", [.5, .5])):
        keys = [key for key in (prefix+"_m", prefix+"_lambda") if key in array]
        if len(keys) > 1 or (not keys and default is None):
            raise ValueError("choose exactly one centre/element spacing source")
        value = array[keys[0]] if keys else default
        if (not isinstance(value, list) or len(value) != 2 or
                any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in value)):
            raise ValueError("spacing requires two finite positive numbers [z,x]")
        result.append(np.asarray(value, float)*(wavelength if not keys or keys[0].endswith("_lambda") else 1.))
    return tuple(result)
