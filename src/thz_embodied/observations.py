"""Metadata, validation and frame access for public observations."""
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .clocks import delivery_frames
from .config import digest, array_spacing
from .robot_geometry import CARRIAGE_ORIGIN_M, validate_mount

SCHEMA = "thz-embodied-observations-v2"
DFT_SCHEMA = "thz-embodied-observations-v3"
LEGACY_SCHEMA = "thz-embodied-observations-v1"
PROBE_RULE = "unit_symbol_equal_gain_tx_per_comb_subarray_uniform_rx_v1"
FRAME_FIELDS = ("time_s", "pilot_raw_y", "pilot_mask")
STATIC_FIELDS = ("frequencies_hz", "pilot_indices", "pilot_noise_variance", "pilot_power_w")
EVENT_FIELDS = ("event_frame", "event_sample_id", "event_modality", "event_source_s",
                "event_arrival_s", "event_value", "event_value_mask", "event_valid", "event_age_s")
FIELDS = frozenset(FRAME_FIELDS + STATIC_FIELDS + EVENT_FIELDS)
ARRAY_FIELDS = ("bs_shape", "tx_shape", "rx_shape", "bs_spacing_m", "bs_center_m")
RECEIVER_RULES = {
    "body_axes": "+x_forward,+y_left,+z_up",
    "parent_rotation": "body_yaw_about_world_+z",
    "mount_rotation": "array_local_to_parent",
    "element_rule": "centered_xz_plane_z_rows_x_fast_half_wavelength_at_fc",
    "world_axes": "right_handed_z_up_meters",
}
SENSOR_RULES = {
    "modalities": ["odom_xy", "yaw", "lift", "task", "load"],
    "units": ["m", "rad", "m", "category", "boolean"],
    "yaw_representation": "wrapped[-pi,pi)",
    "yaw_frame": "body_+x_from_world_+x_positive_toward_world_+y",
    "noise_model": "independent_zero_mean_gaussian_before_yaw_wrap",
    "noise_parameters": "known_nominal_simulation_calibration_not_realized_noise",
    "clock_model": "exact_shared_source_arrival_seconds",
    "load_semantics": "cargo_presence_not_pallet_presence",
}


def _receiver_metadata(mount, advanced=False):
    rules = dict(RECEIVER_RULES)
    if advanced:
        rules["element_rule"] = "centered_xz_plane_z_rows_x_fast_explicit_array_spacing"
    return dict(rules, mount=copy.deepcopy(mount),
                parent_zero_origin_m=list(CARRIAGE_ORIGIN_M) if mount["parent"] == "carriage" else [0., 0., 0.])


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("invalid observation metadata fields: " + name)


def metadata_from_episode(manifest):
    """Select the configuration fields that describe the public observations."""
    if manifest.get("schema") not in ("thz-embodied-episode-v1", "thz-embodied-episode-v2", "thz-embodied-episode-v3", "thz-embodied-episode-v4"):
        raise ValueError("unsupported observation metadata source schema")
    try:
        c = manifest["config"]
        modern = manifest["schema"] in ("thz-embodied-episode-v3", "thz-embodied-episode-v4")
        advanced = "plan" in c["probe"] or set(c["array"]) != set(ARRAY_FIELDS)
        result = {"schema": SCHEMA if modern else LEGACY_SCHEMA, "archive_sha256": manifest["files"]["observations.npz"],
                  "parent_id": manifest["parent_id"], "split": manifest["split"],
                  "sampling": {key: c["sampling"][key] for key in ("frames", "dt_s")},
                  "rf": {key: c["rf"][key] for key in ("fc_hz", "bandwidth_hz", "tones")},
                  "array": {key:copy.deepcopy(value) for key,value in c["array"].items() if key in (*ARRAY_FIELDS, "bs_spacing_lambda", "element_spacing_m", "element_spacing_lambda")},
                  "probe": {key: c["probe"][key] for key in ("power_w", "noise_variance", "comb_offset")},
                  "probe_rule": PROBE_RULE}
        if advanced:
            from .probing import RULE
            result["schema"] = DFT_SCHEMA
            result["probe"] = {key:copy.deepcopy(value) for key,value in c["probe"].items() if key in ("power_w", "noise_variance", "comb_offset", "plan")}
            result["probe_rule"] = RULE if "plan" in c["probe"] else PROBE_RULE
        if modern:
            result["receiver"] = _receiver_metadata(c["world"]["rx_mount"], advanced)
            result["sensors"] = dict(SENSOR_RULES, nominal_noise_std=c["events"]["noise_std"])
    except (KeyError, TypeError) as error:
        raise ValueError("incomplete observation metadata source") from error
    return copy.deepcopy(result)


def validate_metadata(meta):
    modern = isinstance(meta, dict) and meta.get("schema") in (SCHEMA, DFT_SCHEMA)
    advanced = modern and meta["schema"] == DFT_SCHEMA
    keys = ("schema", "archive_sha256", "parent_id", "split", "sampling", "rf", "array", "probe", "probe_rule")
    _keys(meta, keys + (("receiver", "sensors") if modern else ()), "root")
    from .probing import RULE, validate_plan
    expected_rule = RULE if advanced and "plan" in meta["probe"] else PROBE_RULE
    if meta["schema"] not in (SCHEMA, LEGACY_SCHEMA, DFT_SCHEMA) or meta["probe_rule"] != expected_rule:
        raise ValueError("unsupported observation metadata schema/probe rule")
    if modern:
        receiver, sensors = meta["receiver"], meta["sensors"]
        _keys(receiver, (*RECEIVER_RULES, "mount", "parent_zero_origin_m"), "receiver")
        _keys(receiver["mount"], ("parent", "translation_m", "rotation_matrix"), "receiver.mount")
        validate_mount(receiver["mount"])
        if receiver != _receiver_metadata(receiver["mount"], advanced):
            raise ValueError("invalid observation metadata receiver convention")
        _keys(sensors, (*SENSOR_RULES, "nominal_noise_std"), "sensors")
        if any(sensors[key] != value for key, value in SENSOR_RULES.items()):
            raise ValueError("invalid observation metadata sensor convention")
        noise = sensors["nominal_noise_std"]
        if (not isinstance(noise, list) or len(noise) != 5 or
                any(type(n) not in (int, float) or not np.isfinite(n) or n < 0 for n in noise)):
            raise ValueError("invalid observation metadata sensor noise")
    sha = meta["archive_sha256"]
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("invalid observation metadata hash")
    if not isinstance(meta["parent_id"], str) or not meta["parent_id"]:
        raise ValueError("invalid observation metadata parent")
    bucket = int(digest(["split-v1", meta["parent_id"]])[:8], 16) % 10
    if meta["split"] != ("train" if bucket < 7 else ("val" if bucket < 8 else "test")):
        raise ValueError("observation metadata split mismatch")
    _keys(meta["sampling"], ("frames", "dt_s"), "sampling")
    _keys(meta["rf"], ("fc_hz", "bandwidth_hz", "tones"), "rf")
    if advanced:
        a = meta["array"]
        spacing_keys = set(a) & {"bs_spacing_m", "bs_spacing_lambda", "element_spacing_m", "element_spacing_lambda"}
        _keys(a, {"bs_shape", "tx_shape", "rx_shape", "bs_center_m"} | spacing_keys, "array")
    else:
        _keys(meta["array"], ARRAY_FIELDS, "array")
    _keys(meta["probe"], ("power_w", "noise_variance", "comb_offset") + (("plan",) if advanced and "plan" in meta["probe"] else ()), "probe")
    for section, key in (("sampling", "frames"), ("rf", "tones")):
        if type(meta[section][key]) is not int or meta[section][key] <= 0:
            raise ValueError("invalid observation metadata dimension")
    for section, key in (("sampling", "dt_s"), ("rf", "fc_hz"), ("rf", "bandwidth_hz"),
                         ("probe", "power_w"), ("probe", "noise_variance")):
        value = meta[section][key]
        if type(value) not in (float, int) or not np.isfinite(value) or value < 0 or (key != "noise_variance" and value == 0):
            raise ValueError("invalid observation metadata number: " + key)
    if meta["rf"]["bandwidth_hz"] >= 2*meta["rf"]["fc_hz"]:
        raise ValueError("invalid observation metadata frequency grid")
    if type(meta["probe"]["comb_offset"]) is not int:
        raise ValueError("invalid observation metadata comb offset")
    for key in ("bs_shape", "tx_shape", "rx_shape"):
        shape = meta["array"][key]
        if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("invalid observation metadata array shape")
    array_spacing(meta["array"], meta["rf"]["fc_hz"])
    if advanced and "plan" in meta["probe"]:
        validate_plan(meta["probe"]["plan"], meta["array"])
    for key, length in (("bs_center_m", 3),):
        value = meta["array"][key]
        if (not isinstance(value, list) or len(value) != length or
                any(type(n) not in (int, float) or not np.isfinite(n) for n in value)):
            raise ValueError("invalid observation metadata array geometry")
        if key == "bs_spacing_m" and min(value) <= 0:
            raise ValueError("invalid observation metadata array spacing")


def validate_arrays(obs, meta):
    """Validate the observation fields, array shapes and sampling conventions."""
    validate_metadata(meta)
    if set(obs) != FIELDS:
        raise ValueError("invalid observation fields: missing or unknown/privileged field")
    q, m = meta["sampling"]["frames"], meta["rf"]["tones"]
    k = int(np.prod(meta["array"]["bs_shape"]))
    length = (m+k-1)//k
    if obs["event_frame"].ndim != 1:
        raise ValueError("invalid observation event_frame shape")
    e = len(obs["event_frame"])
    specs = {
        "time_s": ((q,), "float64"), "frequencies_hz": ((m,), "float64"),
        "pilot_raw_y": ((q, k, length), "complex128"), "pilot_mask": ((q, k, length), "bool"),
        "pilot_indices": ((k, length), "int64"), "pilot_noise_variance": ((), "float64"),
        "pilot_power_w": ((), "float64"), "event_frame": ((e,), "int64"),
        "event_sample_id": ((e,), "unicode"), "event_modality": ((e,), "int64"),
        "event_source_s": ((e,), "float64"), "event_arrival_s": ((e,), "float64"),
        "event_value": ((e, 2), "float64"), "event_value_mask": ((e, 2), "bool"),
        "event_valid": ((e,), "bool"), "event_age_s": ((e,), "float64"),
    }
    for name, (shape, dtype) in specs.items():
        a = obs[name]
        valid_dtype = a.dtype.kind == "U" if dtype == "unicode" else a.dtype == np.dtype(dtype)
        if a.shape != shape or not valid_dtype:
            raise ValueError("observation shape/dtype mismatch: " + name)
        if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
            raise ValueError("nonfinite observation array: " + name)
    times = obs["time_s"]
    if not np.array_equal(times, np.arange(q, dtype=float)*meta["sampling"]["dt_s"]):
        raise ValueError("observation time grid mismatch")
    rf = meta["rf"]
    frequency = rf["fc_hz"]+(np.arange(m)-(m-1)/2)*rf["bandwidth_hz"]/m
    if not np.array_equal(obs["frequencies_hz"], frequency):
        raise ValueError("observation frequency mismatch")
    indices = np.full((k, length), -1, dtype=np.int64)
    for a in range(k):
        tones = np.arange((a+meta["probe"]["comb_offset"]) % k, m, k)
        indices[a, :len(tones)] = tones
    if not np.array_equal(obs["pilot_indices"], indices):
        raise ValueError("observation comb indices mismatch")
    mask = np.broadcast_to(indices >= 0, (q, k, length))
    if not np.array_equal(obs["pilot_mask"], mask) or np.any(obs["pilot_raw_y"][~mask] != 0):
        raise ValueError("observation pilot mask/padding mismatch")
    if obs["pilot_power_w"] != meta["probe"]["power_w"] or obs["pilot_noise_variance"] != meta["probe"]["noise_variance"]:
        raise ValueError("observation pilot power/noise mismatch")
    idx, modality = obs["event_frame"], obs["event_modality"]
    if np.any((idx < 0) | (idx >= q)) or np.any((modality < 0) | (modality >= 5)):
        raise ValueError("invalid observation event frame/modality")
    arrival, source = obs["event_arrival_s"], obs["event_source_s"]
    if np.any(source < 0) or np.any(arrival < source) or not np.array_equal(idx, delivery_frames(times, arrival)):
        raise ValueError("observation event causality violation")
    ids = obs["event_sample_id"]
    if np.any(ids == "") or len(np.unique(ids)) != e or not np.all(obs["event_valid"]):
        raise ValueError("duplicate or unavailable observation event")
    if not np.array_equal(obs["event_age_s"], times[idx]-source):
        raise ValueError("observation event age mismatch")
    value_mask = np.column_stack((np.ones(e, dtype=bool), modality == 0))
    if not np.array_equal(obs["event_value_mask"], value_mask) or np.any(obs["event_value"][~value_mask] != 0):
        raise ValueError("observation event payload mask/padding mismatch")
    if meta["schema"] in (SCHEMA, DFT_SCHEMA):
        yaw = obs["event_value"][modality == 1, 0]
        if np.any((yaw < -np.pi) | (yaw >= np.pi)):
            raise ValueError("observation yaw outside wrapped range")
    return {"ok": True, "frames": q, "events": e, "split": meta["split"], "scope": "observations_only"}


def _read_validated(path):
    path = Path(path)
    public = path / "observations.json"
    if public.exists():
        meta = json.loads(public.read_text(encoding="utf-8"))
    else:
        # Project the stored recipe onto the observation schema.
        meta = metadata_from_episode(json.loads((path / "manifest.json").read_text(encoding="utf-8")))
    validate_metadata(meta)
    raw = (path / "observations.npz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["archive_sha256"]:
        raise ValueError("observation archive hash mismatch")
    # Verify and decode the same bytes, avoiding a hash/load file-change race.
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("duplicate observation archive field")
        if set(archive.files) != FIELDS:
            raise ValueError("invalid observation fields: missing or unknown/privileged field")
        obs = {name: archive[name] for name in archive.files}
    report = validate_arrays(obs, meta)
    return obs, meta, report


def validate_observations(path):
    """Validate the metadata and arrays in an observation export."""
    return _read_validated(path)[2]


class ObservationReader:
    """Read frames from a validated in-memory snapshot.

    Array and metadata accessors return copies. Open a new reader to load later changes to the files."""
    def __init__(self, path):
        self._obs, self._metadata, self._report = _read_validated(path)
        for value in self._obs.values():
            value.setflags(write=False)

    def __len__(self):
        return len(self._obs["time_s"])

    @property
    def metadata(self):
        return copy.deepcopy(self._metadata)

    def read(self, frame=None):
        if frame is None:
            return {key: value.copy() for key, value in self._obs.items()}
        if isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(self):
            raise ValueError("invalid frame")
        selected = self._obs["event_frame"] == frame
        result = {}
        for key, value in self._obs.items():
            if key in EVENT_FIELDS:
                value = value[selected]
            elif key in FRAME_FIELDS:
                value = value[frame]
            result[key] = value.copy()
        return result

    def iter_blocks(self, frames=1):
        """Yield frame lists without copying the complete public archive."""
        if type(frames) is not int or frames < 1:
            raise ValueError("block size must be positive integer")
        for start in range(0, len(self), frames):
            yield [self.read(q) for q in range(start, min(start+frames, len(self)))]
