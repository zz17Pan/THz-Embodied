"""Frame-by-frame feature exports with aligned observation and label rows."""
from io import BytesIO
import inspect
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from . import __version__
from .config import canonical, digest, preset, validate_config
from .episode import code_id, generate_observations, physical_id, split_for
from .observations import EVENT_FIELDS

SCHEMA = "thz-embodied-features-v1"
POWER_ID = "mean-valid-pilot-power-w-v1"
KEYS = {"episode_id", "frame", "time_s"}
LABELS = {"eta", "rx_reference_m", "rx_reference_velocity_mps"}


def short_episode():
    config = preset("quickstart")
    config["sampling"]["frames"] = 12
    return config


def mean_pilot_power(frame):
    valid = frame["pilot_mask"]
    count = valid.sum(axis=1)
    watts = np.where(valid, abs(frame["pilot_raw_y"])**2, 0.).sum(axis=1)
    return {"power_w": np.divide(watts, count, out=np.zeros_like(watts), where=count > 0),
            "valid": count > 0}


def _implementation(transform):
    try:
        source = inspect.getsource(transform)
    except (TypeError, OSError):
        return None  # the supplied implementation identifier then binds developer code
    return hashlib.sha256(source.encode()).hexdigest()


def _fields(frame, transform, params, events):
    keys = {key:frame[key] for key in KEYS}
    selected = {key:frame[key].copy() for key in events}
    transformed = transform(frame, **params)
    if not isinstance(transformed, dict) or not transformed:
        raise ValueError("return a nonempty dictionary of named features")
    for key, value in transformed.items():
        if (not isinstance(key, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_]*",key)
                or key in KEYS or key.startswith("event_") or key in {"file","allow_pickle"}):
            raise ValueError("invalid or reserved feature name")
        array = np.asarray(value)
        if array.dtype.kind not in "bifucU" or (
                array.dtype.kind in "fc" and not np.isfinite(array).all()):
            raise ValueError("features must contain finite numeric, boolean or string arrays")
        selected[key] = array
    return {**keys, **selected}


def export_features(config, destination, transform=mean_pilot_power, *, feature_id=None,
                    parameters=None, labels=(), event_fields=()):
    """Write one NPZ row per frame and, when selected, a matching label row.

    Each export uses a fresh destination. Channel and pilot workspaces hold a single frame."""
    c = validate_config(config, streaming=True)
    labels, events = tuple(labels), tuple(event_fields)
    if set(labels)-LABELS or set(events)-set(EVENT_FIELDS):
        raise ValueError("unknown label or event field")
    if len(labels) != len(set(labels)) or len(events) != len(set(events)):
        raise ValueError("duplicate selection")
    params = {} if parameters is None else json.loads(canonical(parameters))
    if not isinstance(params,dict):
        raise ValueError("parameters must be a JSON object")
    feature_id = feature_id or (POWER_ID if transform is mean_pilot_power else None)
    if not isinstance(feature_id,str) or not feature_id:
        raise ValueError("provide a versioned feature_id for custom code")
    dest = Path(destination).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    episode = physical_id(c)
    policy = {"feature_id":feature_id, "implementation_sha256":_implementation(transform),
              "parameters":params, "labels":list(labels), "event_fields":list(events)}
    manifest = {"schema":SCHEMA, "version":__version__, "code_id":code_id(),
                "episode_id":episode, "export_id":digest([episode,policy]),
                "parent_id":c["parent_id"], "split":split_for(c["parent_id"]),
                "frames":c["sampling"]["frames"], "dt_s":c["sampling"]["dt_s"],
                "policy":policy, "files":{}}
    from .journal import data_budget
    manifest["data_budget"] = data_budget(c)
    lock = dest.with_name("."+dest.name+".lock")
    with lock.open("x"):
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".feature-export-") as tmp:
                stage = Path(tmp)/"artifact"
                (stage/"features").mkdir(parents=True)
                if labels:
                    (stage/"labels").mkdir()

                def write(group, frame, values):
                    relative = f"{group}/{frame:06d}.npz"
                    buffer = BytesIO()
                    np.savez(buffer, **values)
                    size = buffer.tell()
                    # Forecast from actual selected payload, then recheck each variable row.
                    need = size * (manifest["frames"]-frame) if frame == 0 else size
                    if shutil.disk_usage(stage).free < need + 65536:
                        raise OSError("insufficient disk for selected "+group)
                    content = buffer.getbuffer()
                    (stage/relative).write_bytes(content)
                    manifest["files"][relative] = hashlib.sha256(content).hexdigest()

                def observe(frame):
                    write("features", frame["frame"], _fields(frame, transform, params, events))

                def supervise(key, q, values):
                    write("labels", q, dict(values, episode_id=key, frame=q,
                                            time_s=q*c["sampling"]["dt_s"]))

                generate_observations(c, observe, labels=labels,
                                      label_consumer=supervise if labels else None)
                (stage/"features.json").write_bytes(canonical(manifest)+b"\n")
                validate_features(stage)
                if dest.exists():
                    raise FileExistsError(dest)
                os.rename(stage, dest)
        finally:
            lock.unlink()
    return dest


def _manifest(path):
    meta = json.loads((Path(path)/"features.json").read_text(encoding="utf-8"))
    policy = meta["policy"]
    if (meta["schema"] != SCHEMA or meta["split"] != split_for(meta["parent_id"])
            or meta["export_id"] != digest([meta["episode_id"],policy])
            or type(meta["frames"]) is not int or meta["frames"] < 1
            or not np.isfinite(meta["dt_s"]) or meta["dt_s"] <= 0
            or set(policy["labels"])-LABELS or set(policy["event_fields"])-set(EVENT_FIELDS)):
        raise ValueError("invalid feature manifest")
    return meta


def read_feature_frame(path, frame, *, labels=False):
    """Read one observation or label row and verify its hash."""
    return _read_row(Path(path), _manifest(path), frame, labels)


def _read_row(path, meta, q, labels):
    if type(q) is not int or not 0 <= q < meta["frames"]:
        raise IndexError("invalid feature frame")
    name = ("labels" if labels else "features")+f"/{q:06d}.npz"
    raw = (path/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["files"][name]:
        raise ValueError("feature row hash mismatch")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        row = dict(data)
    if (row["episode_id"].item() != meta["episode_id"] or row["frame"].item() != q
            or row["time_s"].item() != q*meta["dt_s"]):
        raise ValueError("feature alignment mismatch")
    if labels and set(row) != KEYS | set(meta["policy"]["labels"]):
        raise ValueError("label inventory mismatch")
    if not labels and {k for k in row if k.startswith("event_")} != set(meta["policy"]["event_fields"]):
        raise ValueError("event inventory mismatch")
    return row


def validate_features(path):
    path = Path(path)
    meta = _manifest(path)
    groups = ["features"] + (["labels"] if meta["policy"]["labels"] else [])
    expected = {f"{g}/{q:06d}.npz" for g in groups for q in range(meta["frames"])}
    actual = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
    if expected != set(meta["files"]) or actual != expected | {"features.json"}:
        raise ValueError("feature export inventory mismatch")
    for q in range(meta["frames"]):
        for group in groups:
            _read_row(path, meta, q, group == "labels")
    return {"ok":True, "frames":meta["frames"], "scope":"selected_features_and_labels"}


def replay_features(path, config=None, transform=None, *, feature_id=None):
    """Recompute each selected row; custom features need their original callable."""
    path = Path(path)
    validate_features(path)
    meta = _manifest(path)
    policy = meta["policy"]
    c = validate_config(short_episode() if config is None else config, streaming=True)
    if meta["code_id"] != code_id() or physical_id(c) != meta["episode_id"]:
        raise ValueError("provide the original configuration and package build for replay")
    if transform is None:
        if policy["feature_id"] != POWER_ID:
            raise ValueError("provide the recorded custom feature callable and feature_id")
        transform = mean_pilot_power
    if (feature_id or (POWER_ID if transform is mean_pilot_power else None)) != policy["feature_id"]:
        raise ValueError("feature_id mismatch")
    if _implementation(transform) != policy["implementation_sha256"]:
        raise ValueError("feature implementation mismatch")

    def compare(q, values, labels=False):
        row = _read_row(path, meta, q, labels)
        if set(row) != set(values):
            raise ValueError("replayed feature inventory mismatch")
        for name, fresh in values.items():
            old = row[name]
            fresh = np.asarray(fresh)
            if old.shape != fresh.shape or old.dtype != fresh.dtype:
                raise ValueError("replayed feature shape/dtype mismatch")
            if fresh.dtype.kind in "fc":
                np.testing.assert_allclose(old, fresh, rtol=1e-12, atol=0)
            else:
                np.testing.assert_array_equal(old, fresh)

    def observe(frame):
        compare(frame["frame"], _fields(frame, transform, policy["parameters"], policy["event_fields"]))

    def supervise(key, q, values):
        compare(q, dict(values, episode_id=key, frame=q, time_s=q*c["sampling"]["dt_s"]), True)

    generate_observations(c, observe, labels=policy["labels"],
                          label_consumer=supervise if policy["labels"] else None)
    return {"ok":True, "frames":meta["frames"], "scope":"selected_features_and_labels"}
