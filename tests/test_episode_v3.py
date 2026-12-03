"""Archive and static observation metadata for world-based episodes."""
import copy
import json
import shutil
from unittest.mock import patch

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.episode import compute, generate, validate, replay, file_hash
from thz_embodied.observations import ObservationReader, validate_observations
from thz_embodied.robot_geometry import default_mount, default_robot


def configuration(statistical=False):
    c = preset("weak-nlos-demo" if statistical else "quickstart")
    c["schema"] = "thz-embodied-config-v2"
    c["world"].pop("mount_m", None)
    c["world"].pop("load", None)
    c["world"].update(robot=default_robot(), rx_mount=default_mount())
    c["sampling"].update(frames=3, dt_s=6.75)
    c["rf"].update(phase_rate_radps=0., delay_skew_s=0.)
    c["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "common",
                  "common_phase_rad": 0., "hardware_phase_std_rad": 0.}
    return c


@pytest.mark.parametrize("statistical", [False, True])
def test_v3_generation_public_only_contract_validate_and_replay(tmp_path, statistical):
    c = configuration(statistical)
    path = generate(c, tmp_path / "full")
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "thz-embodied-episode-v3"
    assert validate(path)["ok"] and replay(path)["max_absolute_error"] <= 1e-18
    with np.load(path / "truth.npz", allow_pickle=False) as z:
        assert z["rx_rotation_world"].shape == (3, 3, 3)
        assert z["rx_rotation_world"].dtype == np.float64
    public = tmp_path / "public"
    public.mkdir()
    for name in ("observations.npz", "observations.json"):
        shutil.copyfile(path / name, public / name)
    with patch("thz_embodied.episode.validate", side_effect=AssertionError("truth forbidden")), \
         patch("thz_embodied.world.World.at", side_effect=AssertionError("world forbidden")):
        reader = ObservationReader(public)
        assert validate_observations(public)["ok"]
    public_meta = reader.metadata
    assert public_meta["schema"] == "thz-embodied-observations-v2"
    assert public_meta["receiver"]["mount"] == c["world"]["rx_mount"]
    assert public_meta["receiver"]["parent_zero_origin_m"] == [.45, 0., .74]
    assert public_meta["sensors"]["nominal_noise_std"] == c["events"]["noise_std"]
    assert public_meta["sensors"]["yaw_representation"] == "wrapped[-pi,pi)"
    assert not any(key in public_meta for key in ("world", "robot", "seed", "phase", "truth"))
    assert not any(key in reader.read() for key in ("rx_rotation_world", "heading_rad", "yaw_rate_radps", "eta", "H"))
    yaw = reader.read()["event_value"][reader.read()["event_modality"] == 1, 0]
    assert np.all((-np.pi <= yaw) & (yaw < np.pi))


@pytest.mark.parametrize("section,field", [("receiver", "heading_rad"), ("sensors", "seed"),
                                           ("receiver", "robot"), ("sensors", "bias_truth")])
def test_public_nested_privileged_extensions_rejected(tmp_path, section, field):
    path = generate(configuration(), tmp_path)
    public = path / "observations.json"
    meta = json.loads(public.read_text(encoding="utf-8"))
    meta[section][field] = 0
    public.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        ObservationReader(path)


@pytest.mark.parametrize("field", ["rx_rotation_world", "ray_target_m"])
def test_v3_offline_rejects_pose_tamper_with_updated_hash(tmp_path, field):
    path = generate(configuration(), tmp_path)
    with np.load(path / "truth.npz", allow_pickle=False) as z:
        truth = dict(z)
    truth[field] += .2
    np.savez_compressed(path / "truth.npz", **truth)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    meta["files"]["truth.npz"] = file_hash(path / "truth.npz")
    (path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="geometry|rotation"):
        validate(path)


def test_cargo_and_stream_interventions_preserve_paths_lsf_and_static_public_metadata(tmp_path):
    c = configuration(True)
    o, t, _ = compute(c)
    dual = copy.deepcopy(c)
    dual["data"]["streams"] = 2
    _, t2, _ = compute(dual)
    np.testing.assert_array_equal(t["H"], t2["H"])
    no_cargo = copy.deepcopy(c)
    no_cargo["world"]["robot"]["cargo"] = False
    o3, t3, _ = compute(no_cargo)
    for key in t:
        if key.startswith(("path_", "lsf_")) or key in ("rx_m", "rx_rotation_world", "rx_reference_velocity_mps"):
            np.testing.assert_array_equal(t[key], t3[key])
    ids = o["event_modality"] == 4
    assert np.all(o["event_value"][ids, 0] == 1)
    assert np.all(o3["event_value"][ids, 0] == 0)
    a = ObservationReader(generate(c, tmp_path / "a")).metadata
    b = ObservationReader(generate(no_cargo, tmp_path / "b")).metadata
    assert a["receiver"] == b["receiver"] and a["sensors"] == b["sensors"]


@pytest.mark.parametrize("change", ["reflection", "wrong_parent_origin", "negative_noise", "wrong_yaw_unit"])
def test_static_metadata_semantics_rejected(tmp_path, change):
    path = generate(configuration(), tmp_path)
    public = path / "observations.json"
    meta = json.loads(public.read_text(encoding="utf-8"))
    if change == "reflection":
        meta["receiver"]["mount"]["rotation_matrix"] = np.diag([1., 1., -1.]).tolist()
    elif change == "wrong_parent_origin":
        meta["receiver"]["parent_zero_origin_m"][0] += .2
    elif change == "negative_noise":
        meta["sensors"]["nominal_noise_std"][1] = -.1
    else:
        meta["sensors"]["units"][1] = "degree"
    public.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        ObservationReader(path)
