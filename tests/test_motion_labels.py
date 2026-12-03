"""Receiver reference is the paper state; root odometry remains a separate sensor."""
import json

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.episode import generate, file_hash, read_truth, replay, validate


@pytest.fixture
def motion_episode(tmp_path):
    c = preset()
    c["sampling"].update(frames=4, dt_s=7.5)
    c["world"]["rx_mount"]["translation_m"] = [-.25, .1, .36]
    return generate(c, tmp_path / "motion")


def test_new_episode_has_explicit_motion_labels_and_replays(motion_episode):
    p = motion_episode
    meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "thz-embodied-episode-v3"
    truth = read_truth(p)
    assert "velocity_mps" not in truth
    assert truth["root_velocity_mps"].shape == (4, 3)
    assert truth["rx_reference_velocity_mps"].shape == (4, 3)
    assert truth["lift_rate_mps"].shape == truth["yaw_rate_radps"].shape == (4,)
    np.testing.assert_allclose(truth["rx_reference_m"], truth["rx_m"].mean(axis=1), atol=1e-14)
    np.testing.assert_array_equal(truth["root_velocity_mps"][1], [0., 0., 0.])
    np.testing.assert_allclose(truth["rx_reference_velocity_mps"][1], [0., 0., .09], atol=1e-14)
    assert replay(p)["max_absolute_error"] <= 1e-18


@pytest.mark.parametrize("field", ["root_velocity_mps", "rx_reference_m",
                                  "rx_reference_velocity_mps", "lift_rate_mps", "yaw_rate_radps"])
def test_validate_rejects_false_motion_labels_even_with_updated_hash(motion_episode, field):
    p = motion_episode
    with np.load(p / "truth.npz", allow_pickle=False) as archive:
        truth = dict(archive)
    value = truth.get(field, np.zeros((4, 3) if field.endswith("_mps") or field.endswith("_m") else 4))
    truth[field] = np.full_like(value, 123.)
    np.savez_compressed(p / "truth.npz", **truth)
    meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    from thz_embodied.episode import physical_id
    meta["episode_id"] = physical_id(meta["config"], meta["code_id"])
    meta["files"]["truth.npz"] = file_hash(p / "truth.npz")
    meta["arrays"]["truth"][field] = {"shape": list(truth[field].shape), "dtype": str(truth[field].dtype)}
    (p / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="motion"):
        validate(p)


def test_v1_motion_reading_retains_root_velocity_semantics(tmp_path):
    from legacy_config import legacy_preset
    c = legacy_preset()
    c["sampling"].update(frames=4, dt_s=6.75)
    p = generate(c, tmp_path / "legacy")
    with np.load(p / "truth.npz", allow_pickle=False) as archive:
        truth = dict(archive)
    truth["velocity_mps"] = truth.pop("root_velocity_mps")
    for field in ("rx_reference_m", "rx_reference_velocity_mps", "lift_rate_mps", "yaw_rate_radps"):
        del truth[field]
    np.savez_compressed(p / "truth.npz", **truth)
    meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    meta.update(schema="thz-embodied-episode-v1", code_id="legacy-code-use-recorded-wheel")
    from thz_embodied.episode import physical_id
    meta["episode_id"] = physical_id(meta["config"], meta["code_id"])
    meta["files"]["truth.npz"] = file_hash(p / "truth.npz")
    meta["arrays"]["truth"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in truth.items()}
    (p / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    loaded = read_truth(p)
    assert "rx_reference_velocity_mps" not in loaded  # The older schema stores the chassis velocity.
    np.testing.assert_array_equal(loaded["velocity_mps"][1], [0., 0., 0.])
    with pytest.raises(ValueError, match="code identity"):
        replay(p)
