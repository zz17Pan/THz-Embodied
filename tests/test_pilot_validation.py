"""Noiseless pilot closure, independent of a manifest's self-reported inventory."""
import json

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.episode import file_hash, generate, replay, validate


def configuration(name, power=.1, tones=17):
    c = preset(name)
    c["sampling"].update(frames=2, dt_s=.5)
    c["world"]["robot"]["cargo"] = False
    c["rf"]["tones"] = tones
    c["probe"].update(power_w=power, comb_offset=3)
    c["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "common",
                  "common_phase_rad": .37, "hardware_phase_std_rad": .02}
    return c


def replace_truth(path, truth):
    np.savez_compressed(path / "truth.npz", **truth)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    meta["files"]["truth.npz"] = file_hash(path / "truth.npz")
    meta["arrays"]["truth"] = {
        name: {"shape": list(a.shape), "dtype": str(a.dtype)} for name, a in truth.items()}
    (path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("name", ["quickstart", "weak-nlos-demo"])
@pytest.mark.parametrize("change", ["amplitude", "phase", "low_power", "missing", "shape", "dtype", "padding"])
def test_validate_rejects_noiseless_pilot_tamper_with_updated_inventory(tmp_path, name, change):
    c = configuration(name, power=1e-24 if change == "low_power" else .1)
    path = generate(c, tmp_path)
    with np.load(path / "truth.npz", allow_pickle=False) as archive:
        truth = dict(archive)
    with np.load(path / "observations.npz", allow_pickle=False) as archive:
        mask = archive["pilot_mask"]
    field = "pilot_noiseless_y"
    assert np.any(abs(truth[field][mask]) > 0)
    if change in ("amplitude", "low_power"):
        truth[field] *= 2
    elif change == "phase":
        truth[field] *= np.exp(.4j)
    elif change == "missing":
        truth.pop(field)
    elif change == "shape":
        truth[field] = truth[field][:, :, :1]
    elif change == "dtype":
        truth[field] = truth[field].astype(np.complex64)
    else:
        assert np.any(~mask)
        truth[field][~mask] = 1e-30
    replace_truth(path, truth)
    with pytest.raises(ValueError, match="noiseless pilot"):
        validate(path)


@pytest.mark.parametrize("name", ["quickstart", "weak-nlos-demo"])
@pytest.mark.parametrize("tones,power", [(17, .1), (3, 1e-24)])
def test_normal_noiseless_pilots_match_independent_comb_sum_and_replay(tmp_path, name, tones, power):
    path = generate(configuration(name, power=power, tones=tones), tmp_path)
    with np.load(path / "truth.npz", allow_pickle=False) as archive:
        truth = dict(archive)
    with np.load(path / "observations.npz", allow_pickle=False) as archive:
        obs = dict(archive)
    h = truth["H"]
    for a, indices in enumerate(obs["pilot_indices"]):
        tx = np.flatnonzero(truth["tx_subarray"] == a)
        for column, tone in enumerate(indices):
            if tone < 0:
                assert np.all(truth["pilot_noiseless_y"][:, a, column] == 0)
                continue
            # Explicit scalar summation avoids the generator's hybrid_weights/pilots path.
            for q in range(len(h)):
                samples = [h[q, tone, r, t] for r in range(h.shape[2]) for t in tx]
                scale = np.sqrt(power / (h.shape[2] * len(tx)))
                expected = scale * sum(samples)
                roundoff = 128*np.finfo(float).eps*scale*sum(abs(x) for x in samples)
                assert abs(truth["pilot_noiseless_y"][q, a, column]-expected) <= roundoff
    assert validate(path)["ok"]
    assert replay(path)["max_absolute_error"] <= 1e-18
