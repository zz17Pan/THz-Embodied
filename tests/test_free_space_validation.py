"""Offline free-space channel closure, beyond file hashes and array schemas."""
import json

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.episode import file_hash, generate, replay, validate


def configuration(common_phase, loaded=False):
    c = preset("quickstart")
    c["sampling"].update(frames=2, dt_s=.5)
    c["world"]["robot"]["cargo"] = loaded
    # Position the transmitter so the cargo intersects the receiver paths.
    c["array"].update(bs_center_m=[2., 3., 1.03], bs_spacing_m=[.05, .05])
    c["rf"].update(phase_rate_radps=.02, delay_skew_s=1e-12)
    # Nonzero common phase, hardware drift and delay must all enter reconstruction.
    c["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "common",
                  "common_phase_rad": common_phase, "hardware_phase_std_rad": .02}
    return c


@pytest.mark.parametrize("common_phase", [0., .37])
@pytest.mark.parametrize("multiplier", [2., np.exp(.4j)])
def test_free_space_validate_rejects_changed_H_with_updated_hash(tmp_path, common_phase, multiplier):
    path = generate(configuration(common_phase), tmp_path)
    assert validate(path)["ok"]
    # Complex arithmetic can round differently when replay uses a new buffer.
    assert replay(path)["max_absolute_error"] <= 1e-18
    with np.load(path / "truth.npz", allow_pickle=False) as archive:
        truth = dict(archive)
    assert np.any(truth["H"] != 0)  # Cargo-free still allows structural occlusion.
    truth["H"] *= multiplier
    np.savez_compressed(path / "truth.npz", **truth)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    meta["files"]["truth.npz"] = file_hash(path / "truth.npz")
    (path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="free-space channel reconstruction mismatch"):
        validate(path)


@pytest.mark.parametrize("common_phase", [0., .37])
@pytest.mark.parametrize("loaded", [False, True])
def test_free_space_reconstruction_accepts_normal_phase_and_blockage(tmp_path, common_phase, loaded):
    path = generate(configuration(common_phase, loaded), tmp_path)
    with np.load(path / "truth.npz", allow_pickle=False) as archive:
        assert np.any(archive["hardware_phi_rad"] != 0)
        assert np.any(archive["hardware_tau_s"] != 0)
        if loaded:
            assert np.any(archive["eta"] < 1)
        else:
            assert np.any(archive["H"] != 0)
    assert validate(path)["ok"]
    assert replay(path)["max_absolute_error"] <= 1e-18
