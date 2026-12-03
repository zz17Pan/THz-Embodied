"""Direct-path phase and pilot invariants."""
import copy
import json

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.episode import compute, generate, validate, replay, file_hash
from thz_embodied.observations import ObservationReader


def configuration(statistical=True):
    c = preset("weak-nlos-demo" if statistical else "quickstart")
    c["sampling"].update(frames=3, dt_s=.5)
    # Controlled unobstructed phase experiment, above the mast/load envelope.
    c["world"]["robot"]["cargo"] = False
    c["world"]["rx_mount"].update(parent="base", translation_m=[0., 0., 2.5])
    if statistical:
        c["channel"]["mode"] = "los_only"
    c["rf"].update(phase_rate_radps=0., delay_skew_s=0.)
    c["probe"]["noise_variance"] = 0.
    c["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "common",
                  "common_phase_rad": .37, "hardware_phase_std_rad": 0.}
    return c


def invariant(y):
    x = y[:, :3, 0]
    assert np.all(abs(x) > 1e-20)
    x = x / abs(x)
    return x[:, 1]**2 * x[:, 0].conj() * x[:, 2].conj()


@pytest.mark.parametrize("statistical", [False, True])
def test_common_los_phase_scales_actual_channel_and_cancels_in_pilot_product(statistical):
    c = configuration(statistical)
    a, t, meta = compute(c)
    b = copy.deepcopy(c); b["phase"]["common_phase_rad"] += .9
    o, u, _ = compute(b)
    np.testing.assert_allclose(u["H"], t["H"]*np.exp(.9j), rtol=2e-13, atol=1e-20)
    np.testing.assert_allclose(invariant(o["pilot_raw_y"]), invariant(a["pilot_raw_y"]), atol=2e-13)
    np.testing.assert_array_equal(t["hardware_phi_rad"], np.zeros((3, 8)))
    np.testing.assert_allclose(t["los_initial_phase_rad"], np.full(8, .37), atol=0)
    assert meta["phase_model"]["relative_hardware"] == "ideal_zero"
    assert meta["phase_model"]["hardware_state_access"] == "privileged_truth_only"


def test_legacy_independent_phase_is_preserved_and_has_noncommon_residual():
    from legacy_config import legacy_preset
    c = legacy_preset("weak-nlos-demo"); c["sampling"]["frames"] = 3
    _, old, _ = compute(c)
    c["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "independent_legacy",
                  "common_phase_rad": 0., "hardware_phase_std_rad": .02}
    _, explicit, meta = compute(c)
    for name in old:
        np.testing.assert_array_equal(old[name], explicit[name])
    phi = explicit["los_initial_phase_rad"]
    residual = np.angle(np.exp(1j*(2*phi[1]-phi[0]-phi[2])))
    assert abs(residual) > .1
    assert meta["phase_model"]["relative_hardware"] == "unknown_residual"


def test_hardware_std_changes_only_relative_hardware_and_predicts_pilot_phase():
    c = configuration(); a, t, _ = compute(c)
    c["phase"]["hardware_phase_std_rad"] = .2
    o, u, meta = compute(c)
    np.testing.assert_array_equal(t["path_gain_complex"], u["path_gain_complex"])
    np.testing.assert_array_equal(t["hardware_tau_s"], u["hardware_tau_s"])
    phi = u["hardware_initial_phi_rad"]
    assert phi[0] == 0 and np.any(phi != 0)
    factor = np.exp(1j*(2*phi[1]-phi[0]-phi[2]))
    np.testing.assert_allclose(invariant(o["pilot_raw_y"]), invariant(a["pilot_raw_y"])*factor, atol=2e-13)
    assert meta["phase_model"]["relative_hardware"] == "unknown_residual"
    c["phase"]["hardware_phase_std_rad"] = .4
    _, v, _ = compute(c)
    np.testing.assert_array_equal(v["hardware_initial_phi_rad"], 2*phi)
    c["data"]["streams"] = 2
    _, w, _ = compute(c)
    np.testing.assert_array_equal(v["H"], w["H"])


def test_common_override_does_not_resample_nlos_or_lsf():
    c = preset("weak-nlos-demo"); c["sampling"]["frames"] = 3
    _, a, _ = compute(c)
    c["phase"] = configuration()["phase"]
    _, b, _ = compute(c)
    np.testing.assert_array_equal(a["path_gain_complex"][:, :, 1:], b["path_gain_complex"][:, :, 1:])
    for name in a:
        if name.startswith("lsf_") or name in ("path_toa_s", "path_aod_rad", "path_aoa_rad"):
            np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("field,value", [("phase_rate_radps", .03), ("delay_skew_s", 2e-12)])
def test_zero_initial_phase_std_does_not_hide_rate_or_delay_mismatch(field, value):
    c = configuration(); c["rf"][field] = value
    _, t, meta = compute(c)
    assert meta["phase_model"]["relative_hardware"] == "unknown_residual"
    assert not meta["phase_model"]["nominal_direct_phase_compatible"]
    if field == "phase_rate_radps":
        expected = np.arange(8)/7*.03
        np.testing.assert_array_equal(t["hardware_phase_rate_radps"], expected)
        np.testing.assert_array_equal(t["hardware_phi_rad"][2], expected)
    else:
        assert np.any(t["hardware_tau_s"] != 0)


def test_ideal_phase_defaults_and_calibration_metadata():
    c = preset("calibrated-los-demo")
    assert c["phase"]["los_initial"] == "common"
    c["sampling"]["frames"] = 2
    _, _, meta = compute(c)
    assert meta["phase_model"]["nominal_direct_phase_compatible"]
    assert not meta["capabilities"]["measurement_calibrated"]
    assert preset("twc-journal")["phase"] == c["phase"]


@pytest.mark.parametrize("field,value", [("los_initial", "unrecognized"),
    ("hardware_phase_std_rad", -.01), ("hardware_phase_std_rad", True),
    ("common_phase_rad", float("nan")), ("common_phase_rad", [0.])])
def test_invalid_phase_policy_rejected(field, value):
    c = configuration(); c["phase"][field] = value
    with pytest.raises(ValueError):
        compute(c)


@pytest.mark.parametrize("field", ["los_initial_phase_rad", "hardware_initial_phi_rad",
                                  "hardware_phase_rate_radps", "phase_model"])
def test_phase_policy_archives_replay_isolate_and_reject_semantic_tampering(tmp_path, field):
    p = generate(configuration(), tmp_path)
    assert replay(p)["max_absolute_error"] <= 1e-18
    reader = ObservationReader(p)
    assert not any("phase" in key or "hardware" in key for key in reader.read())
    assert "phase" not in reader.metadata and "phase_model" not in reader.metadata
    meta = json.loads((p/"manifest.json").read_text(encoding="utf-8"))
    if field == "phase_model":
        meta[field]["relative_hardware"] = "known_calibration"
    else:
        with np.load(p/"truth.npz", allow_pickle=False) as z:
            t = dict(z)
        t[field] += .4
        np.savez_compressed(p/"truth.npz", **t)
        meta["files"]["truth.npz"] = file_hash(p/"truth.npz")
    (p/"manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="phase"):
        validate(p)
