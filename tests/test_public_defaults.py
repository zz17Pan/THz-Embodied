"""Check the reference presets and their ideal-hardware settings."""
import pytest
import numpy as np

from thz_embodied.config import preset, validate_config
from thz_embodied.episode import compute
from thz_embodied.phase import resolve_policy


@pytest.mark.parametrize("name", ["quickstart", "two-stream", "twc-journal",
                                  "habitat-reference", "weak-nlos-demo", "calibrated-los-demo"])
def test_public_default_geometry_and_all_hardware_factors_are_explicitly_ideal(name):
    c = preset(name)
    assert c["schema"] == "thz-embodied-config-v2"
    assert c["world"]["rx_mount"]["parent"] == "carriage"
    assert c["world"]["robot"]["cargo"] and c["world"]["robot"]["pallet"]
    assert "mount_m" not in c["world"] and "load" not in c["world"]
    assert c["phase"] == {"schema": "thz-phase-policy-v1", "los_initial": "common",
                           "common_phase_rad": 0., "hardware_phase_std_rad": 0.}
    assert c["rf"]["phase_rate_radps"] == c["rf"]["delay_skew_s"] == 0.
    validate_config(c)
    # Use analytic geometry to isolate the phase defaults.
    c["backend"] = "analytic"
    c["sampling"] = {"frames":2, "dt_s":.02}
    c.pop("storage", None)
    c["rf"]["tones"] = 16
    _, truth, meta = compute(c)
    for key in ("hardware_initial_phi_rad", "hardware_phi_rad", "hardware_tau_s", "hardware_phase_rate_radps", "los_initial_phase_rad"):
        np.testing.assert_array_equal(truth[key], np.zeros_like(truth[key]))
    assert meta["schema"] == "thz-embodied-episode-v3"


def test_v2_phase_resolver_cannot_fall_back_to_legacy_when_called_directly():
    c = preset()
    c["schema"] = "thz-embodied-config-v2"
    c.pop("phase", None)
    with pytest.raises(ValueError, match="explicit"):
        resolve_policy(c)


def test_residual_extension_is_explicit_and_keeps_common_los():
    c = preset("hardware-residual-demo")
    assert c["schema"] == "thz-embodied-config-v2" and c["phase"]["los_initial"] == "common"
    c["sampling"]["frames"] = 2
    _, truth, meta = compute(c)
    assert meta["phase_model"]["relative_hardware"] == "unknown_residual"
    assert np.any(truth["hardware_phi_rad"] != 0) and np.any(truth["hardware_tau_s"] != 0)
    assert np.any(truth["hardware_phase_rate_radps"] != 0)


def test_journal_carrier_and_arrays():
    c = preset("twc-journal")
    assert c["rf"]["fc_hz"] == 300e9 and c["rf"]["bandwidth_hz"] == 4e9
    assert c["rf"]["tones"] == 512 and c["array"]["bs_shape"] == [2, 4]
    assert c["data"]["streams"] == 1
