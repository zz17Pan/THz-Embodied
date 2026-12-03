"""Analytic checks for the synthetic large-scale fading parameters."""
from pathlib import Path

import numpy as np
import pytest

from thz_embodied.twc_config import TWCScenarioConfig, parse_conf_file
from thz_embodied.twc_lsf import sample_lsf_sequence
from thz_embodied.twc_pathloss import path_loss_db, path_gain_linear


def scenario(**overrides):
    values = {"DS_mu": -8., "DS_sigma": .2, "DS_lambda": 3.,
              "KF_mu": 10., "KF_sigma": 2., "KF_lambda": 3.,
              "SF_sigma": 1., "SF_lambda": 3., "ds_kf": .3,
              "ds_sf": -.1, "sf_kf": .2, "PL_A": 20., "PL_B": 32.4}
    for field in ("AS_D", "AS_A", "ES_D", "ES_A", "XPR"):
        values.update({field+"_mu": 1., field+"_sigma": .1, field+"_lambda": 3.})
    values.update(overrides)
    return TWCScenarioConfig("synthetic_LOS", Path("synthetic.conf"), values, {}, ())


def test_conf_parses_values_units_and_source_range_without_frequency_veto(tmp_path):
    p = tmp_path/"synthetic_LOS_306321.conf"
    p.write_text("% Valid frequency range: 306-321 GHz\n"
                 "% Valid distance range: 10 to 38 m\n"
                 "DS_mu = -7.85 % log10(s)\nNumClusters = 4\n"
                 "SubpathMethod = legacy\nPL_A = 20;\nPL_B = 32.4\n", encoding="utf-8")
    cfg = parse_conf_file(p)
    assert cfg.valid_frequency_ghz == (306., 321.)
    assert cfg.valid_distance_m == (10., 38.)
    assert cfg.get_float("DS_mu") == -7.85
    assert cfg.get_int("NumClusters") == 4
    assert cfg.values["SubpathMethod"] == "legacy"
    assert cfg.comments["DS_mu"] == "log10(s)"
    # The frequency range comes from the parameter file.
    assert np.isfinite(path_loss_db(cfg, np.array([10.]), 300e9)).all()


def test_pathloss_is_field_gain_and_not_double_friis():
    cfg = scenario()
    pl = path_loss_db(cfg, np.array([1., 10.]), 313.5e9, np.array([0., 2.]))
    np.testing.assert_allclose(pl, [32.4+20*np.log10(313.5), 54.4+20*np.log10(313.5)])
    np.testing.assert_allclose(path_gain_linear(pl)**2, 10**(-pl/10))


def test_lsf_matches_independent_var1_reference_and_stays_fixed_at_rest():
    cfg = scenario()
    positions = np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    actual, report = sample_lsf_sequence(cfg, 3, seed=81, positions_m=positions, return_report=True)
    mus = np.array([-8., 10., 0., 1., 1., 1., 1., 1.])
    std = np.array([.2, 2., 1., .1, .1, .1, .1, .1])
    corr = np.eye(8)
    corr[0, 1] = corr[1, 0] = .3
    corr[0, 2] = corr[2, 0] = -.1
    corr[1, 2] = corr[2, 1] = .2
    covariance = std[:, None]*corr*std[None, :]
    rng = np.random.default_rng(81)
    expected = [rng.multivariate_normal(mus, covariance, method="svd")]
    for step in (0., 1.):
        rho = np.exp(-step/3.)
        innovation = rng.multivariate_normal(np.zeros(8), covariance*(1-rho*rho), method="svd")
        expected.append(mus+rho*(expected[-1]-mus)+innovation)
    matrix = np.stack([actual[key] for key in report["parameter_order"]], axis=-1)
    np.testing.assert_allclose(matrix, expected, atol=1e-12)
    np.testing.assert_allclose(matrix[0], matrix[1], rtol=0, atol=1e-14)
    assert report["fallback_reason"] == "none"
    assert report["lsf_uses_target_corr_matrix"]
    np.testing.assert_allclose(actual["DS_s"], 10**actual["DS_log10_s"])
    np.testing.assert_allclose(actual["AS_A_deg"], 10**actual["AS_A_log10_deg"])


@pytest.mark.parametrize("overrides, reason", [
    ({"ds_kf": .9, "ds_sf": .9, "sf_kf": -.9}, "correlation"),
    ({"ds_kf": .9, "ds_sf": 0., "sf_kf": 0., "KF_lambda": 100.}, "innovation"),
])
def test_non_psd_fallback_is_explicit_and_preserves_marginals(overrides, reason):
    cfg = scenario(**overrides)
    positions = np.array([[0., 0., 0.], [.01, 0., 0.]])
    values, report = sample_lsf_sequence(cfg, 2, seed=5, positions_m=positions, return_report=True)
    assert reason in report["lsf_model_status"]
    assert report["fallback_reason"] != "none"
    assert not report["lsf_uses_target_corr_matrix"]
    assert not report["stationary_covariance_exact"]
    assert report["effective_stationary_covariance_exact"]
    np.testing.assert_array_equal(report["effective_corr_matrix"], np.eye(8))
    assert all(np.isfinite(v).all() for v in values.values())


def test_missing_lambda_is_reported_not_full_spatial_continuity():
    cfg = scenario()
    del cfg.values["DS_lambda"]
    _, report = sample_lsf_sequence(cfg, 3, seed=2, positions_m=np.zeros((3,3)), return_report=True)
    assert report["lsf_model_status"] == "unavailable_in_config_fallback"
    assert report["effective_transition_rule"] == "legacy_independent_ar1_fallback"
    assert not report["lsf_uses_distance_aware_transition"]


def test_lsf_determinism_and_translation_invariance():
    cfg = scenario()
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    a = sample_lsf_sequence(cfg, 3, seed=2, positions_m=positions)
    b = sample_lsf_sequence(cfg, 3, seed=2, positions_m=positions+5.)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
