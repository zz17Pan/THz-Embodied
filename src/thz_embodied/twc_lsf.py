"""Large-scale fading samplers parameterized by TWC .conf statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .twc_config import TWCScenarioConfig
from .config import digest


def stable_config_hash(value):
    """Legacy metadata identifier; values are finite JSON-compatible data."""
    return digest(value)[:16]

COMPACT_LSF_MODEL_NAME = "compact_twc_lsf_ds_kf_sf_asd_asa_esd_esa_xpr_var1_v1"
COMPACT_LSF_MODEL_SEMANTICS = (
    "DS, KF, SF and the four angle spreads follow a stationary covariance-preserving VAR(1) process. "
    "The source supplies decorrelation distances and pairwise correlations. Unspecified pairwise correlations default to zero. "
    "XPR is sampled independently as a distance-dependent large-scale field."
)
LSF_PARAMETER_ORDER = (
    "DS_log10_s",
    "KF_dB",
    "SF_dB",
    "AS_D_log10_deg",
    "AS_A_log10_deg",
    "ES_D_log10_deg",
    "ES_A_log10_deg",
    "XPR_dB",
)
LSF_CORE_PARAMETER_ORDER = ("DS_log10_s", "KF_dB", "SF_dB")
LSF_STATUS_IMPLEMENTED = "implemented_for_DS_KF_SF_ASD_ASA_ESD_ESA_XPR_v1"
LSF_STATUS_IMPLEMENTED_WHERE_AVAILABLE = "implemented_where_fields_available"
LSF_STATUS_UNAVAILABLE_FALLBACK = "unavailable_in_config_fallback"
LSF_STATUS_FALLBACK_CORR = "fallback_due_to_non_psd_correlation"
LSF_STATUS_FALLBACK_Q = "fallback_due_to_non_psd_innovation_covariance"
LSF_STATUS_LEGACY = "legacy_independent_ar1_fallback"
LSF_NO_FALLBACK_REASON = "none"
LSF_TRANSITION_DISTANCE_AWARE_INDEPENDENT = "distance_aware_independent_ar1"
XPR_CORRELATION_STATUS = "assignment_keys_unavailable_assumed_independent_v1"

_SYMMETRY_ATOL = 1e-12
_PSD_ABS_TOL = 1e-12
_PSD_REL_TOL = 1e-10


@dataclass(frozen=True)
class _FieldSpec:
    field: str
    parameter: str
    mu_key: str | None
    sigma_key: str
    lambda_key: str
    domain: str
    default_mu: float | None = None
    derived_key: str | None = None


_FIELD_SPECS = (
    _FieldSpec("DS", "DS_log10_s", "DS_mu", "DS_sigma", "DS_lambda", "log10_s", derived_key="DS_s"),
    _FieldSpec("KF", "KF_dB", "KF_mu", "KF_sigma", "KF_lambda", "dB"),
    _FieldSpec("SF", "SF_dB", None, "SF_sigma", "SF_lambda", "dB", default_mu=0.0),
    _FieldSpec("AS_D", "AS_D_log10_deg", "AS_D_mu", "AS_D_sigma", "AS_D_lambda", "log10_deg", derived_key="AS_D_deg"),
    _FieldSpec("AS_A", "AS_A_log10_deg", "AS_A_mu", "AS_A_sigma", "AS_A_lambda", "log10_deg", derived_key="AS_A_deg"),
    _FieldSpec("ES_D", "ES_D_log10_deg", "ES_D_mu", "ES_D_sigma", "ES_D_lambda", "log10_deg", derived_key="ES_D_deg"),
    _FieldSpec("ES_A", "ES_A_log10_deg", "ES_A_mu", "ES_A_sigma", "ES_A_lambda", "log10_deg", derived_key="ES_A_deg"),
    _FieldSpec("XPR", "XPR_dB", "XPR_mu", "XPR_sigma", "XPR_lambda", "dB"),
)
_SPEC_BY_PARAMETER = {spec.parameter: spec for spec in _FIELD_SPECS}
_SPEC_BY_FIELD = {spec.field: spec for spec in _FIELD_SPECS}

LSF_DECORRELATION_KEYS = tuple(spec.lambda_key for spec in _FIELD_SPECS)
LSF_MARGINAL_KEYS = tuple(
    key
    for spec in _FIELD_SPECS
    for key in ((spec.mu_key,) if spec.mu_key is not None else ()) + (spec.sigma_key,)
)

_CORRELATION_ASSIGNMENTS: tuple[tuple[str, str, str], ...] = (
    ("DS", "KF", "ds_kf"),
    ("DS", "SF", "ds_sf"),
    ("KF", "SF", "sf_kf"),
    ("AS_D", "DS", "asD_ds"),
    ("AS_A", "DS", "asA_ds"),
    ("ES_D", "DS", "esD_ds"),
    ("ES_A", "DS", "esA_ds"),
    ("AS_D", "KF", "asD_kf"),
    ("AS_A", "KF", "asA_kf"),
    ("ES_D", "KF", "esD_kf"),
    ("ES_A", "KF", "esA_kf"),
    ("AS_D", "SF", "asD_sf"),
    ("AS_A", "SF", "asA_sf"),
    ("ES_D", "SF", "esD_sf"),
    ("ES_A", "SF", "esA_sf"),
    ("AS_D", "AS_A", "asD_asA"),
    ("ES_D", "AS_D", "esD_asD"),
    ("ES_A", "AS_D", "esA_asD"),
    ("ES_D", "AS_A", "esD_asA"),
    ("ES_A", "AS_A", "esA_asA"),
    ("ES_D", "ES_A", "esD_esA"),
)
_CORRELATION_KEY_BY_PAIR = {
    frozenset((left, right)): key for left, right, key in _CORRELATION_ASSIGNMENTS
}
LSF_CORRELATION_KEYS = tuple(key for _, _, key in _CORRELATION_ASSIGNMENTS)
LSF_REQUIRED_KEYS = LSF_MARGINAL_KEYS + LSF_DECORRELATION_KEYS


def sample_lsf_sequence(
    cfg: TWCScenarioConfig,
    num_frames: int,
    seed: int | np.random.Generator | None = None,
    frame_correlation: float = 0.98,
    positions_m: np.ndarray | None = None,
    frame_spacing_m: float = 1.0,
    return_report: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Sample large-scale fading sequences using the configured marginal and correlation statistics.

    The returned dictionary includes angle spreads and XPR when their parameters are available. Set return_report=True to include model status and fallback diagnostics."""

    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if not 0 <= frame_correlation < 1:
        raise ValueError("frame_correlation must be in [0,1)")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    deltas = _frame_deltas(num_frames, positions_m=positions_m, frame_spacing_m=frame_spacing_m)
    field_states = _field_states(cfg)
    report = _base_report(cfg, num_frames, frame_correlation, positions_m, frame_spacing_m, field_states)

    core_unusable = [param for param in LSF_CORE_PARAMETER_ORDER if field_states[param]["status"] != "eligible"]
    if core_unusable:
        lsf = _sample_lsf_legacy(cfg, num_frames, frame_correlation, rng)
        _set_fallback(
            report,
            status=LSF_STATUS_UNAVAILABLE_FALLBACK,
            lambda_status=LSF_STATUS_UNAVAILABLE_FALLBACK,
            corr_status=LSF_STATUS_UNAVAILABLE_FALLBACK,
            transition_status=LSF_STATUS_LEGACY,
            reason=f"core_lsf_fields_unavailable:{','.join(core_unusable)}",
        )
        return (lsf, report) if return_report else lsf

    outputs: dict[str, np.ndarray] = {}
    eligible_specs = [spec for spec in _FIELD_SPECS if str(field_states[spec.parameter]["status"]).startswith("eligible")]
    if eligible_specs:
        try:
            plan = _build_var1_plan(cfg, eligible_specs, deltas, report)
        except _LsfFallback as exc:
            plan = _build_identity_fallback_plan(
                cfg,
                eligible_specs,
                deltas,
                report,
                status=exc.status,
                corr_status=exc.corr_status,
                transition_status=exc.transition_status,
                reason=exc.reason,
            )
        outputs.update(_sample_lsf_from_plan(plan, rng))

    fallback_specs = [spec for spec in _FIELD_SPECS if field_states[spec.parameter]["status"] == "fallback_missing_lambda"]
    if fallback_specs:
        fallback_values = _sample_independent_ar1_fields(cfg, fallback_specs, num_frames, frame_correlation, rng)
        outputs.update(_lsf_output_from_matrix(fallback_specs, fallback_values))
        report["fallback_reason"] = _append_reason(report["fallback_reason"], "optional_fields_missing_lambda")
        if report["lsf_model_status"] == LSF_STATUS_IMPLEMENTED:
            report["lsf_model_status"] = LSF_STATUS_IMPLEMENTED_WHERE_AVAILABLE

    return (outputs, report) if return_report else outputs


def compact_lsf_model_metadata(
    status: str = LSF_STATUS_IMPLEMENTED,
    fallback_reason: str = LSF_NO_FALLBACK_REASON,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return stable metadata for the compact LSF model rule."""

    model_config = _compact_lsf_model_hash_payload()
    metadata: dict[str, Any] = {
        "channel_lsf_model_name": COMPACT_LSF_MODEL_NAME,
        "channel_lsf_model_hash": stable_config_hash(model_config),
        "channel_lsf_model_semantics": COMPACT_LSF_MODEL_SEMANTICS,
        "channel_lsf_model_status": str(status),
        "channel_lsf_fallback_reason": str(fallback_reason),
        "channel_lsf_parameter_order": list(LSF_PARAMETER_ORDER),
        "channel_lsf_xpr_correlation_status": XPR_CORRELATION_STATUS,
        "channel_lsf_assumed_zero_correlation_pair_count": 0,
        "channel_lsf_unavailable_correlation_pair_count": 0,
        "channel_lsf_excluded_fields": [],
    }
    if report is not None:
        metadata.update(
            {
                "channel_lsf_parameter_order": list(report.get("lsf_parameter_order", LSF_PARAMETER_ORDER)),
                "channel_lsf_xpr_correlation_status": str(report.get("xpr_correlation_status", XPR_CORRELATION_STATUS)),
                "channel_lsf_assumed_zero_correlation_pair_count": int(len(report.get("assumed_zero_correlation_pairs", []))),
                "channel_lsf_unavailable_correlation_pair_count": int(len(report.get("unavailable_correlation_pairs", []))),
                "channel_lsf_excluded_fields": list(report.get("excluded_lsf_fields", [])),
            }
        )
    return metadata


def compact_lsf_model_hash_payload() -> dict[str, Any]:
    """Expose the hash payload for tests and audit documentation."""

    return _compact_lsf_model_hash_payload()


def _compact_lsf_model_hash_payload() -> dict[str, Any]:
    return {
        "name": COMPACT_LSF_MODEL_NAME,
        "parameter_order": list(LSF_PARAMETER_ORDER),
        "unit_domains": {
            "DS_log10_s": "log10(s)",
            "DS_s": "s",
            "KF_dB": "dB",
            "SF_dB": "dB",
            "AS_D_log10_deg": "log10(deg)",
            "AS_D_deg": "deg",
            "AS_A_log10_deg": "log10(deg)",
            "AS_A_deg": "deg",
            "ES_D_log10_deg": "log10(deg)",
            "ES_D_deg": "deg",
            "ES_A_log10_deg": "log10(deg)",
            "ES_A_deg": "deg",
            "XPR_dB": "dB",
        },
        "field_eligibility_rule": (
            "DS/KF/ASD/ASA/ESD/ESA/XPR require finite mu/sigma/lambda with lambda>0 and sigma>=0; "
            "SF uses mu=0 with finite SF_sigma/SF_lambda; fields missing mu/sigma are excluded; "
            "fields missing lambda are not mixed into target Corr and may use explicit independent fallback"
        ),
        "assignment_correlation_mapping": [list(item) for item in _CORRELATION_ASSIGNMENTS],
        "assumed_zero_pair_rule": "eligible pair without assignment key is included in compact Corr with target correlation 0",
        "unavailable_pair_rule": "pair touching an excluded/fallback field is omitted from target Corr and reported as unavailable",
        "xpr_independent_rule": XPR_CORRELATION_STATUS,
        "spatial_correlation_rule": "rho_i=exp(-delta_distance_m/lambda_i)",
        "stationary_covariance_rule": "Q=Sigma-A@Sigma@A.T; fallback on non-micro projection",
        "psd_policy": {
            "symmetry_atol": _SYMMETRY_ATOL,
            "psd_abs_tol": _PSD_ABS_TOL,
            "psd_rel_tol": _PSD_REL_TOL,
            "micro_jitter_only": True,
        },
        "fallback_rule": (
            "core field unavailable -> legacy independent AR(1); target Corr/Sigma/Q non-PSD with lambdas available "
            "-> identity-correlation distance-aware independent AR(1), with explicit status/reason"
        ),
        "legacy_compatibility_rule": "historical DS_log10_s/DS_s/KF_dB/SF_dB outputs are preserved",
        "legacy_frame_correlation_default": 0.98,
    }


def _build_var1_plan(
    cfg: TWCScenarioConfig,
    specs: list[_FieldSpec],
    deltas_m: np.ndarray,
    report: dict[str, Any],
) -> dict[str, Any]:
    mus = _mus(cfg, specs)
    sigmas = _sigmas(cfg, specs)
    lambdas = _lambdas(cfg, specs)
    _validate_lambdas(lambdas, len(specs))
    corr, used_pairs = _corr_matrix(cfg, specs, report)
    target_corr = corr.copy()
    corr = _validate_symmetric_finite(corr, "Corr")
    corr_check = _psd_status(corr)
    report["corr_matrix_min_eig"] = corr_check["min_eig"]
    report["correlation_matrix_psd"] = corr_check["psd"]
    if corr_check["fallback"]:
        raise _LsfFallback(
            status=LSF_STATUS_FALLBACK_CORR,
            lambda_status="available",
            corr_status=LSF_STATUS_FALLBACK_CORR,
            transition_status="not_evaluated_due_to_correlation_fallback",
            reason=f"corr_matrix_min_eig={corr_check['min_eig']:.6e}",
        )

    if corr_check["jitter"] > 0.0:
        corr = corr + np.eye(corr.shape[0]) * float(corr_check["jitter"])
    sigma = np.diag(sigmas) @ corr @ np.diag(sigmas)
    sigma = _validate_symmetric_finite(sigma, "Sigma")
    sigma_check = _psd_status(sigma)
    if sigma_check["fallback"]:
        raise _LsfFallback(
            status=LSF_STATUS_FALLBACK_CORR,
            lambda_status="available",
            corr_status=LSF_STATUS_FALLBACK_CORR,
            transition_status="not_evaluated_due_to_sigma_fallback",
            reason=f"sigma_min_eig={sigma_check['min_eig']:.6e}",
        )
    if sigma_check["jitter"] > 0.0:
        sigma = sigma + np.eye(sigma.shape[0]) * float(sigma_check["jitter"])

    q_covs, min_q_eig, max_q_jitter = _precompute_q_covariances(sigma, lambdas, deltas_m)
    status = LSF_STATUS_IMPLEMENTED if len(specs) == len(_FIELD_SPECS) else LSF_STATUS_IMPLEMENTED_WHERE_AVAILABLE
    report.update(
        {
            "lambda_status": "available",
            "corr_status": "available",
            "transition_status": "available",
            "effective_transition_rule": "target_covariance_var1",
            "lsf_model_status": status,
            "fallback_reason": LSF_NO_FALLBACK_REASON,
            "target_corr_matrix": target_corr.tolist(),
            "effective_corr_matrix": corr.tolist(),
            "lsf_target_corr_matrix": target_corr.tolist(),
            "lsf_effective_corr_matrix": corr.tolist(),
            "used_correlation_pairs": used_pairs,
            "innovation_covariance_min_eig": None if min_q_eig is None else float(min_q_eig),
            "innovation_covariance_jitter": float(max_q_jitter),
            "stationary_covariance_exact": True,
            "effective_stationary_covariance_exact": True,
            "innovation_covariance_psd": True,
            "lsf_uses_distance_aware_transition": True,
            "lsf_uses_target_corr_matrix": True,
        }
    )
    return {
        "specs": specs,
        "mus": mus,
        "lambdas": lambdas,
        "sigma": sigma,
        "q_covs": q_covs,
        "deltas_m": deltas_m,
    }


def _build_identity_fallback_plan(
    cfg: TWCScenarioConfig,
    specs: list[_FieldSpec],
    deltas_m: np.ndarray,
    report: dict[str, Any],
    status: str,
    corr_status: str,
    reason: str,
    transition_status: str = LSF_TRANSITION_DISTANCE_AWARE_INDEPENDENT,
) -> dict[str, Any]:
    mus = _mus(cfg, specs)
    sigmas = _sigmas(cfg, specs)
    lambdas = _lambdas(cfg, specs)
    _validate_lambdas(lambdas, len(specs))
    corr = np.eye(len(specs), dtype=float)
    sigma = np.diag(sigmas) @ corr @ np.diag(sigmas)
    sigma = _validate_symmetric_finite(sigma, "IdentitySigma")
    sigma_check = _psd_status(sigma)
    if sigma_check["fallback"]:
        raise _LsfFallback(
            status=LSF_STATUS_UNAVAILABLE_FALLBACK,
            lambda_status="available",
            corr_status=corr_status,
            transition_status=LSF_STATUS_LEGACY,
            reason=f"identity_sigma_min_eig={sigma_check['min_eig']:.6e}",
        )
    if sigma_check["jitter"] > 0.0:
        sigma = sigma + np.eye(sigma.shape[0]) * float(sigma_check["jitter"])
    q_covs, min_q_eig, max_q_jitter = _precompute_q_covariances(sigma, lambdas, deltas_m)
    report.update(
        {
            "lambda_status": "available",
            "corr_status": corr_status,
            "transition_status": transition_status,
            "effective_transition_rule": LSF_TRANSITION_DISTANCE_AWARE_INDEPENDENT,
            "lsf_model_status": status,
            "fallback_reason": reason,
            "effective_corr_matrix": corr.tolist(),
            "lsf_effective_corr_matrix": corr.tolist(),
            "innovation_covariance_min_eig": None if min_q_eig is None else float(min_q_eig),
            "innovation_covariance_jitter": float(max_q_jitter),
            "stationary_covariance_exact": False,
            "effective_stationary_covariance_exact": True,
            "innovation_covariance_psd": True,
            "lsf_uses_distance_aware_transition": True,
            "lsf_uses_target_corr_matrix": False,
        }
    )
    return {
        "specs": specs,
        "mus": mus,
        "lambdas": lambdas,
        "sigma": sigma,
        "q_covs": q_covs,
        "deltas_m": deltas_m,
    }


def _sample_lsf_from_plan(plan: dict[str, Any], rng: np.random.Generator) -> dict[str, np.ndarray]:
    specs: list[_FieldSpec] = plan["specs"]
    mus = plan["mus"]
    sigma = plan["sigma"]
    lambdas = plan["lambdas"]
    deltas_m = plan["deltas_m"]
    q_covs = plan["q_covs"]
    num_frames = int(deltas_m.shape[0]) + 1
    out = np.zeros((num_frames, len(specs)), dtype=float)
    out[0] = rng.multivariate_normal(mus, sigma, method="svd")
    for q in range(1, num_frames):
        rho = np.exp(-float(deltas_m[q - 1]) / lambdas)
        a = np.diag(rho)
        innov = rng.multivariate_normal(np.zeros(len(specs), dtype=float), q_covs[q - 1], method="svd")
        out[q] = mus + a @ (out[q - 1] - mus) + innov
    return _lsf_output_from_matrix(specs, out)


def _sample_lsf_legacy(
    cfg: TWCScenarioConfig,
    num_frames: int,
    frame_correlation: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    specs = [_SPEC_BY_PARAMETER[param] for param in LSF_CORE_PARAMETER_ORDER]
    values = _sample_independent_ar1_fields(cfg, specs, num_frames, frame_correlation, rng)
    return _lsf_output_from_matrix(specs, values)


def _sample_independent_ar1_fields(
    cfg: TWCScenarioConfig,
    specs: list[_FieldSpec],
    num_frames: int,
    rho: float,
    rng: np.random.Generator,
) -> np.ndarray:
    mus = _mus(cfg, specs)
    sigmas = _sigmas(cfg, specs)
    out = np.zeros((num_frames, len(specs)), dtype=float)
    for j, (mu, sigma) in enumerate(zip(mus, sigmas)):
        out[0, j] = mu if sigma == 0 else rng.normal(mu, sigma)
    innov_sigma = sigmas * np.sqrt(max(1.0 - rho * rho, 0.0))
    for i in range(1, num_frames):
        for j, sigma in enumerate(innov_sigma):
            out[i, j] = mus[j] if sigmas[j] == 0 else mus[j] + rho * (out[i - 1, j] - mus[j]) + rng.normal(0.0, sigma)
    return out


def _lsf_output_from_matrix(specs: list[_FieldSpec], values: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for idx, spec in enumerate(specs):
        value = np.asarray(values[:, idx], dtype=float)
        out[spec.parameter] = value
        if spec.derived_key is not None:
            if spec.domain == "log10_s":
                out[spec.derived_key] = 10.0 ** value
            elif spec.domain == "log10_deg":
                out[spec.derived_key] = 10.0 ** value
    return out


def _base_report(
    cfg: TWCScenarioConfig,
    num_frames: int,
    frame_correlation: float,
    positions_m: np.ndarray | None,
    frame_spacing_m: float,
    field_states: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    missing = [key for key in LSF_REQUIRED_KEYS if key not in cfg.values]
    excluded = [param for param, state in field_states.items() if str(state["status"]).startswith("excluded")]
    fallback = [param for param, state in field_states.items() if str(state["status"]).startswith("fallback")]
    assumed_zero, unavailable = _classify_pairs(cfg, field_states)
    return {
        "lsf_model_name": COMPACT_LSF_MODEL_NAME,
        "lsf_model_status": LSF_STATUS_IMPLEMENTED,
        "lambda_status": "available" if not fallback else "partially_unavailable",
        "corr_status": "available",
        "transition_status": "available",
        "fallback_reason": LSF_NO_FALLBACK_REASON,
        "lsf_required_keys_present": len(missing) == 0,
        "lsf_missing_keys": missing,
        "frame_spacing_m": float(frame_spacing_m),
        "positions_m_present": positions_m is not None,
        "num_frames": int(num_frames),
        "legacy_frame_correlation": float(frame_correlation),
        "lsf_parameter_order": list(LSF_PARAMETER_ORDER),
        "parameter_order": list(LSF_PARAMETER_ORDER),
        "lsf_field_status_by_parameter": field_states,
        "excluded_lsf_fields": excluded,
        "fallback_lsf_fields": fallback,
        "assumed_zero_correlation_pairs": assumed_zero,
        "unavailable_correlation_pairs": unavailable,
        "xpr_correlation_status": XPR_CORRELATION_STATUS,
        "target_corr_matrix": None,
        "effective_corr_matrix": None,
        "lsf_target_corr_matrix": None,
        "lsf_effective_corr_matrix": None,
        "used_correlation_pairs": [],
        "corr_matrix_min_eig": None,
        "correlation_matrix_psd": None,
        "innovation_covariance_min_eig": None,
        "innovation_covariance_psd": None,
        "innovation_covariance_jitter": 0.0,
        "stationary_covariance_exact": False,
        "effective_stationary_covariance_exact": False,
        "lsf_uses_distance_aware_transition": False,
        "lsf_uses_target_corr_matrix": False,
        "effective_transition_rule": None,
    }


def _set_fallback(
    report: dict[str, Any],
    status: str,
    lambda_status: str,
    corr_status: str,
    transition_status: str,
    reason: str,
) -> None:
    report.update(
        {
            "lsf_model_status": status,
            "lambda_status": lambda_status,
            "corr_status": corr_status,
            "transition_status": transition_status,
            "fallback_reason": reason,
            "effective_corr_matrix": None,
            "lsf_effective_corr_matrix": None,
            "innovation_covariance_psd": False if status == LSF_STATUS_FALLBACK_Q else report.get("innovation_covariance_psd"),
            "stationary_covariance_exact": False,
            "effective_stationary_covariance_exact": False,
            "lsf_uses_distance_aware_transition": False,
            "lsf_uses_target_corr_matrix": False,
            "effective_transition_rule": LSF_STATUS_LEGACY,
        }
    )


def _field_states(cfg: TWCScenarioConfig) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for spec in _FIELD_SPECS:
        missing_mu = [] if spec.mu_key is None or spec.mu_key in cfg.values else [spec.mu_key]
        missing_sigma = [] if spec.sigma_key in cfg.values else [spec.sigma_key]
        if missing_mu or missing_sigma:
            states[spec.parameter] = {
                "field": spec.field,
                "status": "excluded_missing_mu_sigma",
                "mu_key": spec.mu_key,
                "sigma_key": spec.sigma_key,
                "lambda_key": spec.lambda_key,
                "missing_keys": missing_mu + missing_sigma,
                "domain": spec.domain,
            }
            continue
        missing_lambda = [] if spec.lambda_key in cfg.values else [spec.lambda_key]
        if missing_lambda:
            states[spec.parameter] = {
                "field": spec.field,
                "status": "fallback_missing_lambda",
                "mu_key": spec.mu_key,
                "sigma_key": spec.sigma_key,
                "lambda_key": spec.lambda_key,
                "missing_keys": missing_lambda,
                "domain": spec.domain,
            }
            continue
        try:
            mu = spec.default_mu if spec.mu_key is None else cfg.get_float(spec.mu_key)
            sigma = cfg.get_float(spec.sigma_key)
            lamb = cfg.get_float(spec.lambda_key)
            ok = np.isfinite(mu) and np.isfinite(sigma) and np.isfinite(lamb) and sigma >= 0.0 and lamb > 0.0
        except Exception:
            ok = False
        status = "eligible_independent_xpr" if ok and spec.field == "XPR" else "eligible"
        if not ok:
            status = "excluded_invalid_mu_sigma_lambda"
        states[spec.parameter] = {
            "field": spec.field,
            "status": status if spec.field == "XPR" else ("eligible" if status == "eligible" else status),
            "mu_key": spec.mu_key,
            "sigma_key": spec.sigma_key,
            "lambda_key": spec.lambda_key,
            "missing_keys": [],
            "domain": spec.domain,
        }
    return states


def _classify_pairs(cfg: TWCScenarioConfig, field_states: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assumed_zero: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    for i, left_spec in enumerate(_FIELD_SPECS):
        for right_spec in _FIELD_SPECS[i + 1 :]:
            left_status = str(field_states[left_spec.parameter]["status"])
            right_status = str(field_states[right_spec.parameter]["status"])
            pair_key = _CORRELATION_KEY_BY_PAIR.get(frozenset((left_spec.field, right_spec.field)))
            both_eligible = left_status.startswith("eligible") and right_status.startswith("eligible")
            if not both_eligible:
                unavailable.append(
                    {
                        "left": left_spec.parameter,
                        "right": right_spec.parameter,
                        "assignment_key": pair_key,
                        "reason": "field_not_in_target_corr_block",
                        "left_status": left_status,
                        "right_status": right_status,
                    }
                )
                continue
            if "XPR" in {left_spec.field, right_spec.field}:
                assumed_zero.append(
                    {
                        "left": left_spec.parameter,
                        "right": right_spec.parameter,
                        "assignment_key": None,
                        "target_correlation": 0.0,
                        "reason": "xpr_assignment_correlation_keys_unavailable",
                        "source": "xpr_independent_v1",
                    }
                )
                continue
            if pair_key is None or pair_key not in cfg.values:
                assumed_zero.append(
                    {
                        "left": left_spec.parameter,
                        "right": right_spec.parameter,
                        "assignment_key": pair_key,
                        "target_correlation": 0.0,
                        "reason": "assignment_key_absent_in_conf",
                        "source": "compact_assumed_zero",
                    }
                )
    return assumed_zero, unavailable


def _corr_matrix(cfg: TWCScenarioConfig, specs: list[_FieldSpec], report: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    idx = {spec.field: i for i, spec in enumerate(specs)}
    corr = np.eye(len(specs), dtype=float)
    used_pairs: list[dict[str, Any]] = []
    for left, right, key in _CORRELATION_ASSIGNMENTS:
        if left not in idx or right not in idx:
            continue
        if key not in cfg.values:
            continue
        value = cfg.get_float(key)
        corr[idx[left], idx[right]] = value
        corr[idx[right], idx[left]] = value
        used_pairs.append(
            {
                "left": _SPEC_BY_FIELD[left].parameter,
                "right": _SPEC_BY_FIELD[right].parameter,
                "assignment_key": key,
                "target_correlation": float(value),
                "source": "twc_assignment_key",
            }
        )
    report["used_correlation_pairs"] = used_pairs
    return corr, used_pairs


def _precompute_q_covariances(sigma: np.ndarray, lambdas: np.ndarray, deltas_m: np.ndarray) -> tuple[list[np.ndarray], float | None, float]:
    q_covs: list[np.ndarray] = []
    min_q_eig = float("inf")
    max_q_jitter = 0.0
    for delta in deltas_m:
        rho = np.exp(-float(delta) / lambdas)
        a = np.diag(rho)
        q_cov = sigma - a @ sigma @ a.T
        q_cov = _validate_symmetric_finite(q_cov, "Q")
        q_check = _psd_status(q_cov)
        min_q_eig = min(min_q_eig, float(q_check["min_eig"]))
        max_q_jitter = max(max_q_jitter, float(q_check["jitter"]))
        if q_check["fallback"]:
            raise _LsfFallback(
                status=LSF_STATUS_FALLBACK_Q,
                lambda_status="available",
                corr_status="available",
                transition_status=LSF_STATUS_FALLBACK_Q,
                reason=f"innovation_covariance_min_eig={q_check['min_eig']:.6e}",
            )
        if q_check["jitter"] > 0.0:
            q_cov = q_cov + np.eye(q_cov.shape[0]) * float(q_check["jitter"])
        q_covs.append(q_cov)
    return q_covs, (None if len(deltas_m) == 0 else float(min_q_eig)), float(max_q_jitter)


def _frame_deltas(num_frames: int, positions_m: np.ndarray | None, frame_spacing_m: float) -> np.ndarray:
    if num_frames <= 1:
        return np.zeros(0, dtype=float)
    if positions_m is not None:
        positions = np.asarray(positions_m, dtype=float)
        if positions.ndim != 2 or positions.shape[0] != num_frames:
            raise ValueError("positions_m must have shape [num_frames,D]")
        deltas = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    else:
        if frame_spacing_m <= 0:
            raise ValueError("frame_spacing_m must be positive")
        deltas = np.full(num_frames - 1, float(frame_spacing_m), dtype=float)
    if not np.all(np.isfinite(deltas)) or np.any(deltas < 0.0):
        raise ValueError("frame deltas must be finite and nonnegative")
    return deltas


def _validate_symmetric_finite(matrix: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(matrix, dtype=float)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise _LsfFallback(LSF_STATUS_UNAVAILABLE_FALLBACK, "available", "unavailable", "not_evaluated", f"{name}_shape_invalid")
    if not np.all(np.isfinite(value)):
        raise _LsfFallback(LSF_STATUS_UNAVAILABLE_FALLBACK, "available", "unavailable", "not_evaluated", f"{name}_non_finite")
    sym = 0.5 * (value + value.T)
    if float(np.max(np.abs(value - value.T))) > _SYMMETRY_ATOL:
        raise _LsfFallback(LSF_STATUS_UNAVAILABLE_FALLBACK, "available", "unavailable", "not_evaluated", f"{name}_not_symmetric")
    return sym


def _psd_status(matrix: np.ndarray) -> dict[str, Any]:
    eig = np.linalg.eigvalsh(matrix)
    min_eig = float(np.min(eig))
    scale = max(1.0, float(np.max(np.abs(eig))))
    micro_tol = max(_PSD_ABS_TOL, _PSD_REL_TOL * scale)
    jitter = 0.0
    fallback = False
    if min_eig < -micro_tol:
        fallback = True
    elif min_eig < 0.0:
        jitter = -min_eig + micro_tol
    return {
        "psd": not fallback,
        "fallback": fallback,
        "min_eig": min_eig,
        "jitter": float(jitter),
        "micro_tol": float(micro_tol),
    }


def _validate_lambdas(lambdas: np.ndarray, expected: int) -> None:
    value = np.asarray(lambdas, dtype=float)
    if value.ndim != 1 or value.shape[0] != expected:
        raise _LsfFallback(LSF_STATUS_UNAVAILABLE_FALLBACK, LSF_STATUS_UNAVAILABLE_FALLBACK, "available", LSF_STATUS_LEGACY, "lambda_shape_invalid")
    if not np.all(np.isfinite(value)) or np.any(value <= 0.0):
        raise _LsfFallback(
            LSF_STATUS_UNAVAILABLE_FALLBACK,
            LSF_STATUS_UNAVAILABLE_FALLBACK,
            "available",
            LSF_STATUS_LEGACY,
            "lambda_non_finite_or_nonpositive",
        )


def _mus(cfg: TWCScenarioConfig, specs: list[_FieldSpec]) -> np.ndarray:
    values = []
    for spec in specs:
        values.append(float(spec.default_mu) if spec.mu_key is None else cfg.get_float(spec.mu_key))
    return np.asarray(values, dtype=float)


def _sigmas(cfg: TWCScenarioConfig, specs: list[_FieldSpec]) -> np.ndarray:
    return np.asarray([cfg.get_float(spec.sigma_key) for spec in specs], dtype=float)


def _lambdas(cfg: TWCScenarioConfig, specs: list[_FieldSpec]) -> np.ndarray:
    return np.asarray([cfg.get_float(spec.lambda_key) for spec in specs], dtype=float)


def _append_reason(existing: str, reason: str) -> str:
    if not existing or existing == LSF_NO_FALLBACK_REASON:
        return reason
    if reason in existing.split(";"):
        return existing
    return f"{existing};{reason}"


class _LsfFallback(Exception):
    def __init__(self, status: str, lambda_status: str, corr_status: str, transition_status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.lambda_status = lambda_status
        self.corr_status = corr_status
        self.transition_status = transition_status
        self.reason = reason
