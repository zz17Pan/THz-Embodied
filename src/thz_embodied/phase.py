"""Explicit direct-path phase and relative hardware residuals, kept offline."""
import copy

import numpy as np

from .config import realization_key, seed_for


def resolve_policy(config):
    """Resolve the direct-path and hardware phase settings for the configuration schema."""
    if config.get("schema") == "thz-embodied-config-v2" and "phase" not in config:
        raise ValueError("config-v2 requires explicit phase policy")
    policy = copy.deepcopy(config.get("phase", {
        "schema": "thz-phase-policy-v1",
        "los_initial": "independent_legacy" if "channel" in config else "common",
        "common_phase_rad": 0., "hardware_phase_std_rad": .02}))
    keys = {"schema", "los_initial", "common_phase_rad", "hardware_phase_std_rad"}
    if (not isinstance(policy, dict) or set(policy) != keys or
            policy["schema"] != "thz-phase-policy-v1" or
            policy["los_initial"] not in ("common", "independent_legacy")):
        raise ValueError("invalid phase policy")
    for key in ("common_phase_rad", "hardware_phase_std_rad"):
        value = policy[key]
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError("invalid phase number: " + key)
    if policy["hardware_phase_std_rad"] < 0:
        raise ValueError("phase standard deviation must be nonnegative")
    if policy["los_initial"] == "independent_legacy":
        if "channel" not in config or policy["common_phase_rad"] != 0:
            raise ValueError("legacy phase requires statistical channel and zero unused common phase")
    return policy


def phase_state(config, k, times):
    """Generate initial path phase and relative hardware offsets from their random streams.

    The phase standard deviation applies before referencing to element zero. Relative phases at the other elements have variance 2*std**2 and shared covariance std**2."""
    policy = resolve_policy(config)
    seed, parent, rf = config["seed"], realization_key(config), config["rf"]
    if policy["los_initial"] == "common":
        initial = np.full(k, float(policy["common_phase_rad"]))
    else:
        path_seed = seed_for(seed, parent, "paths")
        initial = np.array([np.random.default_rng(seed_for(
            seed_for(path_seed, str(a), "subarray"), "paths", "los-initial-phase"
        )).uniform(-np.pi, np.pi) for a in range(k)])
    rng = np.random.default_rng(seed_for(seed, parent, "hardware"))
    phi0 = rng.normal(0, policy["hardware_phase_std_rad"], k); phi0 -= phi0[0]
    tau = rng.normal(0, rf["delay_skew_s"], k); tau -= tau[0]
    rates = np.arange(k)/max(k-1, 1)*rf["phase_rate_radps"]
    phi = np.stack([phi0+rates*t for t in times])
    delays = np.broadcast_to(tau, (len(times), k)).copy()
    ideal = (policy["hardware_phase_std_rad"] == 0 and
             rf["delay_skew_s"] == 0 and rf["phase_rate_radps"] == 0)
    report = {"schema": "thz-phase-model-v1", "policy": policy,
              "direct_path_initial_phase": policy["los_initial"],
              "relative_hardware": "ideal_zero" if ideal else "unknown_residual",
              "hardware_state_access": "privileged_truth_only",
              "hardware_reference_subarray": 0,
              "phase_std_semantics": "iid_before_subtracting_reference",
              "hardware_rate_rule": "k_over_K_minus_one_times_configured_rate",
              "nominal_direct_phase_compatible": ideal and policy["los_initial"] == "common",
              "nlos_phase_policy": "independent_snapshot_unchanged" if "channel" in config else "not_applicable"}
    return {"los_initial_phase_rad": initial, "hardware_initial_phi_rad": phi0,
            "hardware_phase_rate_radps": rates, "hardware_phi_rad": phi,
            "hardware_tau_s": delays}, report
