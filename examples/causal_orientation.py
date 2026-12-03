"""Estimate body yaw and yaw rate from the reports delivered by each query time.

The filter processes samples in source-time order and returns the estimate, age, validity and model covariance for that query."""
import argparse
import json

import numpy as np

from thz_embodied.observations import ObservationReader


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def estimate_yaw(obs, time_s, noise_std_rad, *, prior_yaw=0., prior_yaw_variance=np.pi**2,
                 prior_rate=0., prior_rate_variance=1., acceleration_density=.1, max_age_s=2.):
    """Estimate yaw from a time-zero prior and integrated white angular acceleration in rad²/s³.

    The validity rule uses two distinct source times, max_age_s and the estimated yaw variance."""
    values = (time_s, noise_std_rad, prior_yaw, prior_yaw_variance, prior_rate,
              prior_rate_variance, acceleration_density, max_age_s)
    if not all(np.ndim(v) == 0 and np.isfinite(v) for v in values):
        raise ValueError("orientation settings must be finite scalars")
    if (time_s < 0 or noise_std_rad < 0 or prior_yaw_variance <= 0 or
            prior_rate_variance <= 0 or acceleration_density <= 0 or max_age_s <= 0):
        raise ValueError("invalid orientation variance/time settings")
    source = np.asarray(obs["event_source_s"])
    arrival = np.asarray(obs["event_arrival_s"])
    selected = np.flatnonzero((obs["event_modality"] == 1) & obs["event_valid"] & (arrival <= time_s))
    # For repeated sample IDs, use the earliest arrival.
    rows, seen = [], set()
    for row in sorted(selected, key=lambda i: (arrival[i], str(obs["event_sample_id"][i]))):
        ident = str(obs["event_sample_id"][row])
        if ident in seen:
            continue
        seen.add(ident)
        if (not np.isfinite(source[row]) or not np.isfinite(arrival[row]) or
                source[row] < 0 or source[row] > arrival[row] or
                not np.isfinite(obs["event_value"][row, 0])):
            raise ValueError("invalid arrived yaw sample")
        rows.append(row)
    rows.sort(key=lambda i: (source[i], arrival[i], str(obs["event_sample_id"][i])))
    state = np.array([prior_yaw, prior_rate], float)
    covariance = np.diag([prior_yaw_variance, prior_rate_variance])

    def predict(dt, mean, cov):
        transition = np.array([[1., dt], [0., 1.]])
        process = acceleration_density * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
        return transition @ mean, transition @ cov @ transition.T + process

    previous = 0.
    for row in rows:
        state, covariance = predict(float(source[row]-previous), state, covariance)
        previous = float(source[row])
        variance = covariance[0, 0] + noise_std_rad**2
        if variance == 0:
            # At zero innovation variance, a second exact measurement must agree with the first.
            if abs(wrap(obs["event_value"][row, 0]-state[0])) > 1e-12:
                raise ValueError("inconsistent zero-variance yaw observations")
            continue
        gain = covariance[:, 0] / variance
        state += gain * wrap(obs["event_value"][row, 0]-state[0])
        residual = np.eye(2)-np.outer(gain, [1., 0.])
        covariance = residual @ covariance @ residual.T + noise_std_rad**2*np.outer(gain, gain)
        covariance = (covariance+covariance.T)/2
    state, covariance = predict(time_s-previous, state, covariance)
    latest = float(max(source[rows])) if rows else None
    age = float(time_s-latest) if rows else None
    enough = len(set(source[rows])) >= 2
    valid = bool(enough and age <= max_age_s and covariance[0, 0] < (np.pi/2)**2)
    return {"time_s": float(time_s), "yaw_rad": float(wrap(state[0])),
            "yaw_rate_radps": float(state[1]), "yaw_variance_rad2": float(covariance[0, 0]),
            "state_covariance": covariance.tolist(), "valid": valid,
            "latest_source_s": latest,
            "latest_arrival_s": float(max(arrival[rows])) if rows else None,
            "age_s": age, "sample_count": len(rows),
            "uncertainty_claim": "local_wrapped_angle_filter",
            "invalid_reason": None if valid else "insufficient_samples_stale_or_wide_uncertainty"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", help="directory containing observations.json and observations.npz")
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--prior-yaw", type=float, default=0.)
    parser.add_argument("--prior-yaw-variance", type=float, default=np.pi**2)
    parser.add_argument("--prior-rate", type=float, default=0.)
    parser.add_argument("--prior-rate-variance", type=float, default=1.)
    parser.add_argument("--acceleration-density", type=float, default=.1)
    parser.add_argument("--max-age", type=float, default=2.)
    args = parser.parse_args()
    reader = ObservationReader(args.observations)
    if "sensors" not in reader.metadata:
        parser.error("provide observation files with nominal yaw sensor calibration")
    result = estimate_yaw(reader.read(), args.time, reader.metadata["sensors"]["nominal_noise_std"][1],
                          prior_yaw=args.prior_yaw, prior_yaw_variance=args.prior_yaw_variance,
                          prior_rate=args.prior_rate, prior_rate_variance=args.prior_rate_variance,
                          acceleration_density=args.acceleration_density, max_age_s=args.max_age)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
