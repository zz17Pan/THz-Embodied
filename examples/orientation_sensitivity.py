"""Predict pilots at a candidate receiver position and body yaw using the published probe weights.

The model uses an unobstructed free-space channel, ideal hardware and zero common phase. Gauss–Hermite quadrature varies yaw at a fixed receiver position."""
import argparse
import json

import numpy as np

from thz_embodied.config import C0, array_spacing
from thz_embodied.probing import weights
from thz_embodied.observations import ObservationReader, validate_metadata
from thz_embodied.robot_geometry import receiver_elements
from thz_embodied.rf import channel


def _upa(shape, spacing):
    nz, nx = shape
    z, x = (np.arange(nz)-(nz-1)/2)*spacing[0], (np.arange(nx)-(nx-1)/2)*spacing[1]
    return np.array([[xx, 0., zz] for zz in z for xx in x])


def predict_pilots(meta, reference_m, body_yaw_rad, frame=0):
    """Explicit candidate position and BODY yaw; fixed mount rotation is composed."""
    validate_metadata(meta)
    if "receiver" not in meta or np.ndim(body_yaw_rad) != 0 or not np.isfinite(body_yaw_rad):
        raise ValueError("v2 static receiver calibration and finite candidate yaw required")
    array, rf, probe = (meta[key] for key in ("array", "rf", "probe"))
    center_spacing, spacing = array_spacing(array, rf["fc_hz"])
    centers = _upa(array["bs_shape"], center_spacing)+array["bs_center_m"]
    local_tx = _upa(array["tx_shape"], spacing)
    tx = (centers[:, None, :]+local_tx[None]).reshape(-1, 3)
    co, si = np.cos(body_yaw_rad), np.sin(body_yaw_rad)
    body = np.array([[co, -si, 0.], [si, co, 0.], [0., 0., 1.]])
    pose = body @ np.asarray(meta["receiver"]["mount"]["rotation_matrix"])
    rx = receiver_elements(reference_m, pose, _upa(array["rx_shape"], spacing))
    m, k = rf["tones"], len(centers)
    f = rf["fc_hz"]+(np.arange(m)-(m-1)/2)*rf["bandwidth_hz"]/m
    h = channel(tx, rx, f, np.ones(len(tx)), np.zeros(len(tx)), np.zeros(len(tx)), rf["fc_hz"])
    nt, nr = len(local_tx), len(rx)
    result = np.zeros((k, (m+k-1)//k), complex)
    local, w = weights(array, probe, frame)
    for a in range(k):
        tones = np.arange((a+probe["comb_offset"]) % k, m, k)
        result[a, :len(tones)] = np.sqrt(probe["power_w"])*np.einsum("r,mrt,t->m", w.conj(), h[tones, :, a*nt:(a+1)*nt], local[a])
    return result


def orientation_moments(meta, reference_m, yaw_mean_rad, yaw_variance_rad2, nodes=15, frame=0):
    """Compute the complex mean, covariance and pseudo-covariance by quadrature.

    Entries follow flattened [subarray, padded_comb_index] order, with zero padding. Use more nodes to check convergence for broad distributions."""
    if (np.ndim(yaw_variance_rad2) != 0 or not np.isfinite(yaw_variance_rad2) or
            yaw_variance_rad2 < 0 or type(nodes) is not int or not 3 <= nodes <= 65):
        raise ValueError("invalid yaw variance or quadrature budget")
    baseline = predict_pilots(meta, reference_m, yaw_mean_rad, frame)
    if baseline.size > 512:
        raise ValueError("reference example covariance budget limited to 512 complex entries")
    if yaw_variance_rad2 == 0:
        zero = np.zeros((baseline.size, baseline.size), complex)
        return {"mean": baseline, "covariance": zero, "pseudo_covariance": zero.copy()}
    x, weights = np.polynomial.hermite.hermgauss(nodes)
    weights /= np.sqrt(np.pi)
    predictions = np.array([predict_pilots(meta, reference_m, yaw_mean_rad+np.sqrt(2*yaw_variance_rad2)*xi, frame).ravel() for xi in x])
    mean = np.sum(weights[:, None]*predictions, axis=0)
    centered = predictions-mean
    covariance = np.einsum("n,ni,nj->ij", weights, centered, centered.conj())
    pseudo = np.einsum("n,ni,nj->ij", weights, centered, centered)
    return {"mean": mean.reshape(baseline.shape), "covariance": covariance, "pseudo_covariance": pseudo}


def main():
    # Load the adjacent yaw estimator when running Python in isolated mode.
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("causal_orientation",Path(__file__).with_name("causal_orientation.py"))
    causal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(causal)
    estimate_yaw = causal.estimate_yaw
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations")
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--reference", type=float, nargs=3, required=True, help="candidate receiver reference position in world coordinates (m)")
    parser.add_argument("--nodes", type=int, default=15)
    args = parser.parse_args()
    reader = ObservationReader(args.observations)
    meta = reader.metadata
    if "sensors" not in meta:
        parser.error("observations-v2 required")
    yaw = estimate_yaw(reader.read(), args.time, meta["sensors"]["nominal_noise_std"][1])
    if not yaw["valid"]:
        parser.error("prediction requires a valid yaw estimate at the query time")
    frame = int(np.searchsorted(reader.read()["time_s"], args.time, side="right")-1)
    if frame < 0:
        parser.error("time precedes first communication frame")
    result = orientation_moments(meta, args.reference, yaw["yaw_rad"], yaw["yaw_variance_rad2"], args.nodes, frame)
    print(json.dumps({"orientation": yaw, "candidate_reference_m": args.reference, "probe_frame": frame,
                      "assumptions": "ideal_hardware_free_space_eta1_fixed_local_weights",
                      "mean_real": result["mean"].real.tolist(), "mean_imag": result["mean"].imag.tolist(),
                      "covariance_trace": float(np.trace(result["covariance"]).real),
                      "quadrature_nodes": args.nodes, "calibrated_posterior": False}, allow_nan=False))


if __name__ == "__main__":
    main()
