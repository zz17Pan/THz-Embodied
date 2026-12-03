"""Compare sampled link distances and frequencies with declared source ranges."""
import re

import numpy as np


def _declaration(header, label, unit):
    """Parse each positive closed range in the source header. Missing, malformed and conflicting declarations receive separate status values."""
    start = re.compile(r"^valid\s+" + re.escape(label) + r"\s+range\s*:\s*(.*)$", re.I)
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    range_pattern = re.compile(number + r"\s*(?:to|[-–])\s*" + number + r"\s*" + re.escape(unit), re.I)
    declarations, bounds = [], []
    invalid = False
    for line in header:
        match = start.fullmatch(line.strip())
        if match is None:
            continue
        declarations.append(line)
        match = range_pattern.fullmatch(match.group(1).strip())
        if match is None:
            invalid = True
            continue
        low, high = map(float, match.groups())
        if not np.isfinite([low, high]).all() or not 0 < low <= high:
            invalid = True
        else:
            bounds.append((low, high))
    if not declarations:
        status = "missing"
    elif invalid:
        status = "invalid"
    elif len(set(bounds)) > 1:
        status = "conflicting"
    else:
        status = "valid"
    return {"declaration_status": status,
            "declared_bounds": list(bounds[0]) if status == "valid" else None,
            "declaration_lines": declarations}


def _compare(values, declaration):
    result = dict(declaration)
    result.update(actual_bounds=[float(values.min()), float(values.max())],
                  sample_count=int(values.size), comparison="unknown", outside_count=None)
    if declaration["declared_bounds"] is not None:
        low, high = declaration["declared_bounds"]
        count = int(np.count_nonzero((values < low) | (values > high)))
        result.update(outside_count=count,
                      comparison="outside_declared_range" if count else "within_declared_range")
    return result


def applicability_audit(cfg, frequencies_hz, subarray_m, rx_references_m):
    """Report sampled frequencies and Euclidean subarray-to-receiver distances alongside the ranges declared in the source header."""
    f, tx, rx = (np.asarray(a, dtype=float) for a in
                 (frequencies_hz, subarray_m, rx_references_m))
    if (f.ndim != 1 or not f.size or np.any(f <= 0) or
            tx.ndim != 2 or tx.shape[1] != 3 or not len(tx) or
            rx.ndim != 2 or rx.shape[1] != 3 or not len(rx) or
            any(not np.isfinite(a).all() for a in (f, tx, rx))):
        raise ValueError("invalid applicability audit geometry/frequencies")
    distances = np.linalg.norm(rx[:, None, :] - tx[None, :, :], axis=-1)
    if np.any(distances <= 0):
        raise ValueError("invalid applicability audit coincident references")
    frequency = _compare(f/1e9, _declaration(cfg.header, "frequency", "GHz"))
    distance = _compare(distances, _declaration(cfg.header, "distance", "m"))
    distance["per_subarray_actual_bounds"] = np.stack(
        [distances.min(axis=0), distances.max(axis=0)], axis=1).tolist()
    scenario_pattern = re.compile(r'''^Config file for scenario\s+["']([^"']+)["']\s*$''', re.I)
    scenarios = []
    for line in cfg.header:
        match = scenario_pattern.fullmatch(line.strip())
        if match is not None and match.group(1) not in scenarios:
            scenarios.append(match.group(1))
    return {"schema": "thz-source-applicability-v1", "scope": "sampled_frames_and_tones",
            "source_basename": cfg.path.name, "header_scenarios": scenarios,
            "source_verification": "unverified_source_declarations", "measurement_verified": False,
            "frequency_ghz": frequency, "distance_m": distance,
            "range_policy": "record_without_changing_simulation_parameters",
            "interpretation": "Frequency and distance comparisons use the ranges in the source header. Samples outside those ranges are extrapolations."}
