"""TWC path-loss helpers based on parsed QuaDriGa config parameters."""

from __future__ import annotations

import numpy as np

from .twc_config import TWCScenarioConfig


def path_loss_db(cfg: TWCScenarioConfig, distance_m: np.ndarray, frequency_hz: float, shadow_fading_db: np.ndarray | float = 0.0) -> np.ndarray:
    """Compute PL_A log10(d) + PL_B + 20 log10(f_GHz) + SF."""

    d = np.asarray(distance_m, dtype=float)
    if np.any(d <= 0):
        raise ValueError("distance_m must be positive")
    f_ghz = float(frequency_hz) / 1e9
    if f_ghz <= 0:
        raise ValueError("frequency_hz must be positive")
    return cfg.get_float("PL_A") * np.log10(d) + cfg.get_float("PL_B") + 20.0 * np.log10(f_ghz) + np.asarray(shadow_fading_db, dtype=float)


def path_gain_linear(path_loss_db_value: np.ndarray) -> np.ndarray:
    """Convert path loss in dB to field-amplitude gain."""

    return 10.0 ** (-np.asarray(path_loss_db_value, dtype=float) / 20.0)
