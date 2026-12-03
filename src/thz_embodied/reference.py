"""Nominal reference-SNR calibration at a fixed receiver pose."""

import numpy as np

from .config import load_config, validate_config, digest
from .world import World, rotation_z
from .robot_geometry import receiver_elements
from .rf import channel, pilots
from .probing import weights

REFERENCE_SNR_DB = (-5., 0., 5., 10., 15.)


def reference_snr(config, reference_m=(.45, 2.68, 1.03), body_yaw_rad=0.,
                  snr_db=None):
    """Average |wᴴ H_nom f|² over the probe cycle and active comb tones.

    The nominal channel uses an unobstructed isotropic free-space spherical wave, ideal hardware and zero initial phase. The caller can specify the reference pose."""
    # Calibration uses a single channel matrix and one probe at a time.
    recipe = load_config(config)
    recipe["sampling"] = {"frames": 1, "dt_s": recipe["sampling"]["dt_s"]}
    recipe.pop("storage", None)
    c = validate_config(recipe, streaming=True)
    reference = np.asarray(reference_m, dtype=float)
    levels = c["probe"].get("snr_db_levels", REFERENCE_SNR_DB) if snr_db is None else snr_db
    snrs = np.asarray(levels, dtype=float)
    if (reference.shape != (3,) or not np.all(np.isfinite(reference)) or
            not np.ndim(body_yaw_rad) == 0 or not np.isfinite(body_yaw_rad) or
            snrs.ndim != 1 or not len(snrs) or not np.all(np.isfinite(snrs))):
        raise ValueError("invalid fixed reference pose/SNR values")
    if c["schema"] != "thz-embodied-config-v2":
        raise ValueError("explicit receiver mount required for reference SNR")
    world = World(c, streaming=True)
    rotation = rotation_z(body_yaw_rad) @ np.asarray(c["world"]["rx_mount"]["rotation_matrix"])
    rx = receiver_elements(reference, rotation, world.rx_local)
    rf = c["rf"]
    freqs = rf["fc_hz"] + (np.arange(rf["tones"])-(rf["tones"]-1)/2)*rf["bandwidth_hz"]/rf["tones"]
    h = channel(world.tx, rx, freqs, np.ones((len(rx),len(world.tx)), bool), np.zeros(len(world.tx)),
                np.zeros(len(world.tx)), rf["fc_hz"])
    cycle = len(c["probe"].get("plan", {}).get("rx_indices", [0]))
    total, count = 0., 0
    for frame in range(cycle):
        p = pilots(h, world.tx_ids, 1., 0., c["probe"]["comb_offset"], 0,
                   weights(c["array"], c["probe"], frame))
        total += float(np.sum(abs(p["noiseless_y"][p["mask"]])**2))
        count += int(np.count_nonzero(p["mask"]))
    gain = total/count
    noise = c["probe"]["noise_variance"]
    if not np.isfinite(gain) or gain <= 0 or noise <= 0:
        raise ValueError("positive reference gain and noise required")
    powers = noise * np.power(10., snrs/10.) / gain
    if not np.all(np.isfinite(powers)) or np.any(powers <= 0):
        raise ValueError("reference SNR power overflow/underflow")
    definition = {"rule": "fixed_unblocked_friis_swm_cycle_comb_mean_v1",
                  "reference_m": reference.tolist(), "body_yaw_rad": float(body_yaw_rad),
                  "rx_rotation_world": rotation.tolist(), "array": c["array"],
                  "rf": {key: rf[key] for key in ("fc_hz", "bandwidth_hz", "tones")},
                  "probe_plan": c["probe"].get("plan"), "comb_offset": c["probe"]["comb_offset"],
                  "aggregation": "arithmetic mean over all active tones and complete fixed cycle",
                  "cycle_frames": cycle, "nominal_model": "unblocked_friis_swm_no_nlos_no_hardware"}
    return {"definition": definition, "reference_id": digest(definition), "gain_ref": gain,
            "noise_variance_w_per_tone": noise, "snr_db": snrs.tolist(),
            "pilot_power_w_per_active_tone": powers.tolist(),
            "pilot_total_band_power_w": (rf["tones"]*powers).tolist(),
            "data_power_w_per_tone_unchanged": c["data"]["power_w"],
            "calibration_method": "fixed_pose_free_space_reference"}
