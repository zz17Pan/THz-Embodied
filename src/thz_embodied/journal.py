"""TWC full-task recipes and compact, explicitly scoped examples."""
import json
import math
from importlib.resources import files

from .config import C0, load_config, validate_config
from .reference import REFERENCE_SNR_DB, reference_snr
from .variants import physical_parent

JOURNAL_SNR_DB = REFERENCE_SNR_DB
PRESETS = ("twc-journal", "quickstart", "calibrated-los-demo", "weak-nlos-demo",
           "hardware-residual-demo", "two-stream", "habitat-reference")


def base_recipe():
    """Fresh copy of the journal's complete straight/open-aisle configuration."""
    return json.loads(files("thz_embodied").joinpath("presets/twc-base.json").read_text("utf-8"))


def journal_config(config=None, *, tones=None, total_data_power_w=None, pilot_snr_db=None,
                   route=None, layout=None, cargo=None, dt_s=None, **motion):
    """Build a complete task. Explicit overrides take precedence over the input recipe."""
    c = base_recipe() if config is None else load_config(config)
    if tones is not None:
        if type(tones) is not int or tones <= 0:
            raise ValueError("tones must be a positive integer")
        if total_data_power_w is None:
            total_data_power_w = data_budget(c)["total_w"]
        c["rf"]["tones"] = tones
    if total_data_power_w is not None:
        if (type(total_data_power_w) not in (int, float) or
                not math.isfinite(total_data_power_w) or total_data_power_w <= 0):
            raise ValueError("total_data_power_w must be finite and positive")
        c["data"]["power_w"] = total_data_power_w/c["rf"]["tones"]
    if cargo is not None:
        c["world"]["robot"]["cargo"] = cargo
    if layout is not None:
        c["world"]["layout"] = layout
    if route is not None:
        motion["route"] = route
    if dt_s is not None:
        c["sampling"]["dt_s"] = dt_s
    c = physical_parent(c, **motion)
    if pilot_snr_db is not None or (tones is not None and config is None):
        level = 5. if pilot_snr_db is None else pilot_snr_db
        c["probe"]["power_w"] = reference_snr(c, snr_db=[level])["pilot_power_w_per_active_tone"][0]
    return c


def compact_recipe(name):
    """32 tones, 2×2 elements per subarray and at Rx, fixed broadside probes."""
    if name not in PRESETS or name == "twc-journal":
        raise ValueError(f"unknown compact preset: {name}")
    c = base_recipe()
    c["name"] = name
    c.pop("storage")
    c["sampling"] = {"dt_s": c["sampling"]["dt_s"], "frames": 48}
    total_w = data_budget(c)["total_w"]
    c["rf"]["tones"] = 32
    c["array"] = {"bs_shape": c["array"]["bs_shape"], "bs_center_m": c["array"]["bs_center_m"],
                  "bs_spacing_m": [n*C0/c["rf"]["fc_hz"] for n in c["array"]["bs_spacing_lambda"]],
                  "tx_shape": [2, 2], "rx_shape": [2, 2]}
    c["probe"].pop("plan")
    c["data"]["power_w"] = total_w/c["rf"]["tones"]
    if name not in ("weak-nlos-demo", "hardware-residual-demo"):
        c.pop("channel")
    if name == "hardware-residual-demo":
        c["rf"].update(phase_rate_radps=.02, delay_skew_s=1e-12)
        c["phase"]["hardware_phase_std_rad"] = .02
    if name == "two-stream":
        c["data"]["streams"] = 2
    if name == "habitat-reference":
        c["backend"] = "habitat"
    c["probe"]["power_w"] = reference_snr(c, snr_db=[5.])["pilot_power_w_per_active_tone"][0]
    return validate_config(c)


def data_budget(config):
    """Actual data allocation in watts from the resolved per-tone recipe."""
    tones = config["rf"]["tones"]
    power = config["data"]["power_w"]
    return {"active_data_tones": tones, "per_tone_w": power, "total_w": tones*power}

