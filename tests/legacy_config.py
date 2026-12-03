"""Configuration fixture for tests of earlier archive schemas."""
from thz_embodied.config import preset as current_preset


def legacy_preset(name="quickstart"):
    c = current_preset(name)
    c["schema"] = "thz-embodied-config-v1"
    for field in ("layout","route"):
        c["world"].pop(field, None)
    c["world"].pop("rx_mount")
    c["world"].pop("robot")
    c["world"].update(mount_m=[0., 0., 1.1], load=True)
    c.pop("phase")
    c["rf"].update(phase_rate_radps=.02, delay_skew_s=1e-12)
    return c
