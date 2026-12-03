"""Run from any directory. Edit feature() to retain other causal pilot statistics."""
import argparse
from pathlib import Path

import numpy as np

from thz_embodied.features import export_features, short_episode


def feature(frame):
    indices = frame["pilot_indices"]
    keep = frame["pilot_mask"] & (indices >= 0)
    counts = keep.sum(axis=1)
    watts = np.where(keep, abs(frame["pilot_raw_y"])**2, 0).sum(axis=1)
    return {"power_w":np.divide(watts, counts, out=np.zeros_like(watts), where=counts > 0),
            "valid":counts > 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    parser.add_argument("--yaw-period",type=float,help="yaw measurement period in seconds")
    args = parser.parse_args()
    config = short_episode()
    if args.yaw_period is not None:
        config["events"]["period_s"][1] = args.yaw_period
    print(export_features(config, args.destination, feature, feature_id="example-power-v1",
                          event_fields=("event_modality","event_source_s","event_arrival_s")))
