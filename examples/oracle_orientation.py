"""Read the archived body yaw for an offline pilot comparison. Pass it to predict_pilots with the same receiver reference position and probe frame as the causal estimate."""
import argparse
import json

from thz_embodied.episode import read_truth


def oracle_yaw(episode, frame):
    truth = read_truth(episode)
    if type(frame) is not int or not 0 <= frame < len(truth["heading_rad"]):
        raise ValueError("invalid oracle frame")
    return {"oracle": True, "frame": frame, "yaw_rad": float(truth["heading_rad"][frame]),
            "yaw_variance_rad2": 0., "source": "archived_body_heading"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode")
    parser.add_argument("--frame", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(oracle_yaw(args.episode, args.frame), allow_nan=False))
