"""Generate selected public features for one complete journal task."""
import argparse

from thz_embodied.features import export_features, read_feature_frame
from thz_embodied.journal import journal_config, data_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--route", choices=("straight", "quarter-turn", "s-bend"), default="straight")
    parser.add_argument("--layout", choices=("open-aisle", "rack-end", "pallet-stack"), default="open-aisle")
    parser.add_argument("--pallet-only", action="store_true")
    parser.add_argument("--tones", type=int, default=16, help="16-tone CPU example; use 512 for the full band grid")
    parser.add_argument("--pilot-snr-db", type=float, default=5.)
    args = parser.parse_args()
    config = journal_config(route=args.route, layout=args.layout, cargo=not args.pallet_only,
                            tones=args.tones, pilot_snr_db=args.pilot_snr_db)
    path = export_features(config, args.output, event_fields=("event_modality", "event_source_s",
                           "event_arrival_s"), labels=("eta",))
    last = config["sampling"]["frames"]-1
    print(data_budget(config), read_feature_frame(path, last))


if __name__ == "__main__":
    main()
