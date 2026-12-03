"""Command-line interface for generation, replay and geometry checks."""
import argparse
import json
from pathlib import Path
from .journal import PRESETS
from .config import load_config, preset, validate_config, resource_estimate
from .episode import generate, validate, replay, read_observations, validate_observations


def pilot_options(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--pilot-power", type=float, help="radiated W per active pilot tone")
    options.add_argument("--pilot-snr-db", type=float, help="calibrate power at the fixed clear reference")


def set_pilot(config, args):
    if args.pilot_power is not None:
        config["probe"]["power_w"] = args.pilot_power
    elif args.pilot_snr_db is not None:
        from .reference import reference_snr
        config["probe"]["power_w"] = reference_snr(config, snr_db=[args.pilot_snr_db])["pilot_power_w_per_active_tone"][0]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="thz-embodied")
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("features", help="export mean noisy pilot power for one short episode")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path)
    pilot_options(p)
    from .features import LABELS
    from .observations import EVENT_FIELDS
    p.add_argument("--labels", nargs="+", choices=sorted(LABELS), default=[])
    p.add_argument("--events", nargs="+", choices=sorted(EVENT_FIELDS), default=[])
    p = sub.add_parser("generate")
    p.add_argument("--preset",default=None,choices=PRESETS)
    p.add_argument("--chunk-frames",type=int,help="store H in bounded NPY frame chunks")
    pilot_options(p)
    p.add_argument("--config",type=Path)
    p.add_argument("--twc-conf",type=Path,help="load channel parameters from a QuaDRiGa-style .conf file")
    p.add_argument("--channel-mode",choices=["los_only","los_plus_weak_nlos"],default=None,
                   help="override statistical mode after loading preset/JSON/source; otherwise preserve it")
    p.add_argument("--fc-ghz",type=float,help="explicit actual computation frequency, also sets lambda/2 spacing")
    p.add_argument("--out",type=Path,required=True)
    p = sub.add_parser("config")
    p.add_argument("name",choices=PRESETS)
    for name in ("validate","validate-observations","replay","inspect"):
        p = sub.add_parser(name)
        p.add_argument("episode",type=Path)
        if name == "replay":
            p.add_argument("--config",type=Path,help="original recipe for feature replay")
    sub.add_parser("habitat-preflight")
    p = sub.add_parser("delay-observations", help="public-only arrival shift; no H copies")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--additional-delay", type=float, required=True, help="seconds; nonnegative")
    p = sub.add_parser("paired-demo", help="generate and read the short two-payload CPU example")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tones", type=int, default=16)
    p.add_argument("--dt", type=float, default=.5)
    p = sub.add_parser("figure2", help="recompute and plot the two manuscript panels")
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true", help="draw packaged reference matrices")
    mode.add_argument("--no-plot", action="store_true", help="geometry verification without Matplotlib")
    p.add_argument("--matrix", type=Path, help="input NPZ for --plot-only")
    p.add_argument("--full-time", action="store_true", help="show the entire 34.42 s time grid")
    for name in ("resources", "reference-snr", "parent-config", "trajectory"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=PRESETS, default="twc-journal")
        p.add_argument("--config", type=Path)
        if name == "resources":
            p.add_argument("--output", choices=("features", "archive"), default=None)
        if name == "reference-snr":
            p.add_argument("--snr-db", nargs="+", type=float)
            p.add_argument("--reference", nargs=3, type=float, default=[.45, 2.68, 1.03])
            p.add_argument("--yaw", type=float, default=0.)
        if name == "trajectory":
            p.add_argument("--out", required=True, type=Path)
        if name in ("parent-config", "trajectory"):
            p.add_argument("--root-start", nargs=3, type=float)
            p.add_argument("--route", choices=("straight", "quarter-turn", "s-bend"))
            p.add_argument("--route-length", type=float)
            p.add_argument("--speed", type=float)
            p.add_argument("--lift-height", type=float)
            p.add_argument("--lift-rate", type=float)
            p.add_argument("--turn-rate", type=float)
            p.add_argument("--dt", type=float)
            p.add_argument("--group-id", help="explicit split-group label, or auto")
    args = parser.parse_args(argv)
    if args.command == "paired-demo":
        from .demo import paired_demo
        result = paired_demo(args.out, tones=args.tones, dt_s=args.dt)
    elif args.command == "figure2":
        from .figure2 import run
        if args.matrix and not args.plot_only:
            parser.error("--matrix requires --plot-only")
        result = run(args.out, plot_only=args.plot_only, matrix=args.matrix,
                     full_time=args.full_time, no_plot=args.no_plot)
    elif args.command == "features":
        from .features import export_features, short_episode
        cfg = load_config(args.config) if args.config else short_episode()
        set_pilot(cfg, args)
        result = {"features":str(export_features(cfg,args.out,labels=args.labels,event_fields=args.events))}
    elif args.command == "generate":
        cfg = (load_config(args.config, preset_name=args.preset or "twc-journal") if args.config
               else preset(args.preset or "quickstart"))
        if args.chunk_frames is not None:
            cfg["storage"] = {"channel_chunk_frames":args.chunk_frames}
        if args.twc_conf:
            from .twc_config import channel_from_conf
            cfg["channel"] = channel_from_conf(args.twc_conf)
        if args.channel_mode is not None:
            if "channel" not in cfg:
                parser.error("--channel-mode requires a statistical channel in the preset/JSON or --twc-conf")
            cfg["channel"]["mode"] = args.channel_mode
        if args.fc_ghz is not None:
            cfg["rf"]["fc_hz"] = args.fc_ghz*1e9
        set_pilot(cfg, args)
        result = {"episode":str(generate(cfg,args.out))}
    elif args.command == "config":
        result = preset(args.name)
    elif args.command == "validate":
        result = validate(args.episode)
    elif args.command == "validate-observations":
        result = validate_observations(args.episode)
    elif args.command == "replay":
        result = replay(args.episode, config=load_config(args.config) if args.config else None)
    elif args.command == "inspect":
        obs = read_observations(args.episode)
        result = {"observation_fields":{k:{"shape":list(v.shape),"dtype":str(v.dtype)} for k,v in obs.items()}}
    elif args.command == "delay-observations":
        from .variants import delay_observations
        result = delay_observations(args.source, args.out, args.additional_delay)
    elif args.command in ("resources", "reference-snr", "parent-config", "trajectory"):
        cfg = load_config(args.config, preset_name=args.preset) if args.config else preset(args.preset)
        if args.command == "resources":
            streaming = args.output == "features" or (args.output is None and "storage" not in cfg)
            result = resource_estimate(validate_config(cfg, streaming=streaming), streaming=streaming)
        elif args.command == "reference-snr":
            from .reference import reference_snr
            result = reference_snr(cfg, args.reference, args.yaw, args.snr_db)
        else:
            from .variants import physical_parent
            mapping = {"root_start": "root_start_m", "route_length": "route_length_m",
                       "route": "route", "speed": "speed_mps", "lift_height": "lift_height_m",
                       "lift_rate": "lift_rate_mps", "turn_rate": "turn_rate_radps"}
            changes = {key: getattr(args, arg) for arg, key in mapping.items() if getattr(args, arg) is not None}
            if args.dt is not None:
                cfg["sampling"]["dt_s"] = args.dt
            if args.command == "trajectory" and not changes and args.group_id is None:
                result = validate_config(cfg, streaming=True)
            else:
                result = physical_parent(cfg, group_id=args.group_id, **changes)
            if args.command == "trajectory":
                from .diagnostics import diagnose
                cfg = result
                result = diagnose(cfg)
                args.out.mkdir(parents=True, exist_ok=False)
                (args.out/"config.json").write_text(json.dumps(cfg, indent=2)+"\n")
                (args.out/"diagnostics.json").write_text(json.dumps(result, indent=2)+"\n")
    else:
        from .habitat import preflight
        result = preflight()
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__ == "__main__":
    main()
