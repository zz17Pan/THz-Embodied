"""Exercise the distributed editable example in a clean outside-source directory."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import thz_embodied
from thz_embodied.episode import code_id, file_hash, validate
from thz_embodied.features import read_feature_frame, short_episode, replay_features


def run(script, output):
    package = Path(thz_embodied.__file__).resolve()
    assert "site-packages" in package.parts
    output.mkdir(parents=True,exist_ok=False)
    commands = []
    for name, extra in (("default",[]),("yaw-5hz",["--yaw-period","0.2"])):
        args = [sys.executable,"-I",str(script),name,*extra]
        subprocess.run(args,cwd=output,check=True)
        commands.append(["python", "-I", script.name, name, *extra])
    spec = importlib.util.spec_from_file_location("customer_example",script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    counts = []
    totals = []
    max_power_error_w = 0.0
    for name in ("default","yaw-5hz"):
        path = output/name
        c = short_episode()
        if name == "yaw-5hz":
            c["events"]["period_s"][1] = .2
        validate(path)
        replay_features(path,c,module.feature,feature_id="example-power-v1")
        rows = [read_feature_frame(path,q) for q in range(12)]
        assert all(set(row)=={"episode_id","frame","time_s","valid","power_w",
                         "event_source_s","event_arrival_s","event_modality"} for row in rows)
        event = np.concatenate([row["event_modality"] for row in rows])
        counts.append(int(np.count_nonzero(event==1)))
        totals.append(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()))
        if name == "default":
            base = rows
        else:
            for before,after in zip(base,rows):
                for key in ("frame", "time_s", "valid"):
                    np.testing.assert_array_equal(before[key], after[key])
                # Complex magnitude and averaging can round differently in separate processes.
                watts = before["power_w"]
                changed_clock_watts = after["power_w"]
                np.testing.assert_allclose(watts, changed_clock_watts,
                                           rtol=8 * np.finfo(watts.dtype).eps, atol=0)
                max_power_error_w = max(max_power_error_w, float(np.max(abs(watts - changed_clock_watts))))
    assert counts[0]>counts[1]
    # The CLI quickstart writes only the two example fields plus three keys.
    cli = [sys.executable,"-I","-m","thz_embodied.cli","features","--out","cli"]
    commands.append(["python", *cli[1:]])
    subprocess.run(cli,cwd=output,check=True)
    quick = output/"cli"
    files = sorted(p.relative_to(quick).as_posix() for p in quick.rglob("*") if p.is_file())
    assert len(files)==13
    for q in range(12):
        assert set(read_feature_frame(quick,q)) == {"episode_id","frame","time_s","valid","power_w"}
    return {"ok":True,"package":thz_embodied.__name__,"version":thz_embodied.__version__,
            "code_id":code_id(),"example_sha256":file_hash(script),"commands":commands,
            "python":platform.python_version(),"numpy":np.__version__,
            "yaw_reports_20hz_and_5hz":counts,"max_power_error_w":max_power_error_w,"example_logical_bytes":totals,
            "default_files":files,"default_logical_bytes":sum((quick/p).stat().st_size for p in files),
            "cli_replay":replay_features(quick),"custom_example_replay":True}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--example",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    args = p.parse_args()
    args.report.write_text(json.dumps(run(args.example.resolve(),args.root.resolve()),indent=2)+"\n")
