"""Check three 32-frame statistical channel episodes from the installed package.

The default recipe uses the bundled channel parameters. Use --twc-conf to supply a parameter file and --backend habitat to select Bullet intersections."""
import argparse
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import thz_embodied
from thz_embodied.config import preset
from thz_embodied.episode import code_id, read_truth, read_observations
from thz_embodied.observations import ObservationReader
from thz_embodied.twc_config import channel_from_conf
from thz_embodied.world import World, visibility

# Load the adjacent geometry checks when running Python in isolated mode.
_spec = importlib.util.spec_from_file_location("geometry_acceptance", Path(__file__).with_name("geometry_acceptance.py"))
_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_geometry)
controlled_cargo_check = _geometry.controlled_cargo_check


def save(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True)+"\n").encode("utf-8"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--twc-conf",type=Path)
    parser.add_argument("--fc-ghz",type=float,default=300.)
    parser.add_argument("--backend",choices=("analytic","habitat"),default="analytic")
    parser.add_argument("--phase-policy", choices=("legacy", "ideal-relative", "residual"), default="ideal-relative")
    args=parser.parse_args()
    assert "site-packages" in thz_embodied.__file__, "install the wheel first"
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    config=preset("weak-nlos-demo")
    config["sampling"].update(frames=32,dt_s=1.)
    config["rf"]["fc_hz"]=args.fc_ghz*1e9
    config["backend"]=args.backend
    if args.twc_conf:
        config["channel"]=channel_from_conf(args.twc_conf)
    if args.phase_policy == "ideal-relative":
        config["phase"] = {"schema": "thz-phase-policy-v1", "los_initial": "common",
                           "common_phase_rad": 0., "hardware_phase_std_rad": 0.}
        config["rf"].update(phase_rate_radps=0., delay_skew_s=0.)
    else:
        config["phase"] = {"schema": "thz-phase-policy-v1",
                           "los_initial": "independent_legacy" if args.phase_policy == "legacy" else "common",
                           "common_phase_rad": 0., "hardware_phase_std_rad": .02}
        config["rf"].update(phase_rate_radps=.02, delay_skew_s=1e-12)
    records=[]
    report={"status":"IN_PROGRESS","version":thz_embodied.__version__,"python":platform.python_version(),
            "numpy":np.__version__,"package_code_id":code_id(),
            "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "phase_policy":args.phase_policy,
            "source_name":config["channel"]["source"]["name"],
            "source_sha256":config["channel"]["source"]["sha256"],"records":records}
    save(out/"report.json",report)

    def cli(name,*arguments):
        cmd=[sys.executable,"-I","-B","-m","thz_embodied.cli",*map(str,arguments)]
        start=time.monotonic()
        result=subprocess.run(cmd,cwd=out,capture_output=True,timeout=120)
        records.append({"name":name,"action":arguments[0],"exit":result.returncode,"seconds":time.monotonic()-start})
        save(out/"report.json",report)
        if result.returncode:
            raise RuntimeError(name+": "+result.stderr.decode(errors="replace")[-3000:])
        return json.loads(result.stdout)

    truths=[]
    episodes=[]
    try:
        report["controlled_cargo"] = controlled_cargo_check(args.backend)
        for name,ns,loaded in (("single",1,True),("dual",2,True),("absent",1,False)):
            config["data"]["streams"]=ns
            config["world"]["robot"]["cargo"]=loaded
            save(out/(name+".json"),config)
            result=cli(name+"-generate","generate","--config",out/(name+".json"),"--out",out/name)
            episode=Path(result["episode"])
            check=cli(name+"-validate","validate",episode)
            replay=cli(name+"-replay","replay",episode)
            cli(name+"-inspect","inspect",episode)
            public_dir=out/(name+"-observations-only")
            public_dir.mkdir()
            for filename in ("observations.json", "observations.npz"):
                shutil.copyfile(episode/filename, public_dir/filename)
            public_check=cli(name+"-validate-observations","validate-observations",public_dir)
            cli(name+"-inspect-observations","inspect",public_dir)
            reader=ObservationReader(public_dir)
            assert len(reader)==32 and set(p.name for p in public_dir.iterdir())=={"observations.json","observations.npz"}
            for frame in range(len(reader)):
                assert np.all(reader.read(frame)["event_frame"]==frame)
            truth=read_truth(episode); obs=read_observations(episode)
            meta=json.loads((episode/"manifest.json").read_text(encoding="utf-8"))
            assert meta["phase_model"]["hardware_state_access"] == "privileged_truth_only"
            if args.phase_policy == "ideal-relative":
                assert meta["phase_model"]["nominal_direct_phase_compatible"]
                for key in ("los_initial_phase_rad", "hardware_phi_rad", "hardware_tau_s"):
                    np.testing.assert_array_equal(truth[key], np.zeros_like(truth[key]))
            gain=truth["path_gain_complex"]
            ratio=np.sum(abs(gain[:,:,1:])**2,axis=-1)/abs(gain[:,:,0])**2
            assert np.all(ratio>0) and np.all(ratio<=config["channel"]["power_cap"]*(1+1e-12))
            assert truth["data_y"].shape==(32,config["rf"]["tones"],ns)
            np.testing.assert_allclose(truth["data_tx_power"],config["data"]["power_w"],rtol=1e-12)
            w=truth["data_W"]
            covariance=config["probe"]["noise_variance"]*np.einsum("qri,qrj->qij",w.conj(),w)
            np.testing.assert_allclose(truth["data_noise_covariance"],covariance,rtol=1e-12,atol=1e-25)
            assert not any(k.startswith(("path_","lsf_")) or k in ("H","eta","rx_m") for k in obs)
            world=World(config)
            expected=np.stack([visibility(world,world.at(float(t)))["hit"] for t in obs["time_s"]])
            np.testing.assert_array_equal(truth["hit"],expected)
            evidence=meta["backend_evidence"]
            if args.backend=="habitat":
                assert evidence["real_habitat_executed"] and not evidence["renderer_enabled"]
                assert evidence["cast_ray_count"]==expected.size
            else:
                assert not evidence["real_habitat_executed"]
            assert np.all((truth["eta"] >= 0) & (truth["eta"] <= 1))
            if not loaded:
                assert not np.any(truth["hit"] == 6)
            assert check["ok"] and replay["ok"]
            size=sum(p.stat().st_size for p in episode.iterdir())
            assert size<500_000_000
            episodes.append({"name":name,"episode_id":episode.name,"bytes":size,"files":meta["files"],
                             "config_id":meta["config_id"],"validate":check,"replay":replay,
                             "public_observation_validation":public_check,
                             "phase_model":meta["phase_model"],
                             "channel_model":meta["channel_model"],"backend":evidence,
                             "path_power_ratio_min":float(ratio.min()),"path_power_ratio_max":float(ratio.max())})
            truths.append(truth)
            print(name,"PASS",flush=True)
        a,b,c=truths
        for key in ("H","eta","rx_m","path_gain_complex","path_toa_s"):
            np.testing.assert_array_equal(a[key],b[key])
        for key in a:
            if key.startswith(("path_","lsf_")) or key in ("root_m","rx_m","rx_reference_velocity_mps","rx_rotation_world","hardware_phi_rad","hardware_tau_s"):
                np.testing.assert_array_equal(a[key],c[key])
        report["reference_cargo_effect"] = {key: bool(np.any(a[key] != c[key])) for key in ("eta", "H", "pilot_noiseless_y")}
        assert sum(e["bytes"] for e in episodes)<500_000_000
        report.update(status="PASS",backend=args.backend,episodes=episodes,
                      nonzero_nlos=True,ns_channel_independence=True,load_intervention=True,
                      measurement_calibrated=False,nlos_time_coherent=False)
    except BaseException as error:
        report.update(status="FAIL",error=type(error).__name__)
        raise
    finally:
        save(out/"report.json",report)


if __name__=="__main__":
    main()
