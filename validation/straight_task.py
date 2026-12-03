"""Exercise installed APIs and commands on the straight, open-aisle reference task."""
import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import thz_embodied

from thz_embodied.config import validate_config
from thz_embodied.episode import compute, generate_observations, split_for
from thz_embodied.journal import data_budget, journal_config
from thz_embodied.observations import EVENT_FIELDS
from thz_embodied.reference import reference_snr
from thz_embodied.variants import physical_parent
from thz_embodied.world import World


def cli(*args):
    exe = Path(sys.executable).with_name("thz-embodied")
    return json.loads(subprocess.check_output([str(exe), *map(str, args)]))


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


def motion(config):
    w = World(config, streaming=True)
    return np.array([np.r_[s.rx_reference,s.rx_reference_velocity] for s in (
        w.at(q*config["sampling"]["dt_s"]) for q in range(config["sampling"]["frames"]))])


def group(c):
    cfg = validate_config(c, streaming=True)
    return cfg["parent_id"], split_for(cfg["parent_id"])


def interventions():
    # Sample the complete straight task on a coarse grid using the reference aperture, sensors and pilots.
    c = journal_config(tones=16, cargo=False, dt_s=.5)
    c.pop("storage")
    w = World(c)
    times = np.arange(c["sampling"]["frames"])*c["sampling"]["dt_s"]
    o, t, _ = compute(c)
    power = reference_snr(c, snr_db=[5., 11.])
    changed = deepcopy(c)
    changed["world"]["robot"]["cargo"] = True
    cargo, tc, _ = compute(changed)
    assert group(changed) == group(c)
    for key in ("root_m","root_velocity_mps","rx_m","tx_m","rx_reference_m",
                "rx_reference_velocity_mps","rx_rotation_world","task",
                "hardware_phi_rad","hardware_tau_s","path_gain_complex","path_toa_s"):
        np.testing.assert_array_equal(t[key],tc[key])
    load = o["event_modality"] == 4
    for key in EVENT_FIELDS:
        if key != "event_value":
            np.testing.assert_array_equal(o[key],cargo[key])
    np.testing.assert_array_equal(o["event_value"][~load],cargo["event_value"][~load])
    np.testing.assert_array_equal(o["event_value"][load,0],0)
    np.testing.assert_array_equal(cargo["event_value"][load,0],1)
    new = t["B"] & ~tc["B"]
    assert new.any() and not (tc["B"] & ~t["B"]).any()
    np.testing.assert_array_equal(tc["hit"][new],6)
    for key in ("pilot_indices","pilot_mask","frequencies_hz","pilot_power_w","pilot_noise_variance"):
        np.testing.assert_array_equal(o[key],cargo[key])
    np.testing.assert_allclose(cargo["pilot_raw_y"]-tc["pilot_noiseless_y"],
                               o["pilot_raw_y"]-t["pilot_noiseless_y"], rtol=1e-12, atol=1e-18)
    clear = ~np.any(new, axis=(1,2,3))
    np.testing.assert_array_equal(t["H"][clear],tc["H"][clear])
    assert np.any(o["pilot_raw_y"][~clear] != cargo["pilot_raw_y"][~clear])
    changed = deepcopy(c)
    changed["probe"]["power_w"] = power["pilot_power_w_per_active_tone"][1]
    raised, ts, _ = compute(changed)
    assert group(changed) == group(c)
    for key in t.keys()-{"pilot_noiseless_y"}:
        np.testing.assert_array_equal(ts[key],t[key])
    for key in o.keys()-{"pilot_raw_y","pilot_power_w"}:
        np.testing.assert_array_equal(raised[key],o[key])
    ratio = np.sqrt(changed["probe"]["power_w"]/c["probe"]["power_w"])
    np.testing.assert_allclose(ts["pilot_noiseless_y"],ratio*t["pilot_noiseless_y"],rtol=1e-13,atol=1e-20)
    np.testing.assert_allclose(raised["pilot_raw_y"]-ts["pilot_noiseless_y"],
                               o["pilot_raw_y"]-t["pilot_noiseless_y"],rtol=1e-12,atol=1e-18)
    actual_w = t["data_tx_power"].sum(axis=1)
    np.testing.assert_allclose(actual_w,.1,atol=1e-14,rtol=0)
    changed = deepcopy(c)
    seconds = .54
    changed["events"]["delay_s"] = [d+seconds for d in c["events"]["delay_s"]]
    delayed, td, _ = compute(changed)
    assert group(changed) == group(c)
    for key in t.keys()-{"source_event_arrival_s"}:
        np.testing.assert_array_equal(td[key],t[key])
    for key in o.keys()-set(EVENT_FIELDS):
        np.testing.assert_array_equal(delayed[key],o[key])
    ids = {v:i for i,v in enumerate(o["event_sample_id"])}
    keep = [ids[v] for v in delayed["event_sample_id"]]
    expected_arrival = o["event_arrival_s"] + seconds
    retained = expected_arrival <= times[-1]
    assert set(o["event_sample_id"][retained]) == set(delayed["event_sample_id"])
    for key in ("event_source_s","event_value","event_value_mask","event_valid"):
        np.testing.assert_array_equal(delayed[key],o[key][keep])
    np.testing.assert_allclose(delayed["event_arrival_s"],expected_arrival[keep],atol=1e-14,rtol=0)
    due = np.searchsorted(times,delayed["event_arrival_s"])
    np.testing.assert_array_equal(delayed["event_frame"],due)
    np.testing.assert_array_equal(delayed["event_age_s"],times[due]-delayed["event_source_s"])
    assert (due > o["event_frame"][keep]).all()
    return dict(parent_and_split=group(c),frames=len(times),cargo_reports=int(load.sum()),
                cargo_added_links=int(new.sum()),cargo_changed_pilot_frames=int((~clear).sum()),
                distinct_snr_db=power["snr_db"],pilot_amplitude_ratio=ratio,
                measured_band_w=[actual_w.min(),actual_w.max()],added_delay_s=seconds,
                delayed_events=len(keep),events_past_end=len(ids)-len(keep))


def check_configuration(root):
    cfg = journal_config()
    speed = physical_parent(cfg,speed_mps=.50)
    fast = cli("parent-config","--speed",".50")
    assert fast == speed and cli("parent-config") == cfg
    named = deepcopy(cfg)
    named["name"] = "my display name"
    write(root/"display.json",named)
    assert cli("reference-snr","--config",root/"display.json") == reference_snr(cfg)
    named["probe"]["snr_db_levels"] = [-2.,3.]
    write(root/"levels.json",named)
    assert cli("reference-snr","--config",root/"levels.json")["snr_db"] == [-2.,3.]
    assert cli("reference-snr","--config",root/"levels.json","--snr-db","9")["snr_db"] == [9.]
    same = deepcopy(cfg)
    mount = same["world"]["rx_mount"]
    mount["translation_m"] = [float(x) if x else -0.0 for x in mount["translation_m"]]
    mount["rotation_matrix"] = [[float(x) if x else -0.0 for x in row] for row in mount["rotation_matrix"]]
    same["world"]["root_start_m"][0] = -0.
    write(root/"numeric.json",same)
    reread = cli("parent-config","--config",root/"numeric.json")
    assert group(reread) == group(same) == group(cfg)
    np.testing.assert_array_equal(motion(cfg),motion(reread))
    stale = deepcopy(cfg)
    stale["world"]["speed_mps"] = .5
    write(root/"edited.json",stale)
    assert cli("parent-config","--config",root/"edited.json") == fast
    assert validate_config(stale,streaming=True) == speed
    stale["world"]["root_start_m"][0] += .1
    moved = validate_config(stale,streaming=True)
    assert moved["parent_id"] != fast["parent_id"] and moved["sampling"] == fast["sampling"]
    named_parent = physical_parent(stale,group_id="warehouse-west")
    assert physical_parent(named_parent,speed_mps=.42)["parent_id"] == "warehouse-west"
    slow_clock = deepcopy(cfg)
    slow_clock["sampling"]["dt_s"] = .04
    write(root/"user40.json",slow_clock)
    forty = cli("parent-config","--config",root/"user40.json","--speed","0.5")
    assert forty == journal_config(slow_clock,speed_mps=.5)
    return [cfg,speed,forty]


def run(root, interface):
    if "site-packages" not in Path(thz_embodied.__file__).resolve().parts:
        raise RuntimeError("install the artifact in a fresh environment first")
    root.mkdir(parents=True,exist_ok=False)
    configs = check_configuration(root)
    results = []
    for name,c,expected in zip(("straight","fast","forty"),configs,(1223,1181,591)):
        assert c["world"]["route"] == "straight" and c["world"]["layout"] == "open-aisle"
        assert c["sampling"]["frames"] == expected and c["rf"]["tones"] == 512
        dt = c["sampling"]["dt_s"]
        expected_motion = motion(c)
        path = root/(name+".json")
        write(path,c)
        tags = []
        events = []
        if interface == "python":
            def observe(f):
                assert f["frame"] == len(events) and f["time_s"] == len(events)*dt
                events.append((f["event_source_s"][f["event_modality"]==1],int(f["pilot_mask"].sum())))
            def supervise(key,q,row):
                assert q == len(tags)
                tags.append(np.r_[row["rx_reference_m"],row["rx_reference_velocity_mps"]])
            generate_observations(c,observe,labels=("rx_reference_m","rx_reference_velocity_mps"),
                                  label_consumer=supervise)
        else:
            # Submit direct edits with their saved, stale derived fields through the feature CLI.
            if name == "fast":
                path = root/"edited.json"
            target = root/(name+"-features")
            cli("features","--config",path,"--out",target,"--labels","rx_reference_m","rx_reference_velocity_mps",
                "--events","event_modality","event_source_s")
            manifest = json.loads((target/"features.json").read_text())
            assert manifest["frames"] == expected and (manifest["parent_id"],manifest["split"]) == group(c)
            assert manifest["data_budget"] == data_budget(c)
            for q in range(expected):
                # Read the manifest once for this sequential scan of published rows.
                with np.load(target/"features"/f"{q:06d}.npz") as f, np.load(target/"labels"/f"{q:06d}.npz") as y:
                    for row in (f,y):
                        assert row["time_s"] == q*dt and row["frame"] == q and row["episode_id"] == manifest["episode_id"]
                    assert f["valid"].all() and np.isfinite(f["power_w"]).all()
                    events.append((f["event_source_s"][f["event_modality"]==1], c["rf"]["tones"]))
                    tags.append(np.r_[y["rx_reference_m"],y["rx_reference_velocity_mps"]])
        np.testing.assert_array_equal(tags,expected_motion)
        assert len(events) == expected and all(count==512 for _,count in events)
        heading = np.concatenate([times for times,_ in events])
        np.testing.assert_allclose(heading/.05,np.rint(heading/.05),atol=1e-12,rtol=0)
        w = World(c,streaming=True)
        assert w.at((expected-1)*dt).task == 4
        assert c["events"]["period_s"][1] == .05 and data_budget(c)["total_w"] == .1
        results.append(dict(frames=expected,dt_s=dt,speed_mps=c["world"]["speed_mps"],
                            last_frame_s=(expected-1)*dt,heading_hz=20,received_yaw=len(heading),
                            data_w=data_budget(c)["total_w"],tones=c["rf"]["tones"],parent_and_split=group(c)))
        print(name,results[-1],flush=True)
    return dict(version=version("thz-embodied-dataset"), package=thz_embodied.__name__, interface=interface,
                runs=results,integer_float_signed_zero_g6_max_error=0.,interventions=interventions())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interface",choices=("python","cli"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    write(args.out/"results.json",run(args.out,args.interface))

