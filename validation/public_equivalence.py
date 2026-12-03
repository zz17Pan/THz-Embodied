"""Replay the same short realized episode through installed public and trusted APIs."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from thz_embodied import episode
from thz_embodied.config import canonical, preset
from thz_embodied.events import generate_events
from thz_embodied.features import (KEYS, LABELS, export_features, mean_pilot_power,
                                   read_feature_frame, replay_features, short_episode)
from thz_embodied.observations import FIELDS, EVENT_FIELDS, ObservationReader
from thz_embodied.probing import RULE, weights


def check(root):
    root.mkdir(parents=True,exist_ok=False)
    c = short_episode()
    c["rf"]["tones"] = 19  # ragged comb, a changing DFT plan and synthetic NLoS
    c["channel"] = preset("weak-nlos-demo")["channel"]
    c["probe"]["plan"] = {"rule":RULE,"tx_indices":[[[0,a%2] for a in range(8)],
                            [[1,(a+1)%2] for a in range(8)]],"rx_indices":[[0,0],[0,1]]}
    c["storage"] = {"channel_chunk_frames":2}
    full = episode.generate(c,root/"full")
    reader = ObservationReader(full)
    truth = episode.read_truth(full)
    selected = ("event_sample_id","event_value","event_source_s","event_arrival_s")
    exported = root/"selected"
    export_features(c,exported,labels=sorted(LABELS),event_fields=selected)
    exported_plain = export_features(c,root/"default")
    max_error = {"complex_pilots":0.,"received_event_values":0.,"exported_power_w":0.}
    frames = []
    labels = []
    def receive(frame):
        q = frame["frame"]
        assert set(frame) == FIELDS | {"episode_id","frame","tx_weights","rx_weights"}
        public = reader.read(q)
        for key,value in public.items():
            np.testing.assert_array_equal(frame[key],value)
        for actual,expected in zip((frame["tx_weights"],frame["rx_weights"]),
                                   weights(reader.metadata["array"],reader.metadata["probe"],q)):
            np.testing.assert_array_equal(actual,expected)
        max_error["complex_pilots"] = max(max_error["complex_pilots"],float(np.max(abs(frame["pilot_raw_y"]-public["pilot_raw_y"]))))
        max_error["received_event_values"] = max(max_error["received_event_values"],float(np.max(abs(frame["event_value"]-public["event_value"]),initial=0)))
        keep = public["pilot_mask"]
        ref = np.array([np.mean(abs(y[m])**2) if m.any() else 0.
                        for y,m in zip(public["pilot_raw_y"],keep)])
        row = read_feature_frame(exported,q)
        assert set(row) == KEYS | {"power_w","valid"} | set(selected)
        np.testing.assert_array_equal(row["valid"],keep.any(axis=1))
        np.testing.assert_allclose(row["power_w"],ref,rtol=1e-14,atol=0)
        max_error["exported_power_w"] = max(max_error["exported_power_w"],float(abs(row["power_w"]-ref).max()))
        for key in selected:
            np.testing.assert_array_equal(row[key],public[key])
        assert set(read_feature_frame(exported_plain,q)) == KEYS | {"power_w","valid"}
        frames.append(frame)
    def supervise(key,q,values):
        assert key == frames[-1]["episode_id"] and q == frames[-1]["frame"]
        row = read_feature_frame(exported,q,labels=True)
        assert set(row) == KEYS | LABELS
        for name in LABELS:
            np.testing.assert_array_equal(values[name],truth[name][q])
            np.testing.assert_array_equal(values[name],row[name])
        labels.append(q)
    lighter = copy.deepcopy(c)
    lighter.pop("storage")
    episode.generate_observations(lighter,receive,labels=sorted(LABELS),label_consumer=supervise)
    assert labels == list(range(len(reader)))
    # No change to values, identities or the public schedule up to the cutoff.
    cutoff = frames[len(frames)//2]["time_s"]
    modified = []
    def future_only(world,times):
        events = generate_events(world,times)
        late = (events["arrival_s"] > cutoff) & events["valid"]
        assert late.any()
        events["value"][late,0] += .0123
        events["arrival_s"][late] += .007
        return events
    with patch.object(episode,"generate_events",side_effect=future_only):
        episode.generate_observations(c,modified.append)
    for old,new in zip(frames,modified):
        if old["time_s"] <= cutoff:
            for key in old:
                np.testing.assert_array_equal(old[key],new[key])
    assert any(not np.array_equal(a["event_value"],b["event_value"]) for a,b in zip(frames,modified))

    # Changing only transmit power preserves H, noise, event realization and beams.
    stronger = copy.deepcopy(c)
    stronger["probe"]["power_w"] *= 4
    def channel_compare(q,h):
        np.testing.assert_array_equal(truth["H"][q],h)
    public2, truth2, _ = episode.compute(stronger,channel_consumer=channel_compare)
    for key in EVENT_FIELDS:
        np.testing.assert_array_equal(reader.read()[key],public2[key])
    clean = truth["pilot_noiseless_y"]
    base_noise = reader.read()["pilot_raw_y"]-clean
    np.testing.assert_allclose(truth2["pilot_noiseless_y"],2*clean,rtol=1e-14,atol=0)
    np.testing.assert_allclose(public2["pilot_raw_y"]-truth2["pilot_noiseless_y"],base_noise,
                               rtol=1e-12,atol=2e-20)
    paired = []
    episode.generate_observations(stronger,paired.append)
    for a,b in zip(frames,paired):
        for key in ("pilot_indices","pilot_mask","tx_weights","rx_weights"):
            np.testing.assert_array_equal(a[key],b[key])

    # The transport change preserves the source schedule, including dropped reports.
    later = copy.deepcopy(c)
    later["events"]["delay_s"] = [x+.19 for x in c["events"]["delay_s"]]
    shifted, shifted_truth, _ = episode.compute(later,channel_consumer=channel_compare)
    np.testing.assert_array_equal(shifted["pilot_raw_y"],reader.read()["pilot_raw_y"])
    for name in ("sample_id","source_s","value","value_mask","valid"):
        np.testing.assert_array_equal(truth["source_event_"+name],shifted_truth["source_event_"+name])
    source = reader.read()
    arrivals = source["event_arrival_s"]+.19
    kept = arrivals <= source["time_s"][-1]
    np.testing.assert_array_equal(shifted["event_sample_id"],source["event_sample_id"][kept])
    np.testing.assert_array_equal(shifted["event_frame"],np.searchsorted(source["time_s"],arrivals[kept]))
    assert not kept.all()
    # Compare channel outputs across storage choices and callback mutations.
    def mutate(frame):
        q = frame["frame"]
        for key in frames[q]:
            np.testing.assert_array_equal(frame[key],frames[q][key])
        for key in ("frequencies_hz","pilot_raw_y","event_value","tx_weights","rx_weights"):
            frame[key][...] = 0
    episode.generate_observations(c,mutate)

    partial = short_episode()
    partial["rf"]["tones"] = 3
    empty = []
    episode.generate_observations(partial,lambda frame:empty.append(mean_pilot_power(frame)))
    assert all(row["valid"].sum()==3 and np.all(row["power_w"][~row["valid"]]==0) for row in empty)
    replay = replay_features(exported,c)
    files = sorted(p.relative_to(exported_plain).as_posix() for p in exported_plain.rglob("*") if p.is_file())
    (root/"recipe.json").write_bytes(canonical(c)+b"\n")
    return {"ok":True,"code_id":episode.code_id(),"config":c,"frames":len(frames),
            "full_replay":episode.replay(full),"selected_replay":replay,"max_absolute_errors":max_error,
            "cutoff_s":cutoff,"frames_checked_before_or_at_cutoff":sum(f["time_s"]<=cutoff for f in frames),
            "events_before_delay":len(kept),"events_after_delay":int(kept.sum()),
            "pilot_power_ratio":4,"labels":sorted(LABELS),"feature_id":"mean-valid-pilot-power-w-v1",
            "parameters":{},"default_files":files,
            "feature_export_file_bytes":sum((exported_plain/p).stat().st_size for p in files),
            "full_archive_bytes":sum(p.stat().st_size for p in full.rglob("*") if p.is_file())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    args.report.write_text(json.dumps(check(args.root),indent=2)+"\n")
