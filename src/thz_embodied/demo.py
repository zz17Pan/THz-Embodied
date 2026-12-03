"""Small paired CPU experiment with distinct causal and supervision files."""
import json
from pathlib import Path
import tempfile

import numpy as np

from .diagnostics import report_coverage
from .episode import split_for
from .events import MODALITIES
from .features import export_features, read_feature_frame
from .figure2 import configurations
from .motion import complete_task_frames
from .observations import EVENT_FIELDS

LABELS = ("rx_reference_m", "rx_reference_velocity_mps", "eta")


def raw_pilots(frame):
    keys = ("pilot_raw_y", "pilot_indices", "pilot_mask", "frequencies_hz", "pilot_power_w",
            "pilot_noise_variance", "tx_weights", "rx_weights")
    return dict({k:frame[k] for k in keys}, pilot_symbol=np.array(1+0j))


def paired_demo(destination, *, tones=16, dt_s=.5):
    dest = Path(destination).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a fresh demo directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    configs = configurations(tones=tones)
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".paired-") as tmp:
        stage = Path(tmp)/"pair"
        stage.mkdir()
        for label,c in zip(("pallet","loaded"),configs):
            c["sampling"] = {"dt_s":dt_s, "frames":complete_task_frames(c["world"], dt_s)}
            export_features(c, stage/label, raw_pilots, feature_id="complex-comb-v1",
                            event_fields=EVENT_FIELDS, labels=LABELS)
            (stage/(label+"-config.json")).write_text(json.dumps(c,indent=2)+"\n")
        summary = inspect_pair(stage,configs)
        (stage/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        stage.rename(dest)
    return summary


def inspect_pair(path,configs):
    sample = None
    modalities, ages = [], []
    previous_time = None
    delivered = set()
    for q in range(configs[0]["sampling"]["frames"]):
        obs, truth = [], []
        for name in ("pallet","loaded"):
            f = read_feature_frame(path/name,q)
            y = read_feature_frame(path/name,q,labels=True)
            for key in ("episode_id","frame","time_s"):
                np.testing.assert_array_equal(f[key],y[key])
            obs.append(f)
            truth.append(y)
        a,b = obs
        for key in ("rx_reference_m","rx_reference_velocity_mps"):
            np.testing.assert_array_equal(truth[0][key],truth[1][key])
        for key in ("pilot_mask","pilot_indices","frequencies_hz","tx_weights","rx_weights",
                    "pilot_symbol","pilot_power_w","pilot_noise_variance",*EVENT_FIELDS):
            if key != "event_value":
                np.testing.assert_array_equal(a[key],b[key])
        cargo = a["event_modality"] == MODALITIES.index("load")
        np.testing.assert_array_equal(a["event_value"][~cargo],b["event_value"][~cargo])
        ids = set(a["event_sample_id"])
        if ids & delivered or len(ids) != len(a["event_sample_id"]):
            raise ValueError("duplicate delivery")
        t = float(a["time_s"])
        if (np.any(a["event_arrival_s"] > t) or
                (previous_time is not None and np.any(a["event_arrival_s"] <= previous_time))):
            raise ValueError("report delivered outside its first available frame")
        difference = truth[0]["eta"]-truth[1]["eta"]
        changed = a["pilot_mask"] & (a["pilot_raw_y"] != b["pilot_raw_y"]) & (difference[:,None] >= .1)
        if sample is None and changed.any() and cargo.any():
            k,j = np.argwhere(changed)[0]
            m = int(a["pilot_indices"][k,j])
            i = int(np.flatnonzero(cargo)[0])
            sample = dict(frame=q,time_s=t,previous_frame_s=previous_time,subarray_one_based=int(k)+1,
                          tone_index_zero_based=m,frequency_hz=float(a["frequencies_hz"][m]),
                          eta=[float(y["eta"][k]) for y in truth],pilot_power_w=float(a["pilot_power_w"]),
                          pilot_noise_variance_w=float(a["pilot_noise_variance"]),pilot_symbol=[1.,0.],
                          pilot_real_imag=[[float(f["pilot_raw_y"][k,j].real),float(f["pilot_raw_y"][k,j].imag)] for f in obs],
                          pilot_abs_squared_w=[float(abs(f["pilot_raw_y"][k,j])**2) for f in obs],
                          episode_ids=[str(f["episode_id"]) for f in obs],
                          reference_m=truth[0]["rx_reference_m"].tolist(),
                          reference_velocity_mps=truth[0]["rx_reference_velocity_mps"].tolist(),
                          report=dict(modality="load",event_id=str(a["event_sample_id"][i]),
                                      component_mask=a["event_value_mask"][i].tolist(),
                                      values=[f["event_value"][i][f["event_value_mask"][i]].tolist() for f in obs],
                                      source_s=float(a["event_source_s"][i]),arrival_s=float(a["event_arrival_s"][i]),
                                      first_available_frame=q,age_s=float(a["event_age_s"][i])))
        modalities.extend(a["event_modality"])
        ages.extend(a["event_age_s"])
        delivered.update(ids)
        previous_time = t
    if sample is None:
        raise ValueError("short example did not find a paired cargo delivery and visible RF change")
    return dict(load_order=["pallet","loaded"],parent_id=configs[0]["parent_id"],
                split=split_for(configs[0]["parent_id"]),frames_per_load=q+1,dt_s=configs[0]["sampling"]["dt_s"],
                tones=configs[0]["rf"]["tones"],sample=sample,reports_per_load=report_coverage(modalities,ages))

