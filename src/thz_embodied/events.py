"""Sample once, then transport; true source and arrival clocks in seconds."""
import numpy as np
from .config import realization_key, seed_for
from .clocks import seconds, grid_stamp, delivery_frames

MODALITIES = ("odom_xy", "yaw", "lift", "task", "load")


def generate_events(world, frame_times):
    c = world.config
    e = c["events"]
    modern = c["schema"] == "thz-embodied-config-v2"
    cargo = c["world"]["robot"]["cargo"] if modern else c["world"]["load"]
    dt = seconds(frame_times[1] if len(frame_times) > 1 else c["sampling"]["dt_s"])
    end = (len(frame_times)-1)*dt
    rows = []
    key = realization_key(c)
    for modality, period in enumerate(e["period_s"]):
        noise = np.random.default_rng(seed_for(c["seed"],key,f"sensor-{modality}"))
        transport = np.random.default_rng(seed_for(c["seed"],key,f"transport-{modality}"))
        source_period = seconds(period)
        for index in range(int(end // source_period)+1):
            nominal = index*source_period
            t = grid_stamp(nominal, dt)
            state = world.at(float(t))
            payload = (state.root[:2], [state.heading], [state.lift], [state.task], [int(cargo)])[modality]
            value = np.zeros(2)
            mask = np.zeros(2, bool)
            value[:len(payload)] = payload + noise.normal(0,e["noise_std"][modality],len(payload))
            if modern and modality == 1:
                value[0] = (value[0]+np.pi) % (2*np.pi)-np.pi
            mask[:len(payload)] = True
            # Draw transport independently of sensor noise, even at zero jitter/dropout.
            jitter = transport.random()*e["jitter_s"][modality]
            arrival = grid_stamp(nominal+seconds(e["delay_s"][modality])+seconds(jitter), dt)
            valid = transport.random() >= e["dropout"]
            rows.append((f"{c['parent_id']}:{modality}:{index}",modality,t,arrival,value,mask,valid))
    return {
        "sample_id":np.array([r[0] for r in rows]),
        "modality":np.array([r[1] for r in rows],dtype=np.int64),
        "source_s":np.array([r[2] for r in rows], dtype=float),
        "arrival_s":np.array([r[3] for r in rows], dtype=float),
        "value":np.array([r[4] for r in rows]),
        "value_mask":np.array([r[5] for r in rows]),
        "valid":np.array([r[6] for r in rows]),
    }


def available_events(events, frame_times, frame):
    if not 0 <= frame < len(frame_times):
        raise ValueError("invalid frame")
    return event_bins(events, frame_times)[frame]


def event_bins(events, frame_times):
    """Stable first valid delivery in (previous frame, current frame]."""
    bins = [[] for _ in frame_times]
    seen = set()
    for row in np.argsort(events["arrival_s"], kind="stable"):
        identity = events["sample_id"][row]
        if not events["valid"][row] or identity in seen:
            continue
        seen.add(identity)
        frame = delivery_frames(frame_times, events["arrival_s"][row])
        if frame < len(bins):
            bins[frame].append(row)
    return [{k: v[np.asarray(rows, dtype=int)] for k,v in events.items()} for rows in bins]
