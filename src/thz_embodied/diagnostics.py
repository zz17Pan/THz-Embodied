"""Offline, geometry-only trajectory and sensor coverage on the actual frame grid."""
import numpy as np

from .episode import split_for
from .events import MODALITIES, event_bins, generate_events
from .journal import data_budget
from .motion import primitive_durations
from .robot_geometry import receiver_carrier
from .world import World, rotation_z, visibility

STAGES = ("travel", "lift", "turn", "return", "complete")


def report_coverage(modality, age):
    modality, age = np.asarray(modality), np.asarray(age)
    result = {}
    for i, name in enumerate(MODALITIES):
        ages = age[modality == i]
        result[name] = {"received":len(ages), "mean_age_s":float(ages.mean()) if len(ages) else None,
                        "max_age_s":float(ages.max()) if len(ages) else None}
    return result


def footprint(snap, world):
    # The current fixtures and racks are world-axis-aligned. Robot OBBs yaw together.
    rotation = rotation_z(snap.heading)
    board = receiver_carrier(snap.lift)
    parts = [b for b in snap.boxes if b[0] in world.robot_ids]
    parts.append((14, snap.root+rotation@board.center, board.size, rotation))
    axes = np.vstack((np.eye(2), rotation[:2,:2].T))
    centers = np.array([b[1][:2] for b in parts])
    extents = np.array([b[2][:2] for b in parts]) @ abs(axes@rotation[:2,:2]).T / 2
    closest = None
    for ident, center, size, _ in snap.boxes:
        if ident in world.robot_ids:
            continue
        gaps = (abs((centers-center[:2])@axes.T)-extents-abs(axes)@(size[:2]/2)).max(axis=1)
        i = int(gaps.argmin())
        if closest is None or gaps[i] < closest[0]:
            part = parts[i][0]
            closest = (float(gaps[i]), world.part_roles.get(part,"receiver_carrier"), world.part_roles[ident])
    return closest


def diagnose(config):
    w = World(config, streaming=True)
    c = w.config
    if not w.modern:
        raise ValueError("trajectory diagnostics require explicit robot and receiver mount (config-v2)")
    dt = c["sampling"]["dt_s"]
    times = np.arange(c["sampling"]["frames"])*dt
    events = generate_events(w,times)
    delivered = event_bins(events,times)
    coverage = report_coverage(np.concatenate([e["modality"] for e in delivered]),
                               np.concatenate([t-e["source_s"] for t,e in zip(times,delivered)]))
    for i,name in enumerate(MODALITIES):
        rows = events["modality"] == i
        passed = rows & events["valid"]
        coverage[name].update(source_count=int(rows.sum()), dropped=int((rows & ~passed).sum()),
                              beyond_window=int((passed & (events["arrival_s"] > times[-1])).sum()))
    stages, vis, peaks = [], [], np.zeros(3)
    minimum, contacts = None, []
    backend = None
    if c["backend"] == "habitat":
        from .habitat import HabitatBackend
        backend = HabitatBackend(w)
    try:
        for q,t in enumerate(times):
            s = w.at(t)
            if backend is not None:
                backend.update(s)
            vis.append(visibility(w,s,backend=backend)["eta"])
            stages.append(s.task)
            peaks = np.maximum(peaks, [np.linalg.norm(s.root_velocity), abs(s.yaw_rate),abs(s.lift_rate)])
            gap,part,obstacle = footprint(s,w)
            if minimum is None or gap < minimum["gap_m"]:
                minimum = dict(frame=q,time_s=float(t),part=part,obstacle=obstacle,gap_m=gap)
            if gap <= 0:
                if contacts and contacts[-1]["last_frame"] == q-1 and (part,obstacle) == (
                        contacts[-1]["part"],contacts[-1]["obstacle"]):
                    contacts[-1].update(last_frame=q,last_s=float(t))
                else:
                    contacts.append(dict(first_frame=q,last_frame=q,first_s=float(t),last_s=float(t),
                                         part=part,obstacle=obstacle))
        backend_info = backend.evidence() if backend is not None else {"backend":"analytic"}
    finally:
        if backend is not None:
            backend.close()
    eta, stages = np.asarray(vis), np.asarray(stages)
    durations = primitive_durations(c["world"])
    sections = {}
    for i,name in enumerate(STAGES):
        idx = np.flatnonzero(stages==i)
        if len(idx):
            sections[name] = dict(first_frame=int(idx[0]),last_frame=int(idx[-1]),frames=len(idx),
                                  first_s=float(times[idx[0]]),last_s=float(times[idx[-1]]),
                                  mean_eta=float(eta[idx].mean()))
    return dict(parent_id=c["parent_id"],split=split_for(c["parent_id"]), route=c["world"].get("route","straight"),
                layout=c["world"].get("layout","open-aisle"), frames=len(times), dt_s=dt,
                sampled_end_s=float(times[-1]), durations_s=durations, stages=sections, backend=backend_info,
                peak_root_speed_mps=float(peaks[0]), peak_yaw_rate_radps=float(peaks[1]),
                peak_lift_speed_mps=float(peaks[2]), mount=c["world"]["rx_mount"],
                visibility=dict(min_per_subarray=eta.min(0).tolist(),max_per_subarray=eta.max(0).tolist(),
                                mean_per_subarray=eta.mean(0).tolist(), all_clear_frames=int((eta.min(1)==1).sum()),
                                fully_blocked_frames=int((eta.max(1)==0).sum())),
                reports=coverage, data_budget=data_budget(c), minimum_horizontal_gap=minimum,
                potential_footprint_overlaps=contacts)

