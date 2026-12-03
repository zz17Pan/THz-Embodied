"""Swept footprint bounds and independent native/analytic checks on design fixtures."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from thz_embodied import __version__
from thz_embodied.episode import code_id, split_for
from thz_embodied.habitat import HabitatBackend
from thz_embodied.journal import journal_config
from thz_embodied.robot_geometry import receiver_carrier, robot_parts
from thz_embodied.world import World, visibility, rotation_z

spec = importlib.util.spec_from_file_location("mount_audit", Path(__file__).with_name("mount_audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def gaps(snap, world):
    rotation = rotation_z(snap.heading)
    carrier = receiver_carrier(snap.lift)
    parts = [b for b in snap.boxes if b[0] in world.robot_ids]
    parts.append((14, snap.root+rotation@carrier.center, carrier.size, rotation))
    centers = np.array([b[1][:2] for b in parts])
    sizes = np.array([b[2][:2] for b in parts])
    axes = np.vstack([np.eye(2), rotation[:2,:2].T])
    radii = sizes @ abs(axes@rotation[:2,:2]).T/2
    gap = np.inf
    for ident, center, size, _ in snap.boxes:
        if ident in world.robot_ids:
            continue
        separation = abs((centers-center[:2])@axes.T)-radii-abs(axes)@(size[:2]/2)
        gap = min(gap, float(separation.max(axis=1).min()))
    return gap


def sweep(route, layout):
    c = journal_config(route=route, layout=layout)
    w = World(c, streaming=True)
    g = c["world"]
    dt = c["sampling"]["dt_s"]
    pieces = list(robot_parts(g["robot"], 0.))+[receiver_carrier(0.)]
    radius = max(np.linalg.norm(abs(p.center[:2])+p.size[:2]/2) for p in pieces)
    max_step = dt*(g["speed_mps"]+g["turn_rate_radps"]*radius)
    min_gap, peak_speed, peak_turn, peak_lift, vel_error = np.inf, 0., 0., 0., 0.
    stages = set()
    for i in range(c["sampling"]["frames"]):
        t = i*dt
        snap = w.at(t)
        stages.add(snap.task)
        min_gap = min(min_gap, gaps(snap, w))
        peak_speed = max(peak_speed, np.linalg.norm(snap.root_velocity))
        peak_turn = max(peak_turn, abs(snap.yaw_rate))
        peak_lift = max(peak_lift, abs(snap.lift_rate))
        if i % 31 == 1:
            velocity = (w.at(t+1e-5).rx_reference-w.at(t-1e-5).rx_reference)/2e-5
            vel_error = max(vel_error, np.linalg.norm(velocity-snap.rx_reference_velocity))
    assert stages == set(range(5)) and min_gap > max_step and vel_error < 1e-7
    assert peak_speed <= g["speed_mps"]+1e-12 and peak_turn <= g["turn_rate_radps"]+1e-12
    assert peak_lift <= g["lift_rate_mps"]+1e-12
    np.testing.assert_allclose(snap.root, g["root_start_m"], atol=1e-13)
    return dict(route=route, layout=layout, frames=i+1, parent=c["parent_id"], split=split_for(c["parent_id"]),
                min_footprint_separation_m=min_gap, max_body_point_travel_per_frame_m=max_step,
                peak_root_mps=peak_speed, peak_yaw_radps=peak_turn, peak_lift_mps=peak_lift,
                max_reference_velocity_error_mps=vel_error)


def snapshots(route, layout, cargo, times):
    c = journal_config(route=route, layout=layout, cargo=cargo)
    c["backend"] = "habitat"
    w = World(c, streaming=True)
    native = HabitatBackend(w)
    records = []
    try:
        for t in times:
            snap = w.at(t)
            native.update(snap)
            actual = visibility(w, snap, backend=native)
            analytic = visibility(w, snap)
            independent = audit.face_ids(w.tx, snap.rx, snap.boxes).reshape(8,64,16).transpose(0,2,1)
            np.testing.assert_array_equal(actual["hit"], independent)
            np.testing.assert_array_equal(actual["hit"], analytic["hit"])
            np.testing.assert_array_equal(actual["eta"], analytic["eta"])
            counts = actual["B"].sum((1,2))
            fixtures = int(np.count_nonzero(actual["hit"] == 15))
            if layout == "pallet-stack" and route == "s-bend":
                if t == 11.:
                    assert counts[5] == 576 and abs(actual["eta"][5]-.5624667407860564) < 1e-12
                if t == 11.5:
                    assert counts.tolist() == [0]*4+[1024]*4 and fixtures == 4096
            if route == "s-bend" and layout == "open-aisle" and t == 11.5:
                assert counts.sum() == 8192
            assert (6 in [b[0] for b in snap.boxes]) == cargo and all(i in [b[0] for b in snap.boxes] for i in (10,11,12,13))
            records.append(dict(time_s=t, clear_per_subarray=counts.tolist(), eta=actual["eta"].tolist(),
                                fixture_first_hits=fixtures, compared_first_hits=independent.size))
        evidence = native.evidence()
        assert evidence["real_habitat_executed"] and evidence["cast_ray_count"] == 8192*len(times)
    finally:
        native.close()
    return dict(route=route, layout=layout, cargo=cargo, parent=c["parent_id"], records=records, backend=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    layouts = ("open-aisle", "rack-end", "pallet-stack")
    sweeps = [sweep(r, s) for r in ("straight", "quarter-turn", "s-bend") for s in layouts]
    checks = [snapshots("s-bend", s, cargo, [11.,11.5]) for s in layouts for cargo in (True,False)]
    checks.append(snapshots("quarter-turn", "rack-end", True, [0., 1., 4., 7., 16.]))
    assert any(v["fixture_first_hits"] for row in checks if row["layout"] == "rack-end" for v in row["records"])
    assert len({row["parent"] for row in checks if row["route"] == "s-bend"}) == 1
    args.report.write_text(json.dumps(dict(version=__version__, code_id=code_id(), sweeps=sweeps,
                                           native_checks=checks), indent=2)+"\n")
