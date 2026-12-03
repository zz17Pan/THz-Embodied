"""Draw the procedural scene from its oriented boxes and report the contact gaps and poses. The SVG enlarges the receiver marker for legibility."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from thz_embodied import __version__
from thz_embodied.config import preset
from thz_embodied.episode import code_id
from thz_embodied.world import World


SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))
FACES = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
         (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
COLORS = {1: "#94a3b8", 2: "#475569", 3: "#0f766e", 4: "#2563eb",
          5: "#2563eb", 6: "#f59e0b", 9: "#db2777", 10: "#a16207",
          11: "#a16207", 12: "#a16207", 13: "#a16207"}


def numeric_checks(world, snap):
    # Transform the robot boxes into body coordinates to measure contact and overlap.
    robot = [b for b in snap.boxes if b[0] in world.robot_ids]
    rotation = next(b[3] for b in robot if b[0] == 1)
    bounds = {i: ((c-snap.root) @ rotation-s/2, (c-snap.root) @ rotation+s/2)
              for i, c, s, _ in robot}
    def overlap(i, j):
        lo, hi = bounds[i]
        lj, hj = bounds[j]
        return np.maximum(0., np.minimum(hi, hj)-np.maximum(lo, lj))
    areas = [float(np.prod(overlap(i, 10)[:2])) for i in (4, 5)]
    gaps = [float(bounds[10][0][2]-bounds[i][1][2]) for i in (4, 5)]
    cargo_gap = float(bounds[6][0][2]-bounds[10][1][2])
    max_volume = max(float(np.prod(overlap(i, j))) for i, j in itertools.combinations(bounds, 2))
    assert min(areas) > .03 and max(abs(g) for g in gaps) < 1e-12
    assert abs(cargo_gap) < 1e-12 and max_volume < 1e-14
    assert np.all(bounds[6][0][:2] >= bounds[10][0][:2]-1e-12)
    assert np.all(bounds[6][1][:2] <= bounds[10][1][:2]+1e-12)
    local_rx = (snap.rx-snap.root) @ rotation
    assert not any(np.any(np.all((local_rx > lo+1e-12) & (local_rx < hi-1e-12), axis=1))
                   for lo, hi in bounds.values())
    np.testing.assert_allclose(snap.rx.mean(axis=0), snap.rx_reference, atol=1e-14)
    if snap.time > 1e-4:
        numeric_velocity = (world.at(snap.time+1e-5).rx_reference-world.at(snap.time-1e-5).rx_reference)/2e-5
        np.testing.assert_allclose(numeric_velocity, snap.rx_reference_velocity, atol=2e-6, rtol=0)
    return {"fork_support_area_m2": areas, "fork_deck_gap_m": gaps,
            "cargo_deck_gap_m": cargo_gap, "max_robot_overlap_m3": max_volume,
            "receiver_outside_solid_interiors": True}


def make_report(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    world = World(preset("quickstart"))
    w = world.config["world"]
    travel = 1.5*w["route_length_m"]/w["speed_mps"]
    lifting = 1.5*w["lift_height_m"]/w["lift_rate_mps"]
    turning = 1.5*np.pi/w["turn_rate_radps"]
    cases = [("Low / rest", 0.), ("Straight travel", travel/2),
             ("High / lift end", travel+lifting), ("High / mid turn", travel+lifting+turning/2)]
    snapshots = [world.at(t) for _, t in cases]
    checks = [numeric_checks(world, s) for s in snapshots]
    projections = [("Top: world x-y", np.array([[1., 0.], [0., 1.], [0., 0.]])),
                   ("Side: world x-z", np.array([[1., 0.], [0., 0.], [0., 1.]])),
                   ("Axonometric (equal-scale axes)", np.array([[.7071, -.4082], [-.7071, -.4082], [0., .8165]]))]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="1420" viewBox="0 0 1260 1420">',
           '<rect width="1260" height="1420" fill="white"/>',
           '<g font-family="sans-serif" fill="#0f172a">',
           '<text x="30" y="35" font-size="24">Carriage, pallet and cargo geometry</text>',
           '<text x="30" y="62" font-size="15">World axes relative to base root; metres. Rx red marker enlarged; racks omitted from drawing.</text>']
    legend = [("chassis", 1), ("mast", 2), ("carriage", 3), ("forks", 4),
              ("pallet", 10), ("cargo", 6), ("Rx bracket", 9)]
    for n, (name, ident) in enumerate(legend):
        x = 30+n*165
        svg += [f'<rect x="{x}" y="83" width="16" height="16" fill="{COLORS[ident]}"/>',
                f'<text x="{x+23}" y="96" font-size="14">{name}</text>']
    for row, ((name, t), snap) in enumerate(zip(cases, snapshots)):
        top = 120+row*315
        svg.append(f'<text x="30" y="{top+18}" font-size="17">{name}: t={t:.4f} s, yaw={snap.heading:.4f} rad, lift={snap.lift:.3f} m</text>')
        for col, (title, projection) in enumerate(projections):
            left = 20+col*415
            # Project the box vertices at the same metric scale in every panel.
            origin = np.array([left+195, top+253.])
            def screen(xyz):
                xy = np.asarray(xyz) @ projection
                return origin + xy*np.array([95., -95.])
            svg += ['<g class="panel">', f'<rect x="{left}" y="{top+32}" width="400" height="272" fill="#f8fafc" stroke="#cbd5e1"/>',
                    f'<text x="{left+12}" y="{top+53}" font-size="14">{title}</text>']
            faces = []
            for ident, center, size, rotation in snap.boxes:
                if ident not in world.robot_ids:
                    continue
                vertices = SIGNS*size/2 @ rotation.T+center-snap.root
                for face in FACES:
                    points = vertices[list(face)]
                    # Draw distant faces first. Contact distances are recorded in geometry.json.
                    depth = float(np.mean(points @ np.cross(projection[:, 0], projection[:, 1])))
                    faces.append((depth, ident, screen(points)))
            for _, ident, points in sorted(faces, key=lambda f: f[0]):
                coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
                svg.append(f'<polygon points="{coords}" fill="{COLORS[ident]}" fill-opacity="0.60" stroke="#334155" stroke-width="0.65"/>')
            px, py = screen(snap.rx_reference-snap.root)
            svg += [f'<circle cx="{px:.3f}" cy="{py:.3f}" r="4" fill="#dc2626" stroke="white"/>',
                    f'<text x="{px+6:.3f}" y="{py-5:.3f}" font-size="12">Rx</text>',
                    f'<line x1="{left+15}" y1="{top+286}" x2="{left+62.5}" y2="{top+286}" stroke="#0f172a" stroke-width="2"/>',
                    f'<text x="{left+70}" y="{top+290}" font-size="12">0.5 m (projected plane)</text>', '</g>']
    svg += ['<text x="30" y="1400" font-size="14">Procedural forklift geometry. Component poses and contact gaps are recorded in geometry.json.</text>', '</g></svg>']
    (out/"geometry.svg").write_bytes(("\n".join(svg)+"\n").encode("utf-8"))
    report = {"version": __version__, "package_code_id": code_id(), "geometry_id": world.geometry_id,
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "component poses and contact distances from analytic box geometry",
              "physical_checks_passed": True, "snapshots": []}
    for (name, _), s, check in zip(cases, snapshots, checks):
        report["snapshots"].append({"name": name, "time_s": s.time, "task": s.task,
                                  "heading_rad": s.heading, "lift_m": s.lift,
                                  "root_m": s.root.tolist(), "rx_m": s.rx.tolist(),
                                  "rx_reference_velocity_mps": s.rx_reference_velocity.tolist(),
                                  "checks": check, "boxes": [
                                      {"id": i, "role": world.part_roles[i], "center_m": p.tolist(),
                                       "size_m": z.tolist(), "rotation": r.tolist()} for i, p, z, r in s.boxes]})
    (out/"geometry.json").write_bytes((json.dumps(report, indent=2)+"\n").encode("utf-8"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = make_report(args.out)
    print(json.dumps({"physical_checks_passed": result["physical_checks_passed"],
                      "version": result["version"], "output": str(args.out)}))
