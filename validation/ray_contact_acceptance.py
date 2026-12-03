"""Controlled open-target vs through-solid tests; real Bullet when requested."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from thz_embodied.episode import code_id
from thz_embodied.world import rotation_z, segment_box_hit, ray_target_inset_m, RAY_RULE


def contact_check(backend_name="analytic"):
    center, size = np.array([.45, 3., 1.03]), np.array([.04, .02, .04])
    snapshot = SimpleNamespace(boxes=((9, center, size, np.eye(3)),), root=np.array([0., 3., 0.]))
    backend = None
    if backend_name == "habitat":
        from thz_embodied.habitat import HabitatBackend
        backend = HabitatBackend(SimpleNamespace(at=lambda t: snapshot))
    elif backend_name != "analytic":
        raise ValueError("unsupported backend")
    records = []
    try:
        for angle in (0., .7, np.pi/2, np.pi):
            rot = rotation_z(angle)
            snapshot.boxes = ((9, center, size, rot),)
            if backend:
                backend.update(snapshot)
            target = center + rot @ np.array([0., -.01, 0.])
            front = target + rot @ np.array([0., -3., 0.])
            behind = target + rot @ np.array([0., 3., 0.])
            # Expected IDs are fixed by independent face/contact construction.
            for name, origin, end, expected in (
                ("front_surface", front, target, -1),
                ("through_bracket", behind, target, 9),
                ("penetration_0.1mm", front, target + rot@[0., .0001, 0.], 9),
                ("clearance_0.1mm", front, target - rot@[0., .0001, 0.], -1),
            ):
                analytic = -1 if segment_box_hit(origin,end,center,size,rot) is None else 9
                actual = backend.cast(origin,end) if backend else analytic
                assert analytic == expected and actual == expected, (angle,name,expected,analytic,actual)
                records.append({"angle_rad":angle,"case":name,"expected":expected,"actual":actual,
                                "origin_m":origin.tolist(),"target_m":end.tolist(),
                                "target_inset_m":ray_target_inset_m(origin,end)})
        return {"ok":True,"real_habitat_executed":backend is not None,"ray_rule":RAY_RULE,
                "package_code_id":code_id(),"records":records,
                "backend_evidence":backend.evidence() if backend else None}
    finally:
        if backend:
            backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend",choices=("analytic","habitat"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = contact_check(args.backend)
    with args.out.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps({"ok":result["ok"],"cases":len(result["records"]),
                      "real_habitat_executed":result["real_habitat_executed"]}))
