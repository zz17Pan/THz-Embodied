"""Compare every Figure 2 snapshot segment with Bullet and bounded-face intersections."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from thz_embodied import __version__
from thz_embodied.figure2 import configurations, recipe
from thz_embodied.habitat import HabitatBackend
from thz_embodied.world import World, visibility

spec = importlib.util.spec_from_file_location("mount_audit", Path(__file__).with_name("mount_audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def compare():
    r = recipe()
    result = []
    for load, config in zip(("pallet", "loaded"), configurations()):
        config["backend"] = "habitat"
        world = World(config, streaming=True)
        backend = HabitatBackend(world)
        rows = []
        try:
            for (label, values), t in zip(sorted(r["snapshot_values"].items()),r["selected_snapshot_times_s"]):
                q = round(t/config["sampling"]["dt_s"])
                snap = world.at(q*config["sampling"]["dt_s"])
                backend.update(snap)
                ref = audit.face_ids(world.tx, snap.rx, snap.boxes).reshape(
                    len(world.centers), -1, len(snap.rx)).transpose(0,2,1)
                analytic = visibility(world,snap)
                native = visibility(world,snap,backend=backend)
                delta = snap.rx[None,:,None,:]-world.tx.reshape(len(world.centers),1,-1,3)
                weights = 1 / np.sum(delta**2,axis=-1)
                eta = (weights*(ref == -1)).sum((1,2))/weights.sum((1,2))
                for name, actual in [("analytic",analytic),("habitat",native)]:
                    np.testing.assert_array_equal(actual["hit"],ref,err_msg=f"{name} {load} {label}")
                    np.testing.assert_array_equal(actual["B"],ref == -1)
                    np.testing.assert_allclose(actual["eta"],eta,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(actual["eta"],values[load],atol=1e-12,rtol=0)
                rows.append(dict(frame=q,time_s=snap.time,pairs=ref.size,
                                 native_vs_faces_mismatches=int((native["hit"]!=ref).sum()),
                                 analytic_vs_faces_mismatches=int((analytic["hit"]!=ref).sum()),
                                 max_eta_error=float(np.abs(native["eta"]-eta).max()),eta=native["eta"].tolist()))
            evidence = backend.evidence()
            if not evidence["real_habitat_executed"] or evidence["cast_ray_count"] != sum(x["pairs"] for x in rows):
                raise ValueError("incomplete native coverage")
            result.append(dict(load=load,frames=rows,backend=evidence))
        finally:
            backend.close()
    return dict(ok=True,version=__version__,loads=result,segments=sum(x["backend"]["cast_ray_count"] for x in result),
                triangle_queries=sum(x["backend"]["native_triangle_query_count"] for x in result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(compare(),indent=2)+"\n")

