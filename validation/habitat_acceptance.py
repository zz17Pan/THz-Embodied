"""Check native Habitat geometry and RF observations on loaded and unloaded 32-frame episodes from the installed package."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import thz_embodied
from thz_embodied.config import preset
from thz_embodied.episode import code_id, read_observations, read_truth
from thz_embodied.habitat import HabitatBackend, preflight
from thz_embodied.world import World, visibility

# Explicit sibling test helper, without adding source paths under isolated Python.
_spec = importlib.util.spec_from_file_location("geometry_acceptance", Path(__file__).with_name("geometry_acceptance.py"))
_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_geometry)
controlled_cargo_check = _geometry.controlled_cargo_check


def save(path, value):
    Path(path).write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assert "site-packages" in thz_embodied.__file__
    records = []
    report = {"status": "IN_PROGRESS", "python": platform.python_version(),
              "numpy": np.__version__,
              "package_code_id": code_id(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "preflight": preflight(), "records": records}
    save(out / "report.json", report)

    def cli(name, *args):
        command = [sys.executable, "-I", "-B", "-m", "thz_embodied.cli", *map(str, args)]
        start = time.monotonic()
        result = subprocess.run(command, cwd=out, capture_output=True, timeout=120)
        records.append({"name": name, "action": args[0], "exit": result.returncode,
                        "seconds": time.monotonic()-start})
        save(out / "report.json", report)
        if result.returncode:
            raise RuntimeError(name + ": " + result.stderr.decode(errors="replace")[-6000:])
        return json.loads(result.stdout)

    try:
        report["controlled_cargo"] = controlled_cargo_check("habitat")
        # Compare the native segment hits with analytic box intersections.
        config = preset("habitat-reference")
        world = World(config)
        backend = HabitatBackend(world)
        geometry = []
        try:
            for t in (0., .7, 11., 14., 24.):
                snapshot = world.at(t)
                backend.update(snapshot)
                real = visibility(world, snapshot, backend=backend)
                analytic = visibility(world, snapshot)
                mismatch = int(np.count_nonzero(real["hit"] != analytic["hit"]))
                geometry.append({"time_s": t, "rays": real["hit"].size,
                                 "hit_mismatches": mismatch})
                assert mismatch == 0, geometry[-1]
            assert backend.evidence()["renderer_enabled"] is False
        finally:
            backend.close()
        report["geometry_probes"] = geometry
        episodes = []
        truth_by_load = []
        for loaded in (True, False):
            name = "loaded" if loaded else "absent-load"
            config = preset("habitat-reference")
            config["sampling"] = {"frames":32, "dt_s":1.0}
            config["world"]["robot"]["cargo"] = loaded
            config_path = out / (name + ".json")
            save(config_path, config)
            result = cli(name + "-generate", "generate", "--config", config_path,
                         "--out", out / name)
            episode = Path(result["episode"])
            check = cli(name + "-validate", "validate", episode)
            replay = cli(name + "-replay", "replay", episode)
            cli(name + "-inspect", "inspect", episode)
            public_dir = out / (name + "-observations-only")
            public_dir.mkdir()
            for filename in ("observations.json", "observations.npz"):
                shutil.copyfile(episode / filename, public_dir / filename)
            public_check = cli(name + "-validate-observations", "validate-observations", public_dir)
            cli(name + "-inspect-observations", "inspect", public_dir)
            truth = read_truth(episode)
            observed = read_observations(episode)
            metadata = json.loads((episode / "manifest.json").read_text())
            evidence = metadata["backend_evidence"]
            assert evidence["real_habitat_executed"] and not evidence["renderer_enabled"]
            assert evidence["object_updates"] >= 32 and evidence["cast_ray_count"] == int(np.prod(metadata["arrays"]["truth"]["hit"]["shape"]))
            assert np.any(truth["pilot_noiseless_y"] != 0)
            reference_world = World(config)
            expected_hits = np.stack([
                visibility(reference_world, reference_world.at(float(t)))["hit"]
                for t in observed["time_s"]
            ])
            np.testing.assert_array_equal(truth["hit"], expected_hits)
            assert np.all((truth["eta"] >= 0) & (truth["eta"] <= 1))
            if not loaded:
                assert not np.any(truth["hit"] == 6)
            assert all(k not in observed for k in ("H", "eta", "rx_m", "root_m"))
            size = sum(f.stat().st_size for f in episode.iterdir())
            assert size < 500_000_000 and len(observed["time_s"]) == 32
            assert check["ok"] and replay["ok"] and replay["habitat_recast"] is False
            episodes.append({"name": name, "episode_id": episode.name, "bytes": size,
                             "config_id": metadata["config_id"], "files": metadata["files"],
                             "backend": evidence, "validate": check, "replay": replay,
                             "public_observation_validation": public_check,
                             "eta_min": float(truth["eta"].min()),
                             "eta_max": float(truth["eta"].max())})
            truth_by_load.append(truth)
        a, b = truth_by_load
        report["reference_cargo_effect"] = {key: bool(np.any(a[key] != b[key])) for key in ("eta", "H", "pilot_noiseless_y")}
        for name in ("root_m", "rx_m", "rx_reference_velocity_mps", "rx_rotation_world", "tx_m", "hardware_phi_rad", "hardware_tau_s"):
            np.testing.assert_array_equal(a[name], b[name])
        report.update(status="PASS_REAL_HABITAT", episodes=episodes,
                      load_intervention=True, renderer_enabled=False)
    except BaseException as exc:
        report.update(status="FAIL", error=type(exc).__name__)
        raise
    finally:
        save(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
