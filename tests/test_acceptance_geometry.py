"""Exercise visibility with a controlled occluder."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ["statistical_acceptance", "habitat_acceptance"])
def test_acceptance_scripts_support_isolated_help(name, tmp_path):
    path = Path(__file__).resolve().parents[1] / "validation" / (name+".py")
    result = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(path), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr


def test_controlled_cargo_acceptance_explains_hit_eta_channel_and_pilot():
    path = Path(__file__).resolve().parents[1] / "validation" / "geometry_acceptance.py"
    assert path.exists(), "shared controlled geometry acceptance missing"
    spec = importlib.util.spec_from_file_location("geometry_acceptance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.controlled_cargo_check("analytic")
    assert report["backend"] == "analytic" and report["real_habitat_executed"] is False
    assert report["cargo_hit_count"] > 0 and report["eta_absent"] > report["eta_loaded"]
    assert report["channel_delta_norm"] > 0 and report["pilot_delta_norm"] > 0
    assert report["rx_pose_unchanged"] and report["pallet_retained"]
