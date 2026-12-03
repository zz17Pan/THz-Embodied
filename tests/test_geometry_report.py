"""Check geometry drawings and numeric outputs against the generated scene."""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET


def test_geometry_report_uses_four_world_snapshots(tmp_path):
    path = Path(__file__).resolve().parents[1]/"validation"/"geometry_report.py"
    assert path.exists(), "reproducible geometry report missing"
    spec = importlib.util.spec_from_file_location("geometry_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.make_report(tmp_path/"geometry")
    assert len(report["snapshots"]) == 4
    assert {s["task"] for s in report["snapshots"]} >= {0, 1, 2}
    assert report["physical_checks_passed"]
    assert all(len(s["boxes"]) == 13 for s in report["snapshots"])
    assert len({s["heading_rad"] for s in report["snapshots"]}) >= 2
    svg = ET.parse(tmp_path/"geometry"/"geometry.svg")
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(svg.findall(".//s:g[@class='panel']", ns)) == 12
