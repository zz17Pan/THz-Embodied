"""Teaching CLI must start from an isolated installed interpreter."""
from pathlib import Path
import subprocess
import sys


def test_orientation_cli_isolated_sibling_import():
    example = Path(__file__).resolve().parents[1]/'examples/orientation_sensitivity.py'
    result = subprocess.run([sys.executable,'-I','-B',str(example),'--help'],capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert '--reference' in result.stdout
