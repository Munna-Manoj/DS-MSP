"""Mirrored test for docs_src/rig/reference/pose_convention.py."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]


def _smoke(module: str) -> str:
    r = subprocess.run([sys.executable, "-m", f"docs_src.rig.reference.{module}"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout



def test_report_pose_matches_yaml(capsys):
    from docs_src.rig.reference import pose_convention

    pose_convention.main()
    out = capsys.readouterr().out
    assert "T_ref_c == YAML camera_pose_matrix: True" in out
    assert "T_ref_c == inv(T_c_ref): True" in out
    assert "centre_in_ref == YAML translation: True" in out
    assert "centre_in_ref = [0.2744, -0.0296, 0.1278]" in out


def test_module_runs_as_script():
    assert "inv(T_c_ref): True" in _smoke("pose_convention")


pytestmark = pytest.mark.req("NFR-DOCS-002")
