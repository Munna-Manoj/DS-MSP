"""Executable camera/point/map interchange example."""
import subprocess
import sys
from pathlib import Path

import pytest

from docs_src.guides.multi_model import opencv_interop

ROOT = Path(__file__).resolve().parents[4]
pytestmark = pytest.mark.req("NFR-DOCS-002", "FR-INTEROP-001")


def test_main_prints_expected_values(capsys):
    opencv_interop.main()
    output = capsys.readouterr().out
    assert "projection agreement: True" in output
    assert "corrected image: (64, 96)" in output
    assert "native family: fisheye" in output


def test_module_runs_as_script():
    result = subprocess.run(
        [sys.executable, "-m", "docs_src.guides.multi_model.opencv_interop"],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "projection agreement: True" in result.stdout
