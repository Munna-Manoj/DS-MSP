"""Verify the documented output and standalone entry point."""
import subprocess
import sys
from pathlib import Path

import pytest

from docs_src.learn.visual_odometry import tutorial_py310

pytestmark = pytest.mark.req("NFR-DOCS-002")
ROOT = Path(__file__).resolve().parents[4]
EXPECTED = 'camera poses: (4, 4, 4)\naligned ATE below 1e-6: True\n'


def test_documented_output(capsys):
    tutorial_py310.main()
    assert capsys.readouterr().out == EXPECTED


def test_runs_as_a_module():
    result = subprocess.run([sys.executable, "-m", "docs_src.learn.visual_odometry.tutorial_py310"],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout == EXPECTED
