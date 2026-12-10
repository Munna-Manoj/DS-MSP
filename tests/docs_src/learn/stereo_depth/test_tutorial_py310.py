"""Verify the documented output and standalone entry point."""
import subprocess
import sys
from pathlib import Path

import pytest

from docs_src.learn.stereo_depth import tutorial_py310

pytestmark = pytest.mark.req("NFR-DOCS-002")
ROOT = Path(__file__).resolve().parents[4]
EXPECTED = 'cost volume: (120, 120, 64)\npoint cloud has XYZ columns: True\ncentral median range error below 5%: True\n'


def test_documented_output(capsys):
    tutorial_py310.main()
    assert capsys.readouterr().out == EXPECTED


def test_runs_as_a_module():
    result = subprocess.run([sys.executable, "-m", "docs_src.learn.stereo_depth.tutorial_py310"],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout == EXPECTED
