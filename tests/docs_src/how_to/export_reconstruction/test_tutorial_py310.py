"""Verify the documented output and standalone entry point."""
import subprocess
import sys
from pathlib import Path

import pytest

from docs_src.how_to.export_reconstruction import tutorial_py310

pytestmark = pytest.mark.req("NFR-DOCS-002")
ROOT = Path(__file__).resolve().parents[4]
EXPECTED = 'COLMAP camera: OPENCV_FISHEYE\nimages: 2\nCOLMAP poses match: True\nnerfstudio poses match: True\n'


def test_documented_output(capsys):
    tutorial_py310.main()
    assert capsys.readouterr().out == EXPECTED


def test_runs_as_a_module():
    result = subprocess.run([sys.executable, "-m", "docs_src.how_to.export_reconstruction.tutorial_py310"],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout == EXPECTED
