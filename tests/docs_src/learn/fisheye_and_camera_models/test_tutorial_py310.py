"""Check the beginner fisheye example without an external dataset."""
import subprocess
import sys
from pathlib import Path

import pytest

from docs_src.learn.fisheye_and_camera_models import tutorial_py310

pytestmark = pytest.mark.req("NFR-DOCS-002")
ROOT = Path(__file__).resolve().parents[4]


def test_printed_pixel_ray_roundtrip(capsys):
    tutorial_py310.main()
    assert capsys.readouterr().out == (
        "valid pixels: [True, True, True]\n"
        "unit rays: [[-0.5581, -0.2478, 0.7919], [0.1315, -0.3046, 0.9434], [0.1237, 0.3993, 0.9085]]\n"
        "round-trip below 1e-9 px: True\n"
    )


def test_runs_as_a_module():
    result = subprocess.run(
        [sys.executable, "-m", "docs_src.learn.fisheye_and_camera_models.tutorial_py310"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "round-trip below 1e-9 px: True" in result.stdout
