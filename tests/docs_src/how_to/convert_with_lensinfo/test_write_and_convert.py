"""Mirrored test for docs_src/how_to/convert_with_lensinfo/write_and_convert.py.

Asserts the exact values shown on docs/how-to/convert_with_lensinfo.md.
"""
import pytest
import subprocess
import sys
from pathlib import Path

from docs_src.how_to.convert_with_lensinfo import write_and_convert

pytestmark = pytest.mark.req("FR-ADAPT-003")

ROOT = Path(__file__).resolve().parents[4]


def test_main_prints_expected_values(capsys):
    write_and_convert.main()
    out = capsys.readouterr().out
    assert "lensinfo: 474 bytes, 40 views, source=kb" in out
    assert "target=eucm views_used=40" in out
    assert "fit_rms_px=0.09" in out


def test_module_runs_as_script():
    result = subprocess.run(
        [sys.executable, "-m", "docs_src.how_to.convert_with_lensinfo.write_and_convert"],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "target=eucm" in result.stdout
