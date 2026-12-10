"""Check the complete program and the output printed in the tutorial."""
import subprocess
import sys
from pathlib import Path

import pytest

from docs_src.learn.first_steps import tutorial_py310

pytestmark = pytest.mark.req("NFR-DOCS-002")
EXPECTED = 'valid: [True, True, True]\npixels: [[320.0, 240.0], [427.93, 240.0], [320.0, 347.93]]\nunit rays: [[0.0, 0.0, 1.0], [0.447, 0.0, 0.894], [0.0, 0.447, 0.894]]\ndirections match: True\n'


def test_printed_output(capsys):
    tutorial_py310.main()
    assert capsys.readouterr().out == EXPECTED


def test_standalone_program():
    result = subprocess.run(
        [sys.executable, "-m", "docs_src.learn.first_steps.tutorial_py310"],
        cwd=Path(__file__).resolve().parents[4], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == EXPECTED
