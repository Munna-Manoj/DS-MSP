"""Mirrored test for docs_src/rig/reference/config_keys_table.py."""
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



def test_table_has_every_key(capsys):
    from docs_src.rig.reference import config_keys_table
    from ds_msp.rig.config_schema import PROPERTIES

    config_keys_table.main()
    out = capsys.readouterr().out
    assert "| `number_camera` | required |" in out
    assert "**Values:** integer. **Studio:** basic." in out
    assert "| `validate_config` |" in out
    assert sum(line.startswith("| `") for line in out.splitlines()) == len(PROPERTIES)


def test_module_runs_as_script():
    assert "### Boards" in _smoke("config_keys_table")


pytestmark = pytest.mark.req("NFR-DOCS-002")
