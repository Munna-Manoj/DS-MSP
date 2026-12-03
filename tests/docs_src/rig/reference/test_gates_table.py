"""Mirrored test for docs_src/rig/reference/gates_table.py."""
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



def test_gate_defaults_and_production(capsys):
    from docs_src.rig.reference import gates_table

    gates_table.main()
    out = capsys.readouterr().out
    assert "| `audit_gate` | off / warn / refuse | `warn` | `refuse` |" in out
    assert "| `coverage_gate` | off / warn / refuse | `warn` | `unchanged` |" in out
    assert "| `crossval_gate` | off / warn / refuse | `off` | `unchanged` |" in out
    assert "| `reject_outliers` | true / false | `false` | `true` |" in out


def test_module_runs_as_script():
    assert "`profile: production`" in _smoke("gates_table")


pytestmark = pytest.mark.req("NFR-DOCS-002")
