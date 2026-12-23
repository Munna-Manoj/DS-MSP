"""Mirrored test for docs_src/rig/reference/decision_codes.py."""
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



DOCUMENTED = {
    "audit_{...}", "camera_coverage_low", "camera_fit_bad", "camera_fit_weak",
    "camera_gross_corners", "camera_no_data", "camera_not_linked", "config_warning",
    "fixed_lens_disagrees", "frames_unsupported", "gate_refused", "held_lens_rejected",
    "intrinsics_shared",
    "lens_at_bound", "lens_crossval", "lens_edge_uncertain", "lens_seeded", "lens_unbounded",
    "lens_uncertain", "link_limits_unset", "link_uncertain", "link_undetermined",
    "not_converged", "not_validated", "sigma_assumes_exact_lens", "solver_numerical_failure",
    "truth_failed", "validated", "validation_disagrees", "validation_incomplete",
    "validation_session_unusable",
}


def test_codes_match_the_reference_page():
    from docs_src.rig.reference import decision_codes

    assert set(decision_codes.reason_codes()) == DOCUMENTED


def test_exit_codes(capsys):
    from docs_src.rig.reference import decision_codes

    decision_codes.main()
    out = capsys.readouterr().out
    assert "exit 0  PROCEED" in out and "exit 2  PROCEED_WITH_CAUTION" in out
    assert "exit 3  DO_NOT_USE" in out


def test_module_runs_as_script():
    assert "camera_fit_bad" in _smoke("decision_codes")


pytestmark = pytest.mark.req("NFR-DOCS-002")
