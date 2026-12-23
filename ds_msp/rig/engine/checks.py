"""Check stages: what :func:`ds_msp.rig.pipeline.calibrate_scenario` judges after the solve.

Each stage runs one check on the solved rig and records it on the run context; a gate set to
``refuse`` appends its message to ``ctx.refusals`` (the write stage then refuses), a gate set
to ``warn`` warns. The front-end choice and the solve stage (which runs
:func:`ds_msp.rig.calibrate.calibrate_rig` with its own solve stage list) are here too.
"""

from __future__ import annotations

from .. import pipeline as _p
from .stage import register

#: Default check order.
CHECK_ORDER = (
    "solver_acceptance",     # termination of every BA pass; strict retained topology
    "coverage",              # share of each camera's corners explained
    "metrics",               # fit and reference accuracy; starts the result dictionary
    "covariance",            # report_covariance
    "certify",               # certify
    "audit",                 # observability audit
    "shared_covariance",     # sandwich covariance shared by the next checks
    "lens",                  # per-camera lens sigma
    "diagnostics",           # residual evidence for inspection tools
    "crossval",              # split-data lens cross-validation
    "uncertainty",           # per-pair extrinsic 1-sigma
    "lens_consistency",      # held lenses re-solved free
    "second_session",        # validate_with
)

register("choose_front_end")(_p._step_choose_front_end)
register("solve")(_p._step_solve)
register("solver_acceptance")(_p._check_solver)
register("coverage")(_p._check_coverage)
register("metrics")(_p._check_metrics)
register("covariance")(_p._check_covariance)
register("certify")(_p._check_certify)
register("audit")(_p._check_audit)
register("shared_covariance")(_p._check_shared_covariance)
register("lens")(_p._check_lens)
register("diagnostics")(_p._check_diagnostics)
register("crossval")(_p._check_crossval)
register("uncertainty")(_p._check_uncertainty)
register("lens_consistency")(_p._check_lens_consistency)
register("second_session")(_p._check_second_session)
