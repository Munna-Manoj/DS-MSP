"""Rig calibration engine: the rig run as a list of named, replaceable stages.

:func:`ds_msp.rig.calibrate.calibrate_rig` and :func:`ds_msp.rig.pipeline.calibrate_scenario`
build a :class:`RunContext` and run a stage list over it. Every step -- front end, extrinsic
initialisation, each bundle-adjustment pass, outlier rejection, target refinement, each check,
the decision and the output -- is a registered stage, so a contributor replaces or inserts one
step without editing the others. The default lists reproduce the earlier monolithic functions
byte for byte. See ``docs/process/playbooks/replace-a-rig-stage.md`` and ADR-0052.

Stages see only the run context, never a board type: the correspondences in ``ctx.obs`` and
the 3-D point sets in ``ctx.objects`` can come from any detector.
"""

from __future__ import annotations

from .context import RunContext, SolveOptions
from .stage import (FunctionStage, Stage, as_stage, get, insert_after, insert_before, register,
                    registered, replace_stage, run_stages, swapped)
from . import solve as _solve  # noqa: F401  (registers the solve stages)
from . import checks as _checks  # noqa: F401  (registers the check stages)
from . import output as _output  # noqa: F401  (registers the output stages)
from .default import (default_check_stages, default_output_stages, default_scenario_stages,
                      default_solve_stages, solve_stage_names)

__all__ = ["FunctionStage", "RunContext", "SolveOptions", "Stage", "as_stage",
           "default_check_stages", "default_output_stages", "default_scenario_stages",
           "default_solve_stages", "get", "insert_after", "insert_before", "register",
           "registered", "replace_stage", "run_stages", "solve_stage_names", "swapped"]
