"""The default stage lists: today's rig run, in order.

The lists are built from the registry each time they are requested, so a stage replaced with
``register(name, replace=True)`` (or inside `ds_msp.rig.engine.stage.swapped`) is used by every
later run that takes the defaults.
"""

from __future__ import annotations

from typing import List

from .checks import CHECK_ORDER
from .context import SolveOptions
from .output import OUTPUT_ORDER
from .solve import SOLVE_ORDER
from .stage import Stage, get

_STRUCTURE_STAGE = {"rigid": "structure_boards", "bend": "structure_boards",
                    "free": "structure_free", "off": None}


def solve_stage_names(opts: SolveOptions) -> List[str]:
    """Names of the default solve stages for ``opts``: the structure stage follows
    ``opts.structure_mode`` and sits right before ``final_pose_recovery``."""
    names = list(SOLVE_ORDER)
    structure = _STRUCTURE_STAGE[opts.structure_mode]
    if structure is not None:
        names.insert(names.index("final_pose_recovery"), structure)
    return names


def default_solve_stages(opts: SolveOptions) -> List[Stage]:
    """The solve stages :func:`ds_msp.rig.calibrate.calibrate_rig` runs by default."""
    return [get(n) for n in solve_stage_names(opts)]


def default_check_stages(opts: SolveOptions) -> List[Stage]:
    """The checks :func:`ds_msp.rig.pipeline.calibrate_scenario` runs after the solve."""
    return [get(n) for n in CHECK_ORDER]


def default_output_stages(opts: SolveOptions) -> List[Stage]:
    """Acceptance record, decision and output files, after the checks."""
    return [get(n) for n in OUTPUT_ORDER]


def default_scenario_stages(opts: SolveOptions) -> List[Stage]:
    """Everything :func:`ds_msp.rig.pipeline.calibrate_scenario` runs by default: the
    front-end choice, the solve (one stage that calls :func:`~ds_msp.rig.calibrate.calibrate_rig`
    with ``default_solve_stages`` or the caller's ``solve_stages``), the checks and the outputs."""
    return ([get("choose_front_end"), get("solve")]
            + default_check_stages(opts) + default_output_stages(opts))
