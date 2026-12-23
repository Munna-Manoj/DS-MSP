# ADR-0052: The rig run is a list of named stages a contributor can replace

- **Status:** Accepted
- **Date:** 2026-12-24
- **Requirements:** NFR-ARCH-004
- **Component:** ARC-RIG

## Context

`calibrate_rig` (front end, extrinsic initialisation, target merge, pose averaging and seven
bundle-adjustment passes) and `calibrate_scenario` (about twenty checks, the acceptance record,
the decision and the output) were two long functions. Each step read local variables of the
steps before it. A contributor who wanted another solver for one pass, another check or an
extra step had to edit the function in the middle, and could not do so without reading all of
it.

The back end must also stay the same when the 2-D/3-D correspondences come from something
other than a printed board. The steps after the front end use only correspondences, point
sets and camera models, but nothing in the code said so.

## Decision

1. Each step of the two functions is a private function of one run context, called in the
   original order, with the same floating-point work, random numbers, warnings and in-place
   changes to the caller's observations. The functions stay in `rig/calibrate.py` (solve) and
   `rig/pipeline.py` (checks and output).
2. A package `ds_msp/rig/engine/` runs them:
   - `context.py`: a frozen `SolveOptions` (held lenses, noise bound, structure mode, gates,
     limits, output folder) and a mutable `RunContext` (inputs, solve state, BA log, check
     results, the result dictionary, refusals, and `extras` for a contributor's stage).
   - `stage.py`: the `Stage` protocol (`name`, `run(ctx)`), a registry (`register`, `get`,
     `swapped`), list helpers (`replace_stage`, `insert_after`, `insert_before`) and
     `run_stages`.
   - `solve.py`, `checks.py`, `output.py`: register one stage per step. Every BA pass is one
     stage and one `bundle.refine` call. The pose-recovery and outlier-rejection repairs and
     the BA pass that follows each are separate stages.
   - `default.py`: the default lists, built from the registry when requested; the target
     refinement stage is chosen by `structure_mode`.
3. `calibrate_rig` and `calibrate_scenario` keep their signatures and return values and gain
   a keyword `stages`, the list to run; `calibrate_scenario` also takes `solve_stages`. Its
   `solve` stage still calls `calibrate_rig`, which runs the solve list in its own context, so
   code that replaces `pipeline.calibrate_rig` keeps working. Replacing a registry entry
   changes every later run that takes the defaults.
4. The solver internals are not stages: the problem builders, the shared Jacobian blocks, the
   Schur and Levenberg-Marquardt loops, the GNC loops and the shared-covariance loop. The
   smallest replaceable unit is one `refine` call.
5. Nothing in the stage API or the context names a board type. `obs` and `objects` are the
   correspondences and point sets; a stage that produces them another way runs before
   `index_observations`.
6. An import-linter contract keeps the solver modules (`bundle`, `audit`, `pose_init`,
   `lens_check`, `validate` and the other modules the stages call) from importing
   `ds_msp.rig.engine`; only `calibrate`, `pipeline` and the engine itself import it.
7. A warning that pointed at the caller of an entry point still does: `caller_stacklevel` finds
   the entry point on the stack. Gate warnings point at the check step in `rig/pipeline.py`.

## Consequences

The refactor was checked against the tree before it on 24 synthetic runs: three- and
two-camera RadTan and Kannala-Brandt rigs and a one-camera rig, every lens free, held, or a
partial held set, rigid, bend, free and off target refinement, the multi-object merge of two
never co-observed boards, a strict bridge that refuses, outlier rejection, lens
cross-validation, a second capture (`validate_with`), a refusal that writes
`calibration_refused.json`, saved outputs, every gate off, and two invalid arguments. Compared
were the intrinsics, extrinsics, object poses and points, the initial residual and Jacobian,
the parameter labels, the acceptance record, the decision, the covariance, the solver report,
the audit, the uncertainty, the full report text, the written files, the warnings (category,
text and file they point to), the printed progress, the progress-callback labels and values,
and the caller's observations after the run. All were identical:
3,950 arrays by `np.array_equal`, 38 large arrays (initial Jacobians and residuals) by the
SHA-256 of their bytes, and every record, text and file by exact equality, with one BLAS
thread. A caller sees the new keyword arguments, and gate warnings that pointed at a line of
`calibrate_scenario` now point at a line of the check step, in the same module.

A replaced stage is the contributor's responsibility: a BA stage that does not log its solve
leaves the previous pass as the one the checks judge, and `solver_report` must stay last in a
solve list. The re-solves inside the lens cross-validation and the fixed-lens consistency check
call `bundle.refine` directly and do not use the stage list. A correspondence interface for
data without printed targets is planned and not part of this decision.
