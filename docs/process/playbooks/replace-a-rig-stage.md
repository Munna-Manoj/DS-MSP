# Playbook — Replace or add a step of the rig calibration `[PBK]`

> How to change one step of a rig calibration (a bundle-adjustment pass, the front end, a
> check, an output) without editing the rest. The rig run is a list of named stages in
> `ds_msp/rig/engine/` ([ADR-0052](../architecture/decisions/ADR-0052-rig-run-as-replaceable-stages.md));
> `calibrate_rig` and `calibrate_scenario` run the default list. Area: **RIG** (ARC-RIG),
> requirement NFR-ARCH-004.

For a new configuration key, an intrinsics rule or a new output file, also follow
[extend-the-rig-pipeline](extend-the-rig-pipeline.md).

## How a run is put together

A **stage** is an object with a `name` and a `run(ctx)` method, or a plain function
`fn(ctx) -> None`. Every stage reads and updates one `RunContext` (`ds_msp/rig/engine/context.py`):

| Field | What it holds |
|---|---|
| `ctx.opts` | `SolveOptions`, frozen: the held lenses, noise bound, structure mode, every gate and limit, the output folder |
| `ctx.obs`, `ctx.objects`, `ctx.img_size` | The 2-D/3-D correspondences, the 3-D point sets they index, the image size per camera |
| `ctx.front_end`, `ctx.on_iter` | The per-camera lens front end and the progress callback |
| `ctx.cameras`, `ctx.groups`, `ctx.extr`, `ctx.rig` | The solve state; every BA stage replaces `ctx.rig` |
| `ctx.ba_log` | One solve record per BA pass; becomes `rig.solver_report["stages"]` |
| `ctx.records`, `ctx.refusals` | The dictionary `calibrate_scenario` returns, and the messages of gates set to refuse |
| `ctx.extras` | Free space for data your stage passes to a later stage |

No field is specific to printed boards. A stage that builds correspondences another way fills
`ctx.obs` and `ctx.objects` and runs before `index_observations`.

The default lists, in order (`ds_msp/rig/engine/default.py`):

| List | Stages |
|---|---|
| Solve (`default_solve_stages`) | `index_observations`, `front_end`, `extrinsic_init`, `merge_objects`, `pose_init`, `ba_object_poses`, `ba_group_extrinsics`, `ba_global_joint`, `pose_recovery`, `ba_after_pose_recovery`, `outlier_rejection`, `ba_after_outlier_rejection`, `structure_boards` or `structure_free` (by `structure_mode`; none for `off`), `final_pose_recovery`, `ba_final`, `solver_report` |
| Scenario (`default_scenario_stages`) | `choose_front_end`, `solve` (runs `calibrate_rig` with the solve list), then the checks and the output |
| Checks (`default_check_stages`) | `solver_acceptance`, `coverage`, `metrics`, `covariance`, `certify`, `audit`, `shared_covariance`, `lens`, `diagnostics`, `crossval`, `uncertainty`, `lens_consistency`, `second_session` |
| Output (`default_output_stages`) | `acceptance`, `decide`, `write` |

`calibrate_rig` runs the solve list. `calibrate_scenario` runs the scenario list; its `solve`
stage calls `calibrate_rig`, which runs the solve list in a context of its own and returns the
rig the checks read. Each BA pass is one stage and one
`bundle.refine` call; the free target refinement alternates structure and polish inside its
one stage. The solver internals (`build_problem`, `schur_lm`, the GNC loops) are not stages.

## Replace a step for one call

Build the default list, replace the stage by name and pass the list. This BA pass uses a
Huber kernel instead of Cauchy with graduated non-convexity for stage (c):

```python
from ds_msp.rig import bundle
from ds_msp.rig.calibrate import calibrate_rig
from ds_msp.rig.engine import SolveOptions, default_solve_stages, replace_stage


def huber_joint(ctx):
    n0 = len(ctx.ba_log)
    ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=ctx.opts.fix_intrinsics,
                            robust_kernel="huber", robust_scale="auto",
                            on_iter=ctx.on_iter, log=ctx.ba_log)
    ctx.label_since("c_huber_joint", n0)


stages = replace_stage(default_solve_stages(SolveOptions()), "ba_global_joint", huber_joint)
rig = calibrate_rig(obj, object_obs, img_size, stages=stages)
```

The returned `rig.solver_report["stages"]` then lists `c_huber_joint` where it listed
`c_global_joint`. Pass `log=ctx.ba_log` and call `ctx.label_since`, so the solver acceptance
check, the final estimator and the covariance read your pass like any other. A solve that
does not log a record leaves the previous pass as the one the checks judge.

For `calibrate_scenario`, pass the same solve list as `solve_stages=`. To change a check or an
output, start from `default_scenario_stages(SolveOptions())` and pass `stages=`. The options the
scenario entry builds are not visible before the call; for `default_solve_stages` pass a
`SolveOptions` with the run's `structure_mode`, the only field that changes a default list.

## Add a step

`insert_after` and `insert_before` place a new stage next to a named one:

```python
from ds_msp.rig.engine import FunctionStage, insert_after


def record_rms(ctx):
    ctx.extras["rms_after_final_ba"] = bundle.reprojection_rms(ctx.rig, ctx.obs)


stages = insert_after(default_solve_stages(SolveOptions()), "ba_final",
                      FunctionStage("record_rms", record_rms))
```

Keep `solver_report` last in a solve list: it writes `rig.solver_report` from the BA log.

## Replace a step everywhere

A registered stage is looked up each time a default list is built, so replacing the
registry entry changes every later `calibrate_rig` and `calibrate_scenario` run that takes the
defaults, including the second-capture solve of `validate_with`. The re-solves inside the
lens cross-validation (`lens_check.crossval_lens`) and the fixed-lens consistency check
(`validate.lens_consistency`) call `bundle.refine` directly and do not use stages.

```python
from ds_msp.rig.engine import register, swapped

with swapped("ba_global_joint", huber_joint):       # restored when the block ends
    res = calibrate_scenario(scn, "kb")

register("ba_global_joint", replace=True)(huber_joint)   # until the process ends
```

Registering a name that exists without `replace=True` raises `ValueError`, so a typo cannot
silently add an unused stage.

## Rules for a stage

1. Read options from `ctx.opts`; never change them.
2. Write results to the context fields the later stages read (the table above), or to
   `ctx.extras` for your own data.
3. A gate that refuses appends its message to `ctx.refusals`; the `write` stage then writes
   only `calibration_refused.json` and raises `CalibrationRefused`. A gate that warns calls
   `warnings.warn`.
4. Keep the stage deterministic: no unseeded random numbers.

## Verify

1. Add a test next to `tests/rig/test_engine.py` that runs your list on a synthetic rig from
   `tests/rig/_synth.py`, marked `@pytest.mark.req("NFR-ARCH-004")` or with the requirement
   your change implements.
2. A change to a default stage must leave the default run unchanged unless that is its purpose:
   compare intrinsics, extrinsics, object poses, the acceptance record and the decision before
   and after with `np.array_equal` and exact JSON equality.
3. Run the gates in [extend-the-rig-pipeline](extend-the-rig-pipeline.md) step 7.

## Checklist

- [ ] stage reads `ctx.opts`, writes context fields or `ctx.extras`
- [ ] a BA stage logs to `ctx.ba_log` and labels its records
- [ ] `solver_report` still last in a solve list
- [ ] test with `@pytest.mark.req(...)`; default run unchanged where intended
- [ ] DoD + `check_traceability --check` + tree-hygiene green
