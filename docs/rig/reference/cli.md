---
description: "Look up ds-msp-calibrate-rig commands, flags, calibration and validation modes, and exit codes."
---

# CLI: `ds-msp-calibrate-rig`

Console command registered by the package (`ds_msp.rig.cli:main`). It has two modes:

- A config file: `--config calib_param.yml` (see [Config keys](config-keys.md)).
- A scenario folder: the positional `scenario`.

Four flags do something else and exit:

- `--init-config`, `--init-intrinsics` and `--init-accuracy-profile` write a template.
- `--evaluate DIR` prints the one-page evaluation of a saved result.

## `--help`

The full help text, at 80 columns:

<div class="termy">

```console
$ ds-msp-calibrate-rig --help
usage: ds-msp-calibrate-rig [-h] [--config CONFIG] [--init-config PATH]
                            [--init-intrinsics PATH]
                            [--init-accuracy-profile PATH] [--set KEY=VALUE]
                            [--model MODEL | --models MODELS | --random {pinhole,fisheye}]
                            [--seed SEED] [--fix-intrinsics]
                            [--save-dir SAVE_DIR] [--save-reprojection]
                            [--accuracy-profile PATH] [--quiet]
                            [--no-webviewer] [--progress-file PATH] [--studio]
                            [--studio-port PORT] [--report PATH]
                            [--pass-px PASS_PX] [--warn-px WARN_PX]
                            [--evaluate DIR] [--length-unit {m,cm,mm}]
                            [--bridge-graph {legacy,strict}]
                            [scenario]

Calibrate a multi-camera rig on an MC-Calib dataset and write MC-Calib-format output.

The DS-MSP analogue of MC-Calib's ``apps/calibrate``: pick a camera model per camera (like
the config's ``camera_models`` / ``distortion_per_camera``), optimize intrinsics+extrinsics or
extrinsics-only (``--fix-intrinsics``), and save ``calibrated_cameras_data.yml`` +
``calibrated_objects_data.yml`` + ``calibrated_objects_pose_data.yml`` in MC-Calib's exact
schema. Reuses MC-Calib's detected keypoints (identical 2D inputs) so the rig *math* is what
is exercised.

This is the real CLI logic behind two entry points:

* ``pip install ds-msp`` gives you the ``ds-msp-calibrate-rig`` console command directly
  (a ``[project.scripts]`` entry point registered in ``pyproject.toml``, ``main`` below).
* A git-clone checkout can still run ``python scripts/calibrate_rig.py ...`` -- that file is
  now a thin wrapper delegating here, kept for repo-root convenience.

Only ``ds_msp*`` ships in the wheel (``scripts/`` does not), so this had to live inside the
package for pip-only users to have a CLI at all -- ``--init-config``/``--init-intrinsics``
below resolve their templates via :mod:`importlib.resources` against ``ds_msp.rig.configs``
(shipped as package data) rather than a path relative to this file's location on disk, so it
works identically whether installed from a wheel, an sdist, or an editable checkout.

Examples
--------
  # one model for all cameras
  ds-msp-calibrate-rig ../MC-Calib/Blender_Images/Scenario_1 --model ds

  # a different model per camera (camera 0 -> radtan, 1 -> double_sphere, 2 -> ucm, ...)
  ds-msp-calibrate-rig <scn> --models radtan,double_sphere,ucm

  # random valid model per camera (pinhole pool); extrinsics + intrinsics
  ds-msp-calibrate-rig <scn> --random pinhole --seed 0

  # MC-Calib style: drive everything from one config file (raw images or keypoints)
  ds-msp-calibrate-rig --init-config calib_param.yml   # write a starter config
  ds-msp-calibrate-rig --config calib_param.yml
  ds-msp-calibrate-rig --config calib_param.yml --set root_path=/abs/Images --set save_path=/abs/out

positional arguments:
  scenario              path to a Blender_Images/Scenario_* directory

options:
  -h, --help            show this help message and exit
  --config CONFIG       MC-Calib calib_param.yml — drive the whole run from it
  --init-config PATH    write a base MC-Calib-compatible calib_param.yml
                        template to PATH and exit
  --init-intrinsics PATH
                        write a camera_intrinsics.yml template (all models
                        documented) to PATH and exit
  --init-accuracy-profile PATH
                        write a task-space accuracy profile JSON template to
                        PATH and exit
  --set KEY=VALUE       override a config value (repeatable), e.g. --set
                        save_path=/abs/out
  --model MODEL         one model for all cameras (default radtan; scenario
                        runs only -- with --config set camera_models in the
                        file or with --set)
  --models MODELS       comma-separated model per camera (cam 0,1,2,...)
  --random {pinhole,fisheye}
                        assign a random valid model per camera
  --seed SEED           RNG seed for --random
  --fix-intrinsics      hold native intrinsics from
                        Results/calibrated_cameras_data.yml; model selection
                        flags apply only when intrinsics are optimized
  --save-dir SAVE_DIR   output dir (default <scenario>/Results_dsmsp)
  --save-reprojection   also write MC-Calib-style reprojection overlay images
                        (needs Images/)
  --accuracy-profile PATH
                        JSON operating-volume ROI, units, required camera
                        pairs, and limits
  --quiet               suppress live per-stage progress (only the final
                        report prints)
  --no-webviewer        deprecated and ignored: the live 3D view was removed
  --progress-file PATH  with --config: also write progress as JSON lines to
                        PATH (stages, detection counts, solver iterations),
                        for programs that follow a run
  --studio              when the calibration is done, open its result in DS-
                        MSP Studio and keep serving it until Ctrl+C (needs the
                        ui extra)
  --studio-port PORT    port for --studio (default 8765; the next free one if
                        taken)
  --report PATH         path for the self-contained interactive HTML report
                        (default <save-dir>/report.html; --report='' disables
                        it)
  --pass-px PASS_PX     median-px bar for a PASS verdict (default 1.0)
  --warn-px WARN_PX     median-px bar for a WARN (above this is FAIL) (default
                        3.0)
  --evaluate DIR        print the one-page evaluation of a saved result folder
                        and exit with its decision's exit code (no calibration
                        is run)
  --length-unit {m,cm,mm}
                        unit of square_size, so the evaluation shows
                        millimetres (config: length_unit)
  --bridge-graph {legacy,strict}
                        rigid camera-group bridge mode; strict refuses
                        unsupported or weak bridges and requires a new output
                        directory (default: legacy)
```

</div>

## Exit codes

The exit code is the [decision](decision.md) of the run (`decision.EXIT_CODE`), also when the
run was refused and wrote no results.

| Code | Meaning | Source |
|---|---|---|
| 0 | `PROCEED`: every check passed (information-level notes allowed) | `decision.EXIT_CODE` |
| 2 | `PROCEED_WITH_CAUTION`: usable, a named quantity is weaker than its limit | `decision.EXIT_CODE` |
| 3 | `DO_NOT_USE`: at least one blocking reason | `decision.EXIT_CODE` |
| 1 | Error: command-line usage error, uncaught exception (bad config value, missing file, no board found, non-finite solve), or a strict-bridge refusal | `cli._Parser`, `cli.main` |

Usage errors exit 1, not Python's `argparse` default of 2, so 2 always means
`PROCEED_WITH_CAUTION` (`cli._Parser.error`). Measured: running with no arguments prints
`error: ...` and exits 1 with no calibration run.

## Other behaviour

| Flag | Effect | Source |
|---|---|---|
| `--set KEY=VALUE` | Overrides a config key for this run; recorded in the run manifest. | `cli._run_config` |
| `--quiet` | Config mode: same as `--set verbose=false`. Scenario mode: hides stage progress. | `cli._main` |
| `--no-webviewer` | Deprecated and ignored: the live 3D view was removed. Prints a `FutureWarning`; accepted for one release so existing scripts run. | `cli._main` |
| `--model`/`--models`/`--random` | Scenario mode only; with `--config` they are rejected (set `camera_models`). | `cli._main` |
| `--fix-intrinsics` | Scenario mode: needs `Results/calibrated_cameras_data.yml` in the scenario folder. Config mode: set `fix_intrinsic`. | `cli._main` |
| `--save-dir` | Scenario mode output folder, default `<scenario>/Results_dsmsp`. Config mode uses `save_path`. | `cli._main` |
| `--pass-px`, `--warn-px` | Median reprojection bars (defaults 1.0 and 3.0 px). `camera_fit_weak` fires above `--pass-px`, `camera_fit_bad` above `--warn-px`. | `report.DEFAULT_PASS_PX`, `decision.decide` |
| `--evaluate DIR` | Prints the [one-page evaluation](output-files.md#the-one-page-evaluation) of a saved results folder and exits with that result's [decision](decision.md) exit code (0, 2 or 3). Runs no calibration; reads `calibration_report.json` in `DIR`. | `cli._main`, `evaluation.evaluate_result_dir` |
| `--length-unit {m,cm,mm}` | The unit `square_size` is written in, so the evaluation shows millimetres. Same as the config key [`length_unit`](config-keys.md#boards); with `--evaluate` it overrides the unit stored in the result. | `cli._main`, `evaluation.render_evaluation` |
| `--bridge-graph strict` | Refuses unsupported or weak camera-group bridges; needs a new output folder (`ap.error` otherwise). | `cli._main` |
| `--studio` | After the run, serves the result in Studio until Ctrl+C; skipped for a refused scenario run. | `cli._open_studio` |

## Progress file

`--progress-file PATH` (with `--config`) writes the run's progress to `PATH` as JSON lines. Each line has two fixed fields:

- `t`: seconds since the file was opened.
- `event`: the event name (`ds_msp.rig.progress.ProgressLog`).

The other fields depend on `event`:

| `event` | Other fields |
|---|---|
| `start` | none |
| `detect` | `cameras`: camera id -> `[images done, images]` |
| `scene` | `cameras`, `observations`: counts once detection is finished |
| `stage` | `name`, `index` (1 for the first stage) |
| `iter` | `it`, `max_iter`, `rms` (px), `cost` |
| `save` | `cameras`, as for `detect` |
| `done` | `rms` (px, the worst camera's) |

`detect`, `iter` and `save` lines are throttled. The log only listens: results are the same with
or without it.

## Common errors

| Message or symptom | Cause and fix |
|---|---|
| `config has neither keypoints_path nor root_path` | Both are `"None"`; set one. |
| A camera is missing from the output | Its folder `<cam_prefix><camera + 1, 3 digits>` was not found, or it has no images. |
| `no frame index is shared between any two cameras` | File names do not carry a common frame number; rename or set `frame_pattern` ([Config keys](config-keys.md#image-folders-and-file-names)). |
| `fix_intrinsic=true` with a missing or different model | [Initial intrinsics](config-keys.md#initial-intrinsics). |
| Large reprojection error on a wide lens | Read the per-camera table in the report, then try another `camera_models` entry for that camera on the same detections ([Reusing detections](config-keys.md#reusing-detections)). |
| No overlay images | Set `save_detection` / `save_reprojection` and keep `root_path` on the images. |
| `--studio needs the ui extra` | `pip install "ds-msp[ui]"`; the calibration already finished and was saved. |
| Wrong metric scale | `square_size` must be the measured square size. |
