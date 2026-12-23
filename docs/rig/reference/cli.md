---
description: "Look up ds-msp-calibrate-rig commands, flags, calibration and validation modes, and exit codes."
---

# CLI: `ds-msp-calibrate-rig`

Start a rig calibration from a configuration file or an MC-Calib scenario directory. For automated runs, use the [exit code](#exit-codes) to decide whether to continue and keep the report for the reasons.

<details class="field-guide" markdown="1">
<summary>Which recorded run should return a warning?</summary>

Remove 12 shared frames to see a connection with high uncertainty (exit 2). Remove all shared frames for `Cam_005` to see a disconnected camera (exit 3). The [weak links example](../tutorial/06-weak-links.md) reproduces both outcomes.

<div data-field="links"></div>

</details>

Choose the input that matches your data. For a first run, see the [terminal walkthrough](../tutorial/index.md).

| Input | Command form |
|---|---|
| Images or saved detections described by a [configuration file](config-keys.md) | `ds-msp-calibrate-rig --config calib_param.yml` |
| MC-Calib scenario directory | `ds-msp-calibrate-rig scenario` |

Four options finish without fitting cameras.

- `--init-config`, `--init-intrinsics` and `--init-accuracy-profile` write a template.
- `--evaluate DIR` prints the one-page evaluation of a saved result.

## Read the terminal output

The result appears first, followed by actions to take, accuracy checks, and each camera's
pose. The layout uses your terminal width. Narrow terminals show a block per camera
instead of a wide table. Saved files are listed separately, with one path per line.

Use `--quiet` to suppress progress. When you redirect output to a log, detection progress
keeps the first image, every 25th update, and the last image for each camera.
The final result still prints. For software that follows a run, use `--progress-file`
rather than parsing the human-readable output.

The saved `evaluation.txt` keeps its tabular layout. The terminal and saved evaluation
use the same result data; [exit codes](decision.md) retain their meaning.

<span id="-help"></span>

## Full command help

Run `ds-msp-calibrate-rig --help` for the options installed in your environment.

<details markdown="1">
<summary>Read the complete help transcript</summary>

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
                            [--pass-px PASS_PX] [--warn-px WARN_PX] [--again]
                            [--evaluate DIR] [--length-unit {m,cm,mm}]
                            [--bridge-graph {legacy,strict}]
                            [scenario]

Calibrate a camera rig from board photos or saved keypoints.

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
  --again               calibrate even when these photos were already
                        calibrated with these settings (the earlier result is
                        shown and nothing runs otherwise); save_path must
                        still be a folder without a result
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

Start: ds-msp-calibrate-rig --init-config calib_param.yml
Run:   ds-msp-calibrate-rig --config calib_param.yml
Read:  ds-msp-calibrate-rig --evaluate ./results
```

</div>

</details>

## Exit codes

The exit code is the [decision](decision.md) of the run (`decision.EXIT_CODE`), also when the
run was refused and wrote no results.

| Code | Meaning | Source |
|---|---|---|
| 0 | `PROCEED`: enabled checks passed (information-level notes allowed) | `decision.EXIT_CODE` |
| 2 | `PROCEED_WITH_CAUTION`: review the named weakness before use | `decision.EXIT_CODE` |
| 3 | `DO_NOT_USE`: at least one blocking reason | `decision.EXIT_CODE` |
| 1 | Error: command-line usage error, uncaught exception (bad config value, missing file, no board found, non-finite solve), a strict-bridge refusal, or an output folder that [already holds a result](output-files.md#a-folder-that-holds-a-result) | `cli._Parser`, `cli.main` |

An invocation without arguments prints a usage error and exits with code 1. This preserves code 2 for completed runs with a caution decision.

When the photos were [already calibrated](output-files.md#already-calibrated-photos) with the same settings and release, nothing runs and the exit code is the earlier result's decision.

<span id="other-behaviour"></span>

## Mode-specific options

| Flag | Effect | Source |
|---|---|---|
| `--set KEY=VALUE` | Overrides a config key for this run; recorded in the run manifest. | `cli._run_config` |
| `--quiet` | Config mode: same as `--set verbose=false`. Scenario mode: hides stage progress. | `cli._main` |
| `--no-webviewer` | Deprecated and ignored: the live 3D view was removed. Prints a `FutureWarning`; accepted for one release so existing scripts run. | `cli._main` |
| `--model`/`--models`/`--random` | Scenario mode only; with `--config` they are rejected (set `camera_models`). | `cli._main` |
| `--fix-intrinsics` | Scenario mode: needs `Results/calibrated_cameras_data.yml` in the scenario folder. Config mode: set `fix_intrinsic`. | `cli._main` |
| `--fix-intrinsics-cams CAMS` | Holds only these cameras' lenses (comma-separated camera names or numbers from 0) and estimates the rest. Scenario mode: the held lenses come from `Results/calibrated_cameras_data.yml`. Config mode: sets `fix_intrinsic_per_camera`. Cannot be combined with `--fix-intrinsics`. | `cli._main` |
| `--save-dir` | Scenario mode output folder, default `<scenario>/Results_dsmsp`. Config mode uses `save_path`. | `cli._main` |
| `--pass-px`, `--warn-px` | Median reprojection bars (defaults 1.0 and 3.0 px). `camera_fit_weak` fires above `--pass-px`, `camera_fit_bad` above `--warn-px`. | `report.DEFAULT_PASS_PX`, `decision.decide` |
| `--evaluate DIR` | Prints the [one-page evaluation](output-files.md#the-one-page-evaluation) of a saved results folder and exits with that result's [decision](decision.md) exit code (0, 2 or 3). Runs no calibration; reads `calibration_report.json` in `DIR`. | `cli._main`, `evaluation.evaluate_result_dir` |
| `--length-unit {m,cm,mm}` | The unit `square_size` is written in, so the evaluation shows millimetres. Same as the config key [`length_unit`](config-keys.md#boards); with `--evaluate` it overrides the unit stored in the result. | `cli._main`, `evaluation.render_evaluation` |
| `--again` | Config mode: calibrates even when the photos were [already calibrated](output-files.md#already-calibrated-photos) with these settings. `save_path` must still hold no result. | `cli._run_config` |
| `--bridge-graph strict` | Refuses unsupported or weak camera-group bridges; needs a new output folder (`ap.error` otherwise). | `cli._main` |
| `--studio` | After the run, serves the result in Studio until Ctrl+C; skipped for a refused scenario run. | `cli._open_studio` |

## Progress file

`--progress-file PATH` (with `--config`) writes the run's progress to `PATH` as JSON lines. Each line has two fixed fields:

- `t`: seconds since the file was opened.
- `event`: the event name (`ds_msp.rig.progress.ProgressLog`).

The other fields depend on `event`. RMS is root-mean-square pixel error; `cost` is the solver’s objective value and is not a physical accuracy measurement:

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

## Resolve rig command errors { #common-errors }

| Message or symptom | Cause and fix |
|---|---|
| `config has neither keypoints_path nor root_path` | Both are `"None"`; set one. |
| A camera is missing from the output | Its folder `<cam_prefix><camera + 1, 3 digits>` was not found, or it has no images. |
| `photos cannot be matched across cameras` | The file names do not show which photos belong together; the message names the files. Rename them, keep one kind of photo per folder, or set `frame_pattern` ([Config keys](config-keys.md#image-folders-and-file-names)). |
| `fix_intrinsic=true` with a missing or different model | [Initial intrinsics](config-keys.md#initial-intrinsics). |
| Large reprojection error on a wide lens | Read the per-camera table in the report, then try another `camera_models` entry for that camera on the same detections ([Reusing detections](config-keys.md#reusing-detections)). |
| No overlay images | Set `save_detection` / `save_reprojection` and keep `root_path` on the images. |
| `--studio needs the ui extra` | `pip install "ds-msp[ui]"`; the calibration already finished and was saved. |
| Wrong metric scale | `square_size` must be the measured square size. |
