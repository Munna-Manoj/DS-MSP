---
description: "Locate rig calibration output files and understand the result, diagnostic, lens, and pose data each contains."
---

# Output files

Start with the report of the run. A folder holds one result only: a run never writes into a folder that already holds one ([A folder that holds a result](#a-folder-that-holds-a-result)). If a check refused the calibration, the folder holds only the [refusal records](#refused-run).

| Run type | Where to look |
|---|---|
| Configuration file | Directory set by `save_path` |
| Scenario directory | Directory set by `--save-dir`, defaulting to `<scenario>/Results_dsmsp` |

In the filenames below, `<prefix>` stands for the camera folder prefix, which defaults to `Cam_`.

The following folder listing records the 5-camera run of the [tutorial](../tutorial/04-full-rig.md):

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --quiet > rig.log
$ ls out
calibrated_cameras_data.yml
calibrated_objects_data.yml
calibrated_objects_pose_data.yml
calibration_acceptance.json
calibration_manifest.json
calibration_report.json
calibration_report.txt
detected_keypoints_data.yml
diagnostics
evaluation.txt
intrinsics
lensinfo
report.html
reprojection_error_data.yml
```

</div>

Start with three files:

- `calibration_report.txt`, the decision and the tables ([read it](../tutorial/05-read-report.md)).
- `calibrated_cameras_data.yml`, the lenses and the poses ([load a camera](../tutorial/08-export.md)).
- `report.html`, the same result as an interactive page that opens in any browser.

The file reference below distinguishes core outputs from optional exports and diagnostics. Source names identify the implementation for developers investigating a file.

## Accepted run

An accepted run writes the following calibration and diagnostic files. Inspect the acceptance report before using its exports.

### `capture_key.json`

The key this result is recorded under in the [ledger](#already-calibrated-photos), with its decision, exit code and time. Delete it and the result is no longer found as *already calibrated*.

**Written when:** `save_path` set and the ledger on. **Source:** `io.results_ledger.record`.

### `calibrated_cameras_data.yml`

Per camera `camera_<i>`: `camera_name` (the user's name for the camera), `camera_matrix`, `distortion_vector`, `camera_model`, `camera_group`, `img_width`, `img_height`, `camera_pose_matrix` (camera -> reference, [Pose convention](pose-convention.md)); top-level `nb_camera`. Name set by `camera_params_file_name`.

**Written when:** always. **Source:** `io.mccalib.save_mccalib_cameras`.

### `calibrated_objects_pose_data.yml`

Pose of the target in each frame.

**Written when:** always. **Source:** `io.mccalib.save_mccalib_object_poses`.

### `calibrated_objects_data.yml`

3D target points (after structure refinement).

**Written when:** always. **Source:** `io.mccalib.save_mccalib_objects`.

### `reprojection_error_data.yml`

Per-observation reprojection errors.

**Written when:** always. **Source:** `io.mccalib.save_mccalib_reprojection_error`.

### `detected_keypoints_data.yml`

The detected corners used.

**Written when:** always. **Source:** `io.mccalib.save_mccalib_detected_keypoints`.

### `lensinfo/<prefix><cam:03d>.dsl`, `.png`

Per-camera lens record for `ds-msp convert --lensinfo`; camera index counted from 0 (`Cam_000`). A camera whose boards do not lie on one planar lattice is skipped with a warning.

**Written when:** `write_lensinfo` (default true). **Source:** `rig.lensinfo_export.write_rig_lensinfo`.

### `diagnostics/residuals.npz`

Per-corner residual table.

**Written when:** always. **Source:** `rig.diagnostics.write_diagnostics`.

### `diagnostics/lens_sigma.npz`

Per-camera lens 1-sigma grids (`cam<id>_<field>`).

**Written when:** lens check ran (intrinsics free, `lens_gate` not `off`). **Source:** `rig.diagnostics.write_diagnostics`.

### `calibration_acceptance.json`

The full decision record: every check's result. Top-level keys: `accuracy_status`, `accuracy_gate`, `observability_gate`, `fit_scope`, `structure_mode`, `structure_refined`, `structure_prior_sigma`, `accuracy_evaluation_status`, `limit_checks`, `accuracy_profile`, `profile`, `uncertainty_gate`, `extrinsic_uncertainty`, `convergence_gate`, `solver`, `coverage_gate`, `min_camera_coverage`, `coverage_band_px`, `coverage`, `outlier_gate_px`, `rejected_observations`, `excluded_views`, `config_warnings`, `observability`, `lens_gate`, `lens`, `crossval_gate`, `crossval`, `diagnostics`, `lens_consistency`, `validation`, `refusals`, `decision`.

**Written when:** always. **Source:** `pipeline.calibrate_scenario`.

### `calibration_report.txt`, `calibration_report.json`

The full report (no colour) and the same data as JSON. Top-level keys: `report`, `scenario`, `decision`, `validation`, `lens_consistency`, `fit`, `verdict`, `capture`, `models`, `per_camera_errors_px`, `overall_errors_px`, `gross_outlier_px`, `intrinsics`, `extrinsics`, `covariance`, `metrics`, `audit`, `lens`, `crossval`, `certificate`, `provenance`, `detector`, `output_files`.

**Written when:** CLI. **Source:** `report.write_report_files`.

### `evaluation.txt`

The [one-page evaluation](#the-one-page-evaluation), no colour. The terminal adapts this evaluation to its width, showing next actions before camera details; `calibration_report.txt` keeps the full report.

**Written when:** CLI, accepted run. **Source:** `evaluation.render_evaluation`.

### `calibration_manifest.json`

Run manifest: configuration and its SHA-256, inputs, invocation (replay command), environment, software, output hashes, `run_id`.

**Written when:** CLI. **Source:** `provenance.write_manifest`.

### `report.html`

Self-contained interactive report.

**Written when:** CLI, unless `--report ""`. **Source:** `report.write_html_report`.

### `intrinsics/<prefix><i+1:03d>.intrinsics.json`

One record per camera: lens, that camera's reprojection statistics, lens checks (`heldout`), board and detector settings, SHA-256 of its images. Camera index counted from 1.

**Written when:** *config* run. **Source:** `calib_param.write_intrinsics_records`.

### `ldc/camera_<i>_ldc.json`, `camera_<i>_ldc_mesh.bin`

TI LDC mesh and its record per camera.

**Written when:** `export_ldc: true`. **Source:** `exports.write_exports`.

### `isaac_lut/camera_<i>_isaac_lut.json`, `_camera.usda`, `_ray_enter_direction.exr`, `_ray_exit_position.exr`

Isaac Sim lens LUT per camera.

**Written when:** `export_isaac_lut: true`. **Source:** `exports.write_exports`.

### `exports.json`

Summary of both exports, including per-camera failures.

**Written when:** either export on. **Source:** `exports.write_exports`.

### `Reprojection/<cam:03d>/<frame:06d>.<ext>`, `Detection/...`

Overlay images of reprojected / detected corners.

**Written when:** `save_reprojection` (config) or `--save-reprojection` (scenario), with images available. **Source:** `io.mccalib.save_reprojection_images`, `save_detection_images`.

### `validation/`

A complete results folder of the second capture, solved with this run's lenses fixed.

**Written when:** `validate_config` set. **Source:** `calib_param._validate_on_second_session`.

`--progress-file PATH` writes JSON-lines progress to the path you give (not into the results
folder unless you choose so).

## Refused run

When a [gate](gates-profiles.md) configured to refuse a failed check stops the run, the solver raises a refusal exception. Look for the following records.

| File | Contents |
|---|---|
| `calibration_refused.json` | The same record as `calibration_acceptance.json`, including `refusals` (the gate messages) and `decision`. |
| `calibration_refused_report.txt`, `calibration_refused_report.json` | The report, under a different name. |
| `calibration_refused_manifest.json` | The manifest of the refused run. |

Nothing else is created. The folder now holds a result, so the next run needs another folder.

Two failures stop earlier, write nothing, and exit 1 with an error:

- A non-finite cost in the solve (`pipeline._gate_solver`).
- The refusals of `--bridge-graph strict` (`pipeline.calibrate_scenario`).

## A folder that holds a result

A result is never replaced. Before any work, the run checks its output folder. If the folder already holds a result, the run writes nothing and exits 1. Here the settings file of a Studio result is run as it is, so its `save_path` is that result's folder:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config rig_demo/calib_param.yml
DS-MSP | Rig calibration
  Configuration: rig_demo/calib_param.yml
ERROR: /tmp/calibration/rig_demo already holds a result (calibrated_cameras_data.yml, calibration_report.json, calibration_manifest.json) and a result is never replaced: choose a new output folder, for example /tmp/calibration/rig_demo-2
```

</div>

A folder holds a result when it contains any of `calibrated_cameras_data.yml`, `calibration_report.json`, `calibration_refused.json`, `calibration_manifest.json`, `calibration_acceptance.json` or `capture_key.json`. A folder with only inputs is still free, for example a `calib_param.yml`, linked photos or copied detections. The suggested folder is the first `<folder>-2`, `-3` and so on that holds no result.

The same rule holds for `ds-msp-calibrate` (one camera: `camchain.yaml`, `intrinsics.json`, `lensinfo.dsl`), for Studio, which always makes a new folder, and for the [assistant tools](../../how-to/use_with_coding_assistants.md), which take a new or empty folder only. The Python function `calibrate_from_config` raises `ds_msp.io.results_ledger.ResultExists`.

**Source:** `io.results_ledger.check_free`.

## Already calibrated photos {#already-calibrated-photos}

Each finished run that saved a result is recorded in a ledger. The ledger lists the photos by file name and content, the settings, and the DS-MSP release. When the same photos are calibrated again with the same settings and release, DS-MSP shows the earlier result and runs nothing. This holds when the photos were copied to another folder under the same names. Here the terminal run of the [Studio rig guide](../../studio-tutorial/04-rig.md) saved its result in `rig_cli`; the same command with another folder runs nothing:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config rig_demo/calib_param.yml --set save_path=/tmp/calibration/rig_cli_2/
DS-MSP | Rig calibration
  Configuration: rig_demo/calib_param.yml
Already calibrated: these photos, with these settings and this release, were calibrated on 2026-12-23 04:29 UTC.
  Result:   /tmp/calibration/rig_cli
  Decision: PROCEED
Nothing was run. To calibrate them again, run with --again and a new save_path.
  Read it: ds-msp-calibrate-rig --evaluate "/tmp/calibration/rig_cli"
```

</div>

The exit code is the earlier result's decision: here 0, as the run itself gives. A script reads it as it reads a run.

| Question | Answer |
|---|---|
| What makes runs the same | Each camera's photos, matched by file name and content; every setting, with each input file (keypoints, starting lenses, accuracy profile, second-capture settings) matched by content; the verdict bars and bridge mode; the DS-MSP release. The photo folder, the output folder and printing options do not count. |
| What does not match | A changed or renamed photo, another lens model or any other setting, another release. |
| When it is not shown | The earlier folder was deleted or moved, or its `capture_key.json` no longer holds the key. |
| Calibrate anyway | `--again`, with a folder that holds no result. Studio offers **Calibrate again**; the assistant tools take `again`. A replay (`tools/replay_rig_manifest.py`, Studio's **Repeat exactly**) passes it. |
| Where | `ds-msp/ledger` in the user's data folder: `$XDG_DATA_HOME` (else `~/.local/share`), `~/Library/Application Support` on macOS, `%LOCALAPPDATA%` on Windows. One small JSON file per key, never in a photo folder. |
| Move it | Set `DS_MSP_LEDGER` to another folder. |
| Turn it off | Set `DS_MSP_LEDGER=off`. Runs are then neither looked up nor recorded; a folder that holds a result is still refused. |

Only runs of `ds-msp-calibrate-rig --config`, `ds-msp-calibrate`, Studio and the assistant tools are recorded. Scenario-folder runs and the Python functions are not.

**Source:** `io.results_ledger`, `rig.results_key.rig_key`.

## The one-page evaluation

At the end of a run, the terminal shows a width-adapted evaluation using the same data as `evaluation.txt`. The saved text file keeps the table layout. The evaluation contains:

- A RESULT line.
- A table with one row per camera: status (`ok`, `check` or `FIX`), position and turn relative to the reference camera, 1-sigma precision, repeatability against the second capture when `validate_config` is set, and fit median in px.
- An Accuracy block.
- A "What to do" list.

To print the evaluation for a saved folder without recalibrating:

<div class="termy">

```console
$ ds-msp-calibrate-rig --evaluate out
DS-MSP rig evaluation  --  rig

RESULT: PROCEED   (4 cameras besides the reference: 4 ok, 0 to check, 0 to fix)
...
What to do
  nothing: the calibration can be used as it is

Full details: calibration_report.txt
```

</div>

Three things to know:

- The exit code is the result's [decision](decision.md).
- Set [`length_unit`](config-keys.md#boards) (or pass `--length-unit`) so lengths show in millimetres.
- A refused run does not get an `evaluation.txt`.

## Reading the per-corner table

`diagnostics/residuals.npz` has one row per observed corner (`diagnostics.RESIDUAL_COLUMNS`). The columns are:

| Columns | Meaning |
|---|---|
| `cam`, `frame`, `object`, `row`, `board`, `corner` | Which corner it is. |
| `u`, `v` | Detected image coordinates, in pixels. |
| `dx`, `dy` | Predicted minus detected image coordinates, in pixels. |
| `valid`, `within_band` | Whether the corner projects validly; whether its residual also lies within the configured pixel-error band. |

The following program computes the RMS residual of camera 0, on the tutorial run:

```python
import numpy as np

r = np.load("out/diagnostics/residuals.npz")
cam0 = (r["cam"] == 0) & r["valid"]
print(np.sqrt(np.mean(r["dx"][cam0] ** 2 + r["dy"][cam0] ** 2)))   # camera 0 RMS, px
# -> 0.0630476201477522
```

## Run manifest and replay

`calibration_manifest.json` is written by every run; no flag is needed (`provenance.write_manifest`). It holds:

- The configuration and its SHA-256, the CLI overrides and the replay command.
- The Git commit and tracked dirty state.
- Python and package versions, and thread settings.
- Size and SHA-256 of every source file, including each photo the run read.
- The other files of the camera folders, with their size and the reason they were left out.
- The count and digest of the decoded observations and of the target geometry.
- Size and SHA-256 of each output.

The manifest records absolute paths and the working directory; review it before sharing.

From [a source checkout](../../learn/README.md#setup-once), run `tools/replay_rig_manifest.py` from the repository root. This command verifies the recorded inputs:

<div class="termy">

```console
$ python tools/replay_rig_manifest.py out/calibration_manifest.json --verify-only
inputs verified: 496 files
```

</div>

The two modes:

- `--verify-only` re-hashes the recorded source files.
- `--output replay_01` (a new, empty folder) also reruns the calibration with the recorded arguments. It compares the effective-input digests and the hashes of the deterministic MC-Calib files. Reports and HTML are not compared, because they contain run-specific paths.

| Exit | Message | Meaning |
|---|---|---|
| 0 | `inputs verified` / `reproduction verified` | The requested check passed. |
| 1 | `REPLAY MISMATCH` | The rerun finished but a digest differs: compare `software.git`, `environment`, `configuration_sha256`, `inputs.observations`, `inputs.target_geometry`, `outputs`, in that order. |
| 2 | `REPLAY REFUSED`, `REPLAY INPUT ERROR`, `REPLAY ERROR` | A precondition failed: manifest missing or unreadable, a recorded input missing or changed (paths are not remapped), the output folder not empty, no replay command recorded. Or the calibration did not finish (it exited 1). |

A rerun that finishes is compared whatever its decision: `PROCEED`, `PROCEED_WITH_CAUTION` and `DO_NOT_USE` (exit 0, 2 and 3). The rerun is passed `--again`, because the original run is already in the [ledger](#already-calibrated-photos).

Matching hashes establish that the compared files have the same contents. Review the recorded software and environment separately; file equality does not establish physical calibration accuracy.

Byte-identical output across machines needs the same Python, NumPy, SciPy, OpenCV and BLAS:

- `requirements-production.txt` pins the reference environment.
- The manifest reports `environment.reference.matches`.
- Do not install `opencv-python-headless` next to `opencv-python`; the manifest records that conflict.

## Stored detections (outside the result folder) {#detection-store}

DS-MSP keeps each photo's board detection, so that Studio's board check, its lens advice, the calibration and any rerun detect a photo only once. The store is a cache: the results are the same with it or without it.

| Question | Answer |
|---|---|
| Where | `ds-msp/detections` in the user's cache folder: `$XDG_CACHE_HOME`, else `%LOCALAPPDATA%` on Windows, else `~/.cache`. Never in a photo or result folder. |
| What | For each photo, its image size and, for each board found, the corner ids and positions, filed under a hash of the photo's bytes and the detection settings. No image is stored. |
| When it is used | Only for the same photo bytes, board layout, detector settings, OpenCV build and detection code. Any change detects the photo again. |
| Size | A few kilobytes per photo. Nothing removes old entries; deleting the folder is safe. |
| Move it | Set `DS_MSP_DETECTION_CACHE` to another folder. |
| Turn it off | Set `DS_MSP_DETECTION_CACHE=off`. |

Runs from a keypoints file (`keypoints_path`) do not detect, so they neither read nor write the store.
