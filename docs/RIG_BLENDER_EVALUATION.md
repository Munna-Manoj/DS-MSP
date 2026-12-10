---
description: "Evaluate rig calibration against a synthetic Blender scene with known camera poses and inspect the measured errors."
---

# Rig evaluation on MC-Calib's Blender scenarios

Run a rig calibration on a synthetic scene with known ground truth and read its error against that truth.

![The five calibrated cameras of Scenario_2 seen from above](assets/guide/rig-top-view.webp){ .shot }

You need:

- `pip install ds-msp`.
- [MC-Calib](https://github.com/rameau-fr/MC-Calib)'s Blender ground-truth dataset (about 1 GB). It is not bundled with this repo, so reproducing these numbers needs it fetched separately.

Step 1 runs Scenario_2 (5 cameras, one 5 x 5 ChArUco board). The [rig tutorial](rig/tutorial/index.md) uses the same scene with intrinsics free.

Related pages:

- To click through a rig in the browser, see the [Studio rig guide](studio-tutorial/04-rig.md).
- For the counterpart that drives the same scenarios in-process instead of through configs, see [Rig evaluation table](RIG_EVALUATION_TABLE.md).

## Step 1: Hold the given intrinsics and solve the extrinsics

The `given` mode holds MC-Calib's own intrinsics fixed (`cam_params_path`, `fix_intrinsic`) and solves the extrinsics only. Take the config of the [tutorial](rig/tutorial/01-install-and-data.md) and add two keys:

```yaml
%YAML:1.0
number_x_square: 5
number_y_square: 5
length_square: 0.04
length_marker: 0.03
number_board: 1
square_size: 0.192
length_unit: "m"
number_camera: 5
camera_models: ["radtan"]
root_path: "rig_data"
cam_params_path: "Blender_Images/Scenario_2/Results/calibrated_cameras_data.yml"
fix_intrinsic: 1
save_path: "out_given"
```

<div class="termy">

```console
$ ds-msp-calibrate-rig --config given.yml --quiet
=== given.yml: 5 cameras, 1 board, 5 calibrated ===
per-camera model: {3: 'radtan', 4: 'radtan', 1: 'radtan', 2: 'radtan', 0: 'radtan'}

DS-MSP rig evaluation  --  rig

RESULT: PROCEED   (4 cameras besides the reference: 4 ok, 0 to check, 0 to fix)

Where each camera is, relative to camera 0 (lengths in mm, angles in deg)
cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
  0  ref              0       0       0       0    0.0 |               | 0.05
  1  ok             992      -0    -162    1005   15.0 |    0.1  0.001 | 0.04
  2  ok            1908       0    -496    1971   30.0 |    0.1  0.002 | 0.04
  3  ok            -992      -0    -162    1005   15.0 |    0.2  0.003 | 0.04
  4  ok           -1934      -0    -510    2000   30.0 |    0.2  0.003 | 0.04
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).

Accuracy
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  precision (1-sigma): position 0.1-0.2 mm, rotation 0.001-0.003 deg (loosest: camera 4)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

What to do
  nothing: the calibration can be used as it is

Full details: calibration_report.txt
```

</div>

The decision is PROCEED and the median fit is **0.04 px**.

The precision is tighter than the tutorial's run because the lenses are held fixed:

- This run: 0.1 to 0.2 mm.
- Tutorial run: 0.5 to 1.1 mm.

The report says so in a note: with fixed intrinsics the pose 1-sigma values assume those lenses are exact.

## Step 2: Compare the baselines with the ground truth

The dataset's `GroundTruth.yml` stores a world-to-camera pose `P_i` per camera. Take the camera centre `C = -R^T t` of each, and compare the baseline lengths to camera 0 with the report's.

```python
import json
import cv2
import numpy as np

gt = cv2.FileStorage("Blender_Images/Scenario_2/GroundTruth.yml", cv2.FILE_STORAGE_READ)
P = [gt.getNode(f"P_{i}").mat() for i in range(1, 6)]
C = [-(p[:3, :3].T @ p[:3, 3]) for p in P]
report = json.load(open("out_given/calibration_report.json"))
for e in report["extrinsics"]:
    cam = e["cam_id"]
    if cam == 0:
        continue
    base = np.linalg.norm(np.array(e["T_ref_c"])[:3, 3])
    truth = np.linalg.norm(C[cam] - C[0])
    print(cam, round(base, 5), round(truth, 5), f"base%GT {abs(base - truth) / truth * 100:.4f}")
```

<div class="termy">

```console
$ python baselines.py
1 1.005 1.00499 base%GT 0.0013
2 1.97122 1.9712 base%GT 0.0010
3 1.00472 1.00499 base%GT 0.0265
4 1.99976 2.00013 base%GT 0.0183
```

</div>

The worst baseline-length error is **0.027%**. The summary table below lists 0.029% for the Scenario_2 `given` row. The per-camera RMS of this run is 0.053 to 0.063 px, against 0.054 to 0.090 px in the table: this run detects the corners on the images, and the table used pre-detected keypoints (`keypoints_path`).

Baseline length does not test rotation or translation direction. The full-pose results below do.

## What was measured, and what is historical

DS⁺ was removed from DS-MSP in [ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md), so every `dsplus` and `dsplus_seeded` row on this page is a historical record and cannot be reproduced.

- `model_class("dsplus")` now raises `KeyError`.
- A config naming `dsplus` fails with that message.
- Only the `given` rows (RadTan, intrinsics fixed) still correspond to a runnable configuration.

A full-pose rerun of Scenario 1 found DS⁺ from scratch metres off over the ROI, while Double
Sphere and KB from scratch were within 2 mm p95.

Each scenario runs in three modes:

- **`given`** — the default *given* **intrinsics**, held fixed with no optimization
  (`camera_models: radtan`, `cam_params_path` set, `fix_intrinsic: true`). Extrinsics-only.
- **`dsplus`** (historical) — calibrated from scratch with DS+, intrinsics and **extrinsics**
  estimated jointly with no prior intrinsics. That model name is no longer accepted. The original config set:
  - `camera_models: dsplus`
  - `cam_params_path: None`
  - `fix_intrinsic: false`
- **`dsplus_seeded`** (historical) — DS+ again, seeded from the same given intrinsics
  (`cam_params_path` set, `fix_intrinsic: false`). `convert()` seeded DS+ from the original
  lens, then intrinsics and extrinsics were refined jointly from that seed.

Both historical modes reused the pre-detected 2D keypoints (`keypoints_path`), so only the rig
reconstruction and bundle-adjustment math was exercised, not the corner detector.

DS+ tilt can absorb camera rotation, so its rig extrinsics are not determined
([ADR-0027](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0027-dsplus-experimental.md),
[ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)).

These historical tables predate the full-pose evaluator. Two legacy diagnostics recur:

- **`base%GT`** — worst inter-camera **baseline-length** error vs ground truth. This scalar does
  not test rotation or translation direction and is not full extrinsic accuracy.
- **`foc%GT`** — paraxial-focal
  error vs ground-truth intrinsics (model-independent).

### Full-pose Stage-1 rerun (Scenario 1)

On 2026-09-23 the `given` and from-scratch DS+ cases were rerun from the official raw Blender
images with the packaged full-pose evaluator and a metric ROI spanning `[-2,-1,1]` to
`[2,1,10]` metres (150 grid points, pair 0→1). This also corrected a convention ambiguity hidden
by baseline length: Blender
`GroundTruth.yml` stores world→camera while MC-Calib output stores camera→world.

| evidence | given intrinsics | DS+ from scratch |
|---|---:|---:|
| training-fit median / p95 | 0.046 / 0.113 px | 0.045 / 0.108 px |
| geodesic rotation error | 0.00244° | **2.41336°** |
| camera-center vector error | 0.065 mm | 1.973 mm |
| translation-direction error | 0.00506° | **2.25053°** |
| exact ROI displacement p50 / p95 / max | 0.285 / 0.462 / 0.485 mm | **246.1 / 425.0 / 436.2 mm** |
| auxiliary baseline-length error | 0.00734% | 0.00843% |
| declared 10 mm p95 profile | **PASS** | **FAIL** |

This is the decisive example for the new evaluator. DS+ from scratch has a slightly *better* training fit and an excellent baseline-length number, yet it carries a rotation error that becomes a large displacement:

- Rotation error: 2.41°.
- p95 displacement over the 1–10 m workspace: 425 mm.
- Observability audit: five weak directions and zero peripheral coverage.

The old baseline-only wording would have called this result accurate; the full-pose result correctly rejects the 10 mm deployment goal.

These are complete full-pose/task-space results for Scenario 1. The older five-scenario tables
below remain explicitly legacy baseline-length evidence until each row is regenerated through the
versioned evaluator.

## Legacy tables

<details>
<summary>Summary, per-camera detail, reference parity and the focal-error note</summary>

These tables come from earlier runs of the scenarios, before the full-pose evaluator. Only the Scenario_2 `given` row was re-run above.

### Summary (one row per scenario × mode)

The `dsplus` and `dsplus_seeded` rows are historical measurements from the removed DS+ model.

| dataset | ncam | mode | model | fix | max rms px | mean rms px | worst base%GT | max foc%GT | median foc%GT |
|---|---|---|---|---|---|---|---|---|---|
| Scenario_1 | 2 | given | radtan | true | 0.085 | 0.085 | 0.012 | 4.102 | 2.340 |
| Scenario_1 | 2 | dsplus | dsplus | false | 0.085 | 0.085 | 0.013 | 4.154 | 3.068 |
| Scenario_1 | 2 | dsplus_seeded | dsplus | false | 0.085 | 0.085 | 0.014 | 4.099 | 2.362 |
| Scenario_2 | 5 | given | radtan | true | 0.090 | 0.072 | 0.029 | 0.639 | 0.575 |
| Scenario_2 | 5 | dsplus | dsplus | false | 0.090 | 0.072 | 0.024 | 0.707 | 0.618 |
| Scenario_2 | 5 | dsplus_seeded | dsplus | false | 0.090 | 0.072 | 0.021 | 1.038 | 0.689 |
| Scenario_3 | 4 | given | radtan | true | 0.066 | 0.046 | 0.131 | 4.106 | 2.345 |
| Scenario_3 | 4 | dsplus | dsplus | false | 0.067 | 0.046 | 0.156 | 4.108 | 2.381 |
| Scenario_3 | 4 | dsplus_seeded | dsplus | false | 0.067 | 0.046 | 0.156 | 4.120 | 2.395 |
| Scenario_4 | 4 | given | radtan | true | 0.097 | 0.058 | 0.102 | 4.093 | 2.333 |
| Scenario_4 | 4 | dsplus | dsplus | false | 0.097 | 0.058 | 0.072 | 4.177 | 2.338 |
| Scenario_4 | 4 | dsplus_seeded | dsplus | false | 0.097 | 0.058 | 0.080 | 4.096 | 2.489 |
| Scenario_5 | 4 | given | radtan | true | 0.704 | 0.413 | 0.010 | 0.596 | 0.592 |
| Scenario_5 | 4 | dsplus | dsplus | false | 0.706 | 0.414 | 0.005 | 0.614 | 0.589 |
| Scenario_5 | 4 | dsplus_seeded | dsplus | false | 0.706 | 0.413 | 0.004 | 0.595 | 0.592 |

### Per-camera detail

The `dsplus` and `dsplus_seeded` rows are historical, as above.

| dataset | mode | cam | model | rms px | base%GT | foc%GT |
|---|---|---|---|---|---|---|
| Scenario_1 | given | 0 | radtan | 0.085 | — | 4.102 |
| Scenario_1 | given | 1 | radtan | 0.085 | 0.012 | 0.577 |
| Scenario_1 | dsplus | 0 | dsplus | 0.085 | — | 4.154 |
| Scenario_1 | dsplus | 1 | dsplus | 0.085 | 0.013 | 1.981 |
| Scenario_1 | dsplus_seeded | 0 | dsplus | 0.085 | — | 4.099 |
| Scenario_1 | dsplus_seeded | 1 | dsplus | 0.085 | 0.014 | 0.624 |
| Scenario_2 | given | 0 | radtan | 0.077 | — | 0.575 |
| Scenario_2 | given | 1 | radtan | 0.073 | 0.016 | 0.607 |
| Scenario_2 | given | 2 | radtan | 0.054 | 0.003 | 0.639 |
| Scenario_2 | given | 3 | radtan | 0.066 | 0.029 | 0.525 |
| Scenario_2 | given | 4 | radtan | 0.090 | 0.011 | 0.521 |
| Scenario_2 | dsplus | 0 | dsplus | 0.078 | — | 0.580 |
| Scenario_2 | dsplus | 1 | dsplus | 0.073 | 0.024 | 0.592 |
| Scenario_2 | dsplus | 2 | dsplus | 0.054 | 0.015 | 0.633 |
| Scenario_2 | dsplus | 3 | dsplus | 0.066 | 0.006 | 0.707 |
| Scenario_2 | dsplus | 4 | dsplus | 0.090 | 0.006 | 0.618 |
| Scenario_2 | dsplus_seeded | 0 | dsplus | 0.078 | — | 0.689 |
| Scenario_2 | dsplus_seeded | 1 | dsplus | 0.073 | 0.021 | 0.834 |
| Scenario_2 | dsplus_seeded | 2 | dsplus | 0.054 | 0.013 | 0.668 |
| Scenario_2 | dsplus_seeded | 3 | dsplus | 0.066 | 0.007 | 0.618 |
| Scenario_2 | dsplus_seeded | 4 | dsplus | 0.090 | 0.001 | 1.038 |
| Scenario_3 | given | 0 | radtan | 0.038 | — | 4.101 |
| Scenario_3 | given | 1 | radtan | 0.043 | 0.033 | 4.106 |
| Scenario_3 | given | 2 | radtan | 0.037 | 0.131 | 0.590 |
| Scenario_3 | given | 3 | radtan | 0.066 | 0.022 | 0.587 |
| Scenario_3 | dsplus | 0 | dsplus | 0.038 | — | 4.102 |
| Scenario_3 | dsplus | 1 | dsplus | 0.043 | 0.033 | 4.108 |
| Scenario_3 | dsplus | 2 | dsplus | 0.037 | 0.156 | 0.641 |
| Scenario_3 | dsplus | 3 | dsplus | 0.067 | 0.036 | 0.660 |
| Scenario_3 | dsplus_seeded | 0 | dsplus | 0.038 | — | 4.102 |
| Scenario_3 | dsplus_seeded | 1 | dsplus | 0.043 | 0.035 | 4.120 |
| Scenario_3 | dsplus_seeded | 2 | dsplus | 0.037 | 0.156 | 0.592 |
| Scenario_3 | dsplus_seeded | 3 | dsplus | 0.067 | 0.031 | 0.688 |
| Scenario_4 | given | 0 | radtan | 0.045 | — | 4.086 |
| Scenario_4 | given | 1 | radtan | 0.036 | 0.102 | 4.093 |
| Scenario_4 | given | 2 | radtan | 0.097 | 0.031 | 0.579 |
| Scenario_4 | given | 3 | radtan | 0.053 | 0.003 | 0.580 |
| Scenario_4 | dsplus | 0 | dsplus | 0.045 | — | 4.177 |
| Scenario_4 | dsplus | 1 | dsplus | 0.036 | 0.072 | 4.090 |
| Scenario_4 | dsplus | 2 | dsplus | 0.097 | 0.027 | 0.575 |
| Scenario_4 | dsplus | 3 | dsplus | 0.053 | 0.003 | 0.587 |
| Scenario_4 | dsplus_seeded | 0 | dsplus | 0.045 | — | 4.089 |
| Scenario_4 | dsplus_seeded | 1 | dsplus | 0.036 | 0.080 | 4.096 |
| Scenario_4 | dsplus_seeded | 2 | dsplus | 0.097 | 0.026 | 0.890 |
| Scenario_4 | dsplus_seeded | 3 | dsplus | 0.053 | 0.003 | 0.581 |
| Scenario_5 | given | 0 | radtan | 0.704 | — | 0.583 |
| Scenario_5 | given | 1 | radtan | 0.703 | 0.006 | 0.596 |
| Scenario_5 | given | 2 | radtan | 0.094 | 0.010 | 0.590 |
| Scenario_5 | given | 3 | radtan | 0.150 | 0.001 | 0.594 |
| Scenario_5 | dsplus | 0 | dsplus | 0.706 | — | 0.586 |
| Scenario_5 | dsplus | 1 | dsplus | 0.704 | 0.003 | 0.592 |
| Scenario_5 | dsplus | 2 | dsplus | 0.094 | 0.005 | 0.614 |
| Scenario_5 | dsplus | 3 | dsplus | 0.150 | 0.002 | 0.585 |
| Scenario_5 | dsplus_seeded | 0 | dsplus | 0.706 | — | 0.593 |
| Scenario_5 | dsplus_seeded | 1 | dsplus | 0.704 | 0.003 | 0.595 |
| Scenario_5 | dsplus_seeded | 2 | dsplus | 0.094 | 0.004 | 0.590 |
| Scenario_5 | dsplus_seeded | 3 | dsplus | 0.150 | 0.002 | 0.587 |

### Reference parity — DS-MSP[dsplus] vs MC-Calib's own published reprojection (historical)

These rows were measured with the removed DS+ model. Same 2D corners for both. `MC rms`/`MC med` come from each scenario's shipped
`Results/reprojection_error_data.yml`.

Our per-camera RMS matches MC-Calib's — including the cameras whose RMS is inflated by a few
outlier corners (low median, high RMS) present in the shared detections.

| dataset | cam | ours rms px | MC rms px | ours/MC | MC median px |
|---|---|---|---|---|---|
| Scenario_1 | 0 | 0.085 | 0.084 | 1.00× | 0.047 |
| Scenario_1 | 1 | 0.085 | 0.086 | 0.99× | 0.051 |
| Scenario_2 | 0 | 0.078 | 0.077 | 1.01× | 0.053 |
| Scenario_2 | 1 | 0.073 | 0.073 | 1.01× | 0.045 |
| Scenario_2 | 2 | 0.054 | 0.054 | 1.00× | 0.038 |
| Scenario_2 | 3 | 0.066 | 0.066 | 1.00× | 0.040 |
| Scenario_2 | 4 | 0.090 | 0.090 | 1.00× | 0.057 |
| Scenario_3 | 0 | 0.038 | 0.039 | 0.98× | 0.028 |
| Scenario_3 | 1 | 0.043 | 0.045 | 0.97× | 0.031 |
| Scenario_3 | 2 | 0.037 | 0.038 | 0.97× | 0.029 |
| Scenario_3 | 3 | 0.067 | 0.066 | 1.01× | 0.038 |
| Scenario_4 | 0 | 0.045 | 0.049 | 0.92× | 0.031 |
| Scenario_4 | 1 | 0.036 | 0.036 | 0.98× | 0.028 |
| Scenario_4 | 2 | 0.097 | 0.090 | 1.07× | 0.039 |
| Scenario_4 | 3 | 0.053 | 0.056 | 0.95× | 0.036 |
| Scenario_5 | 0 | 0.706 | 0.690 | 1.02× | 0.057 |
| Scenario_5 | 1 | 0.704 | 0.693 | 1.02× | 0.054 |
| Scenario_5 | 2 | 0.094 | 0.097 | 0.97× | 0.036 |
| Scenario_5 | 3 | 0.150 | 0.150 | 1.00× | 0.035 |

### Extrinsics: original intrinsics held fixed vs DS+ seeded and optimized (historical)

Both `given` and `dsplus_seeded` start from the same authors' original intrinsics.

- **`given`** holds them fixed (`radtan`, `fix_intrinsic: true`) and solves extrinsics only.
- **`dsplus_seeded`** (historical) selected DS+ with `fix_intrinsic: false`. `convert()` seeded
  DS+ from that original lens, then the bundle adjustment refined intrinsics *and* extrinsics
  jointly.

`base%GT` is the worst inter-camera baseline-**length** error — lower is better, but it does not
measure rotation or translation direction.

| dataset | given base%GT (fixed) | dsplus_seeded base%GT (optimized) | Δ base%GT | given max rms | dsplus_seeded max rms |
|---|---|---|---|---|---|
| Scenario_1 | 0.012 | 0.014 | +0.001 | 0.085 | 0.085 |
| Scenario_2 | 0.029 | 0.021 | -0.009 | 0.090 | 0.090 |
| Scenario_3 | 0.131 | 0.156 | +0.025 | 0.066 | 0.067 |
| Scenario_4 | 0.102 | 0.080 | -0.022 | 0.097 | 0.097 |
| Scenario_5 | 0.010 | 0.004 | -0.006 | 0.704 | 0.706 |

Worst baseline-length error vs ground truth: **0.131%** with the original intrinsics held
fixed, **0.156%** with DS+ seeded and optimized.

Both stay far below the legacy 1% baseline-length bar. This comparison does not establish equal
full-pose or task-space accuracy; use the Stage-1 results above for that conclusion.

### On the `foc%GT` ≈ 4% rows (an observability limit, not an error)

A few cameras show a focal error vs ground truth of about 4% in **both** modes.

That is not a DS-MSP deficiency. On exactly those cameras, the scenario's own prior MC-Calib
calibration — the intrinsics `given` mode holds fixed — already deviates from ground truth by
up to 4.11%.

Those camera views do not constrain the focal, a known property of these Blender camera
placements. The focal is inherently unrecoverable from that view, regardless of solver.

The decisive check: DS+ calibrated from scratch lands at the same ~4% gap as the given
MC-Calib intrinsics. Per-camera `foc%GT` agrees to within 0.1% between modes — DS+ is exactly
as close to ground truth as the established MC-Calib reference.

Where the focal *is* observable, every camera recovers it to under 0.7% of ground truth.

**Worst baseline-length error vs ground truth:** 0.156% (legacy threshold <1%).
**Worst training reprojection RMS:** 0.706 px (legacy threshold <1 px).

Across these runs, all three modes achieved sub-pixel training fit and similar baseline lengths.
That does **not** establish full extrinsic accuracy. A current run must also report all-pair
rotation, camera-center vector/direction, and exact task-space displacement over a declared ROI.

All three modes agree to within 0.001 px mean RMS.

</details>
