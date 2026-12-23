---
description: "Read a rig calibration report, locate the decision and diagnostics, and interpret the coordinate conventions of saved poses."
---

<span id="5-read-the-report"></span>

# 5. Read the calibration decision and camera poses

The five-camera run passed its enabled checks. Before using the poses, find out which checks ran, what the reported uncertainties mean and which way the saved matrices transform a point.

<details class="field-guide" markdown="1">
<summary>Which report entry changes the decision?</summary>

Remove 12 shared frames. Compare the uncertainty between `Cam_004` and `Cam_005` with the uncertainty of `Cam_005` relative to `Cam_001`. The weak-links exercise sets a limit on the second value. The original run below has no such limit.

<div data-field="links"></div>

</details>

![Studio's result page for the same rig: the verdict, the error and the camera table](../../assets/studio/guide/rig/11-result-verdict.webp){ .shot }

The Studio screen and the terminal summary below present the same evaluation.

Use the `out/` folder from [Calibrate all five cameras](04-full-rig.md). The transcript below is a recorded sample; its values and unperformed checks are part of that example.

## Step 1: read the evaluation

At the end of a run the terminal shows a one-page evaluation and saves it as `out/evaluation.txt`. `--evaluate` prints it again for a saved result. It runs no calibration and exits with the result's decision code.

<div class="termy">

```console
$ ds-msp-calibrate-rig --evaluate out
DS-MSP rig evaluation  --  rig

RESULT: PROCEED
  Cameras besides reference: 4 ok, 0 to check, 0 to fix

What to do
  nothing: the calibration can be used as it is

Accuracy
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  precision (1-sigma): position 0.5-1.1 mm, rotation 0.030-0.046 deg (loosest: camera Cam_005)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

Where each camera is, relative to camera Cam_001 (lengths in mm, angles in deg)
    cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
Cam_001  ref              0       0       0       0    0.0 |               | 0.05
Cam_002  ok             992      -0    -163    1005   15.0 |    0.5  0.030 | 0.04
Cam_003  ok            1908       0    -496    1971   30.0 |    0.8  0.040 | 0.04
Cam_004  ok            -992      -0    -161    1005   15.0 |    0.9  0.036 | 0.04
Cam_005  ok           -1934      -0    -509    2000   30.0 |    1.1  0.046 | 0.04
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).


Full details: calibration_report.txt
$ echo $?
0
```

</div>

In the recorded run, `Cam_005` has the largest estimated rotation uncertainty relative to the reference, 0.046°. The report says repeatability was never checked. To test whether those poses repeat, you need another capture.

| Part | What it tells you |
|---|---|
| `RESULT` | The [decision](../reference/decision.md): `PROCEED`, `PROCEED WITH CAUTION` or `DO NOT USE`, and how many cameras are `ok`, to `check` or to `FIX`. |
| `What to do` | Suggested actions, with must-fix items first. Apply them and rerun the checks; a suggestion is not a guarantee that the next run will pass. |
| `x`, `y`, `z`, `dist` | Where the camera is relative to the reference camera, `Cam_001`: the extrinsics from page 4, in millimetres. |
| `turn` | How far the camera is turned. |
| `fit px` | The median reprojection error of that camera. |
| `+-pos`, `+-rot` | Estimated position and rotation uncertainty at one standard deviation, in mm and degrees. Limited shared observations can increase it. |
| `precision` | How tightly the data pins the poses down. |
| `repeatability` | Whether a second capture of the rig gives the same poses. It reads "not checked" until you set `validate_config` ([page 7](07-validate.md)). |
| `against independent truth` | A comparison against measured positions. It is not supplied here. |

When a camera must be fixed, a line under `RESULT` names the cameras not to use.

Use the status beside each camera to decide what to do next.

- `check` flags a weakness. Compare it with your application’s tolerance before using the result.
- `FIX` means do not use it yet.

[Page 6](06-weak-links.md) shows both.

Lengths in a result saved without `length_unit` are in board units. To show them in millimetres:

- Pass `--length-unit m` (or `cm`, `mm`: the unit of `square_size`).
- Or set `length_unit` in the config for new runs, as on [page 1](01-install-and-data.md).

## Step 2: find the sections in the full report

The full report is `out/calibration_report.txt`. It is a text file with fixed sections, and the decision at the top is the part to read every time.

<div class="termy">

```console
$ grep "^-- " out/calibration_report.txt
-- notes --
-- reprojection error (px) --
-- calibrated intrinsics --
-- extrinsics (camera pose relative to reference camera Cam_001; length in dataset units) --
-- checks: observability and optimality --
-- reference comparison --
-- reproducibility --
-- output files --
```

</div>

When the decision is not `PROCEED`, a "what to fix" section appears above the notes, as on [page 6](06-weak-links.md). The same content is in `calibration_report.json`.

## Step 3: read the checks

Two checks go beyond the fit error:

- Observability asks whether the images pin every parameter down.
- The lens check asks how uncertain each lens is, in pixels.

<div class="termy">

```console
$ sed -n 65,66p out/calibration_report.txt
observability: OK  cond(H_hat)=7.4e+06  weak=0, 19 soft
lens: OK  1-sigma projection error per camera (limit 1.00 px on the widened median)
```

</div>

`weak=0` means the enabled observability check found no undetermined parameter direction at its threshold. It does not establish physical accuracy. Every status is explained in [Decision](../reference/decision.md), and the limits are in [Gates and profiles](../reference/gates-profiles.md).

## Step 4: read the poses

The report includes both directions of each transform. The camera file stores the direction **from the individual camera to the reference camera**, `Cam_001`. For a quick check, transform the origin of the individual camera. The resulting point should equal that camera’s centre in `Cam_001` coordinates.

| Field | Direction in this run |
|---|---|
| YAML `camera_pose_matrix` and report `T_ref_c` | Individual camera to `Cam_001` |
| Report `T_c_ref` | `Cam_001` to individual camera |

Save this as `read_poses.py` and run it on the results folder:

{* docs_src/rig/read_report/read_poses.py *}

<div class="termy">

```console
$ python read_poses.py out
Cam_001: centre [+0.0000 +0.0000 +0.0000]  rot 0.00 deg  same as YAML: True
Cam_002: centre [+0.9918 -0.0000 -0.1627]  rot 15.00 deg  same as YAML: True
Cam_003: centre [+1.9080 +0.0001 -0.4961]  rot 30.02 deg  same as YAML: True
Cam_004: centre [-0.9916 -0.0001 -0.1612]  rot 14.98 deg  same as YAML: True
Cam_005: centre [-1.9339 -0.0001 -0.5092]  rot 30.02 deg  same as YAML: True
```

</div>

The centres match the extrinsics table from page 4, and `same as YAML: True` shows that the report and the file hold the same matrix. The reverse direction is in [Pose convention](../reference/pose-convention.md).

If you need to project a point expressed in `Cam_001` coordinates into another camera, use the reverse transform from the report or invert the complete saved matrix. Reversing a transform requires rotating the translation as well as changing its sign.

<span id="next"></span>

## Continue with weak camera connections

[6. Weak links](06-weak-links.md)
