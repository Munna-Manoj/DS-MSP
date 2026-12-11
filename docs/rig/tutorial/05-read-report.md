---
description: "Read a rig calibration report, locate the decision and diagnostics, and interpret the coordinate conventions of saved poses."
---

<span id="5-read-the-report"></span>

# 5. Read the calibration decision and camera poses

Use the saved report to decide what needs attention before you use a calibration. This page explains the decision, image errors, uncertainty estimates, and the direction of saved camera transforms.

![Studio's result page for the same rig: the verdict, the error and the camera table](../../assets/studio/guide/rig/11-result-verdict.webp){ .shot }

Studio shows the same evaluation as a page. This page reads it in the terminal.

Use the `out/` folder from [Calibrate all five cameras](04-full-rig.md). The transcript below is a recorded sample; its values and unperformed checks are part of that example.

## Step 1: read the evaluation

At the end of a run the terminal shows a one-page evaluation and saves it as `out/evaluation.txt`. `--evaluate` prints it again for a saved result. It runs no calibration and exits with the result's decision code.

<div class="termy">

```console
$ ds-msp-calibrate-rig --evaluate out
DS-MSP rig evaluation  --  rig

RESULT: PROCEED   (4 cameras besides the reference: 4 ok, 0 to check, 0 to fix)

Where each camera is, relative to camera 0 (lengths in mm, angles in deg)
cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
  0  ref              0       0       0       0    0.0 |               | 0.05
  1  ok             992      -0    -163    1005   15.0 |    0.5  0.030 | 0.04
  2  ok            1908       0    -496    1971   30.0 |    0.8  0.040 | 0.04
  3  ok            -992      -0    -161    1005   15.0 |    0.9  0.036 | 0.04
  4  ok           -1934      -0    -509    2000   30.0 |    1.1  0.046 | 0.04
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).

Accuracy
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  precision (1-sigma): position 0.5-1.1 mm, rotation 0.030-0.046 deg (loosest: camera 4)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

What to do
  nothing: the calibration can be used as it is

Full details: calibration_report.txt
$ echo $?
0
```

</div>

Read it from the top. Each part of the page means this:

| Part | What it tells you |
|---|---|
| `RESULT` | The [decision](../reference/decision.md): `PROCEED`, `PROCEED WITH CAUTION` or `DO NOT USE`, and how many cameras are `ok`, to `check` or to `FIX`. |
| `x`, `y`, `z`, `dist` | Where the camera is relative to camera 0: the extrinsics from page 4, in millimetres. |
| `turn` | How far the camera is turned. |
| `fit px` | The median reprojection error of that camera. |
| `+-pos`, `+-rot` | Estimated position and rotation uncertainty at one standard deviation, in mm and degrees. Limited shared observations can increase it. |
| `precision` | How tightly the data pins the poses down. |
| `repeatability` | Whether a second capture of the rig gives the same poses. It reads "not checked" until you set `validate_config` ([page 7](07-validate.md)). |
| `against independent truth` | A comparison against measured positions. It is not supplied here. |
| `What to do` | Suggested actions, with must-fix items first. Apply them and rerun the checks; a suggestion is not a guarantee that the next run will pass. |

When a camera must be fixed, a line under `RESULT` names the cameras not to use.

The status words:

- `check` means the camera is usable but something about it is weak.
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
-- extrinsics (camera pose relative to reference cam 0; length in dataset units) --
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

Every pose is camera -> reference:

- It maps a point in the camera's own frame into camera 0's frame.
- Its translation is the camera's centre seen from camera 0.
- The report and `calibrated_cameras_data.yml` (key `camera_pose_matrix`) use the same convention.

Save this as `read_poses.py` and run it on the results folder:

{* docs_src/rig/read_report/read_poses.py *}

<div class="termy">

```console
$ python read_poses.py out
cam 0: centre [+0.0000 +0.0000 +0.0000]  rot 0.00 deg  same as YAML: True
cam 1: centre [+0.9918 -0.0000 -0.1627]  rot 15.00 deg  same as YAML: True
cam 2: centre [+1.9080 +0.0001 -0.4961]  rot 30.02 deg  same as YAML: True
cam 3: centre [-0.9916 -0.0001 -0.1612]  rot 14.98 deg  same as YAML: True
cam 4: centre [-1.9339 -0.0001 -0.5092]  rot 30.02 deg  same as YAML: True
```

</div>

The centres match the extrinsics table from page 4, and `same as YAML: True` shows that the report and the file hold the same matrix. The reverse direction is in [Pose convention](../reference/pose-convention.md).

**If your code expects reference -> camera, invert the matrix.** Using the wrong direction applies the wrong coordinate transform. The inverse includes both the inverse rotation and the corresponding transformed translation; it is not just a sign change.

<span id="next"></span>

## Continue with weak camera connections

[6. Weak links](06-weak-links.md)
