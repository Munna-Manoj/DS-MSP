# 5. Read the report

Read the one-page evaluation, know where to look in the full report, and learn what a pose means.

You need the `out/` folder from [page 4](04-full-rig.md).

## Step 1: read the evaluation

At the end of a run the terminal shows a one-page evaluation, and saves it as `out/evaluation.txt`. To print it again for a saved result, run `--evaluate`. It runs no calibration and exits with the result's decision code.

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

Read it from the top.

**RESULT** is the [decision](../reference/decision.md): `PROCEED`, `PROCEED WITH CAUTION` or `DO NOT USE`, and how many cameras are `ok`, to `check` or to `FIX`. When a camera must be fixed, a line below it names the cameras not to use.

**The table** has one row per camera. `x`, `y`, `z` and `dist` say where the camera is relative to camera 0, `turn` how far it is turned, both from the extrinsics you saw on page 4 but in millimetres. `fit px` is the median reprojection error of that camera.

**`+-pos` and `+-rot`** are the *precision*: how well this one capture pins the pose down (1-sigma, in mm and degrees). A camera that shares few images with the others has a larger `+-`.

**Accuracy** repeats the numbers as ranges. *Precision* is how sure the data makes you. *Repeatability* is whether a second capture of the rig gives the same poses; it says "not checked" until you set `validate_config` ([page 7](07-validate.md)). *Independent truth* is a comparison against measured positions, not supplied here.

**What to do** lists what to fix, must-fix items first and `check` items after, each with the capture or check that cures it. Here there is nothing to do.

/// tip
A `check` row means usable but weaker than your limit; a `FIX` row means do not use that camera yet. [Page 6](06-weak-links.md) shows both and how to act on them.
///

/// note
A result saved without `length_unit` shows lengths in board units, which is hard to read. Re-read it with `--length-unit m` (or `cm`, `mm`), the unit of `square_size`. Set `length_unit` in the config for new runs, as on [page 1](01-install-and-data.md).
///

## Step 2: find the sections in the full report

The full report is `out/calibration_report.txt`.

It is a text file with fixed sections. The first, the decision, is the one to read every time.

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

When the decision is not `PROCEED`, a "what to fix" section appears above the notes; [page 6](06-weak-links.md) uses it. The same content is in `calibration_report.json`.

## Step 3: read the checks

Two checks go beyond the fit error. *Observability* asks whether the images pin every parameter down; *lens* asks how uncertain each lens is, in pixels.

<div class="termy">

```console
$ sed -n 65,66p out/calibration_report.txt
observability: OK  cond(H_hat)=7.4e+06  weak=0, 19 soft
lens: OK  1-sigma projection error per camera (limit 1.00 px on the widened median)
```

</div>

`weak=0` means no parameter is undetermined. The meaning of every status is in [Decision](../reference/decision.md); the limits are in [Gates and profiles](../reference/gates-profiles.md).

## Step 4: read the poses

A pose says where a camera is. **Every pose is camera -> reference**: it maps a point in the camera's own frame into camera 0's frame, and its translation is the camera's centre seen from camera 0. This is the same in the report and in `calibrated_cameras_data.yml` (key `camera_pose_matrix`). Save this as `read_poses.py` and run it on the results folder:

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

The centres match the extrinsics table from page 4, and `same as YAML: True` shows the report and the file hold the same matrix. Details and the reverse direction are in [Pose convention](../reference/pose-convention.md).

/// warning
Using a camera -> reference matrix where reference -> camera is expected puts cameras at mirrored positions. If your code wants reference -> camera, invert the matrix.
///

## Recap

* Read the one-page evaluation first (`--evaluate out` prints it again); the exit code (0, 2, 3) carries the decision.
* `ok` / `check` / `FIX` per camera; `+-` is precision, the second-capture columns are repeatability.
* `observability` and `lens` say whether the data supports the numbers.
* Poses are camera -> reference, identically in the report and in the YAML.

## Next

[6. Weak links](06-weak-links.md)
