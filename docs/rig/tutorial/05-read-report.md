# 5. Read the report

Know where to look in the report, and what a pose means.

You need the `out/` folder from [page 4](04-full-rig.md).

## Step 1: find the sections

The report is a text file with fixed sections. The first, the decision, is the only one you must read every time.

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

## Step 2: read the checks

Two checks go beyond the fit error. *Observability* asks whether the images pin every parameter down; *lens* asks how uncertain each lens is, in pixels.

<div class="termy">

```console
$ sed -n 65,66p out/calibration_report.txt
observability: OK  cond(H_hat)=7.4e+06  weak=0, 19 soft
lens: OK  1-sigma projection error per camera (limit 1.00 px on the widened median)
```

</div>

`weak=0` means no parameter is undetermined. The meaning of every status is in [Decision](../reference/decision.md); the limits are in [Gates and profiles](../reference/gates-profiles.md).

## Step 3: read the poses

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

* Read the decision first; the exit code (0, 2, 3) carries it.
* `observability` and `lens` say whether the data supports the numbers.
* Poses are camera -> reference, identically in the report and in the YAML.

## Next

[6. Weak links](06-weak-links.md)
