---
description: "Calibrate one camera from board images and inspect the resulting lens parameters, diagnostics, and decision."
---

<span id="2-one-camera"></span>

# 2. Calibrate one camera from the sample rig

Calibrate the lens of a single camera and read its decision. The browser version is the [Studio one-camera guide](../../studio-tutorial/02-one-camera.md).

Use the folder and configuration from [Prepare the rig images](01-install-and-data.md), and run commands from the directory containing `calib_param.yml`. The transcript shows a recorded sample run; inspect your own decision and values.

## Step 1: run it on camera 1

`--set` overrides one config key for this run. Here it reduces the rig to one camera and writes to its own folder.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set number_camera=1 --set save_path=out_one --quiet > one.log
$ echo $?
0
```

</div>

Exit code 0 means `PROCEED`. The report is in `one.log` and in `out_one/calibration_report.txt`.

## Step 2: read the decision

The decision is the first thing in the report. Read its notes even when it says `PROCEED`: passing enabled checks does not mean a second capture or independent measurement was used.

<div class="termy">

```console
$ sed -n 4,12p out_one/calibration_report.txt
DECISION: PROCEED   (exit code 0)
  every check passed

-- notes --
  - the poses were not checked against a second capture  (set validate_config to a second capture of the rig before relying on the poses)

 cam status   median px  p95 px   >5px
   0 ok           0.045   0.111      0
```

</div>

The median reprojection error is 0.045 px over 518 corners in 35 images. Reprojection error is the distance between where a corner was seen and where the calibrated lens says it should be.

## Step 3: read the lens

The report lists the calibrated lens. The scene's true focal length is 1579.63 px (from the dataset's `GroundTruth.yml`).

<div class="termy">

```console
$ grep -A3 "calibrated intrinsics" out_one/calibration_report.txt
-- calibrated intrinsics --
cam 0  radtan  1824x1376
    fx=1579.81   fy=2106.42   cx=910.928   cy=690.239
    k1=-0.000220989   k2=0.00596945   p1=0.000331978   p2=-9.15702e-05
```

</div>

`fx` is the horizontal focal scale in pixels; in this recorded run it is within 0.02% of the dataset’s reference value. `fy` is the vertical focal scale, `cx` and `cy` locate the principal point, and the `k`/`p` values describe distortion. See the [camera-model reference](../../reference/models.md) for parameter definitions.

To calibrate a single camera without a rig, use `ds-msp-calibrate` ([Calibrate any model](../../how-to/calibrate_any_model.md)).

<span id="next"></span>

## Continue with a stereo pair

[3. Stereo pair](03-stereo-pair.md)
