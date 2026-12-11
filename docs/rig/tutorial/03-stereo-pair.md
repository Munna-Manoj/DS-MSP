---
description: "Calibrate a stereo pair from shared board observations and inspect the transform between the two cameras."
---

<span id="3-stereo-pair"></span>

# 3. Calibrate a stereo pair

Calibrate two cameras together and read where one sits relative to the other. The browser version is the [Studio stereo guide](../../studio-tutorial/03-stereo.md).

You need the image folders and `calib_param.yml` from [install and data](01-install-and-data.md). Run the commands from the directory containing that configuration file.

## Step 1: run two cameras

For this sample, the relative pose is estimated from frames where both cameras observe the same board. A pose describes position and orientation. The recorded run has 15 such shared frames.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set number_camera=2 --set save_path=out_stereo --quiet > stereo.log
$ echo $?
0
```

</div>

## Step 2: read the decision and the weakest link

The notes name the weakest link and its uncertainty (one standard deviation, in degrees and in length units).

<div class="termy">

```console
$ sed -n 4,10p out_stereo/calibration_report.txt
DECISION: PROCEED   (exit code 0)
  every check passed

-- notes --
  - no uncertainty limits are set; the weakest link is 0-1 at 0.040 deg / 0.0006524  (set max_rotation_sigma_deg and max_centre_sigma to what your application needs)
  - the poses were not checked against a second capture  (set validate_config to a second capture of the rig before relying on the poses)
```

</div>

The reported rotation uncertainty is 0.040 degrees at one standard deviation. That is a precision estimate from the fit, not a measured bound on the true rotation error. No acceptance limit was set for it in this run; [Improve weak camera connections](06-weak-links.md) shows how to set one.

## Step 3: read the pose of camera 1

Camera 0 is the reference. Camera 1 is given relative to it.

<div class="termy">

```console
$ grep -A4 "^-- extrinsics" out_stereo/calibration_report.txt
-- extrinsics (camera pose relative to reference cam 0; length in dataset units) --
 cam  baseline   center x          y          z  rot(deg)  axis
---------------------------------------------------------------
   0    0.0000     0.0000     0.0000     0.0000     0.000  (reference)
   1    1.0051     0.9918    -0.0000    -0.1627    15.005  [+0.00 +1.00 +0.00]
```

</div>

The scene was built with a 15 degree turn and a baseline of 1.005 (from `GroundTruth.yml`). The calibration gives 15.005 degrees and 1.0051. `baseline` is the distance between the two camera centres, in the unit of `square_size`.

<span id="next"></span>

## Continue with the full rig

[4. Full rig](04-full-rig.md)
