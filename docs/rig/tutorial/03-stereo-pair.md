# 3. Stereo pair

Calibrate two cameras together and get where one sits relative to the other.

## Step 1: run two cameras

Two cameras are linked only by images where both see the board. Here that is 15 images.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set number_camera=2 --set save_path=out_stereo --quiet > stereo.log
$ echo $?
0
```

</div>

## Step 2: read the decision and the weakest link

The notes name the weakest link and how uncertain it is (one standard deviation, in degrees and in length units).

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

The rotation between the cameras is known to 0.040 degrees. The note also tells you that no limit is set; [page 6](06-weak-links.md) sets one.

## Step 3: read the pose of camera 1

Camera 0 is the reference. Camera 1 is shown relative to it.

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

The scene was built with a 15 degree turn and a baseline of 1.005 (from `GroundTruth.yml`). The calibration gives **15.005 degrees** and **1.0051**.

/// tip
`baseline` is the distance between the two camera centres. Lengths are in the unit of `square_size`.
///

## Recap

* Two cameras are tied together by images where both see the board (15 here).
* The report gives the pose of camera 1 relative to camera 0, with an uncertainty.
* Result: 15.005 degrees and baseline 1.0051 against a true 15 degrees and 1.005.

## Next

[4. Full rig](04-full-rig.md)
