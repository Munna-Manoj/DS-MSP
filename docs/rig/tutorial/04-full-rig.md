# 4. Full rig

Calibrate all five cameras together and get their poses.

You need the folder and config from [page 1](01-install-and-data.md).

## Step 1: run all five cameras

The config already says `number_camera: 5`, so no `--set` is needed. Results go to `out/`.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --quiet > rig.log
$ echo $?
0
```

</div>

Exit code 0 is `PROCEED`. Without `--quiet`, the terminal ends with a one-page evaluation of the result; [page 5](05-read-report.md) reads it. The camera folders `Cam_001` to `Cam_005` are called **camera 0 to camera 4** in every report. Camera 0 is the reference: all poses are given relative to it.

## Step 2: check every lens

Each camera gets its own error line. All five are below 0.05 px (median).

<div class="termy">

```console
$ sed -n 4,9p out/calibration_report.txt
DECISION: PROCEED   (exit code 0)
  every check passed

-- notes --
  - no uncertainty limits are set; the weakest link is 2-4 at 0.055 deg / 0.00251  (set max_rotation_sigma_deg and max_centre_sigma to what your application needs)
  - the poses were not checked against a second capture  (set validate_config to a second capture of the rig before relying on the poses)
```

</div>

<div class="termy">

```console
$ grep -A6 "cam status" out/calibration_report.txt
 cam status   median px  p95 px   >5px
   0 ok           0.048   0.115      0
   1 ok           0.038   0.112      0
   2 ok           0.038   0.099      0
   3 ok           0.038   0.101      0
   4 ok           0.041   0.113      0
```

</div>

The whole rig: 2218 corners in 95 frames, median error **0.041 px**.

## Step 3: read the five poses

Cameras 1 and 2 sit on one side of camera 0, cameras 3 and 4 on the other, each turned about the vertical axis.

<div class="termy">

```console
$ grep -A7 "^-- extrinsics" out/calibration_report.txt
-- extrinsics (camera pose relative to reference cam 0; length in dataset units) --
 cam  baseline   center x          y          z  rot(deg)  axis
---------------------------------------------------------------
   0    0.0000     0.0000     0.0000     0.0000     0.000  (reference)
   1    1.0051     0.9918    -0.0000    -0.1627    14.999  [+0.00 +1.00 +0.00]
   2    1.9714     1.9080     0.0001    -0.4961    30.023  [+0.00 +1.00 +0.00]
   3    1.0047    -0.9916    -0.0001    -0.1612    14.981  [+0.00 -1.00 +0.00]
   4    1.9998    -1.9339    -0.0001    -0.5092    30.024  [+0.00 -1.00 +0.00]
```

</div>

Cameras 1 and 3 are mirror images: 1.0051 and 1.0047 from camera 0, 14.999 and 14.981 degrees (the scene was built with 15 degrees, baseline 1.005). `rot(deg)` is the turn of the camera, `axis` the line it turns about.

/// tip
The note names "2-4" as the weakest link: cameras 2 and 4 sit on opposite sides and never see the board together, so their relative pose is only known through camera 0. [Page 6](06-weak-links.md) shows how to act on such a note.
///

## Recap

* One command calibrates five cameras and writes everything to `out/`.
* All five lenses fit to 0.048 px or better (median); exit code 0.
* Poses are relative to camera 0: cameras 1 and 3 are mirror images at about 1.005 and 15 degrees.

## Next

[5. Read the report](05-read-report.md)
