---
description: "Calibrate a five-camera rig, inspect relative poses, and check the run decision before using the result."
---

<span id="4-full-rig"></span>

# 4. Calibrate all five cameras

Cameras 2 and 4 never see the board together. Estimate their relative pose by fitting all five cameras at once, then trace the shared views that connect them.

<details class="field-guide" markdown="1">
<summary>Why can cameras 2 and 4 share a frame of reference?</summary>

Trace the path between the outer cameras through camera 0. Compare a weak link with a disconnected one before interpreting the joint solution.

<div data-field="links"></div>

</details>

![The five calibrated cameras seen from above, with their optical axes](../../assets/guide/rig-top-view.webp){ .shot }

The top view shows the fitted rig. Camera 0 lies between cameras 1 and 2 on one side and cameras 3 and 4 on the other. Each line of sight shows the direction a camera faces.

Run the commands beside the configuration from [Prepare the rig images](01-install-and-data.md). The transcript uses Scenario_2. For a browser workflow, see the [Studio rig guide](../../studio-tutorial/04-rig.md).

## Step 1: run all five cameras

The config already says `number_camera: 5`, so no `--set` is needed. Results go to `out/`.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --quiet > rig.log
$ echo $?
0
```

</div>

Exit code 0 is `PROCEED`. Without `--quiet`, the terminal ends with a one-page evaluation, which [page 5](05-read-report.md) reads.

Camera numbering in every report:

- The folders `Cam_001` to `Cam_005` are called camera 0 to camera 4.
- Camera 0 is the reference, and all poses are relative to it.

## Step 2: check every lens

The decision and notes come first.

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

Each camera also gets its own error line.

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

In this recorded run, every camera’s median image error is below 0.05 px. Across the rig, the median is 0.041 px on 2218 corners in 95 frames. The `p95 px` column is the error below which 95% of observations fall; `>5px` counts observations with error above five pixels. These are errors on the fitting images.

## Step 3: read the five poses

Cameras 1 and 2 sit on one side of camera 0, and cameras 3 and 4 on the other. Each is turned about the vertical axis.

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

Cameras 1 and 3 lie on opposite sides of camera 0. Compare their fitted distances from camera 0 and rotations with the known scene. The rotation axis gives the direction about which each camera turns.

| Quantity | Synthetic scene | Camera 1 | Camera 3 |
|---|---|---|---|
| Distance from camera 0 | 1.005 m | 1.0051 m | 1.0047 m |
| Rotation angle | 15° | 14.999° | 14.981° |

The report identifies cameras 2 and 4 as the pair with the greatest estimated uncertainty. Their connection runs through cameras 1, 0 and 3. Each adjacent pair shares frames, even though the endpoints share none. See [Improve weak camera connections](06-weak-links.md) to test what happens when you remove observations.

<span id="next"></span>

## Continue with the calibration report

[5. Read the report](05-read-report.md)
