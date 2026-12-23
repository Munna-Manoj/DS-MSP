---
description: "Calibrate a five-camera rig, inspect relative poses, and check the run decision before using the result."
---

<span id="4-full-rig"></span>

# 4. Calibrate all five cameras

Cam_003 and Cam_005 never see the board together. Estimate their relative pose by fitting all five cameras at once, then trace the shared views that connect them.

<details class="field-guide" markdown="1">
<summary>Why can Cam_003 and Cam_005 share a frame of reference?</summary>

Trace the path between the outer cameras through `Cam_001`. Compare a weak link with a disconnected one before interpreting the joint solution.

<div data-field="links"></div>

</details>

![The five calibrated cameras seen from above, with their optical axes](../../assets/guide/rig-top-view.webp){ .shot }

The top view shows the fitted rig. `Cam_001` lies between `Cam_002` and `Cam_003` on one side and `Cam_004` and `Cam_005` on the other. Each line of sight shows the direction a camera faces.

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

Every report names the cameras after their folders, `Cam_001` to `Cam_005`. The first, `Cam_001`, is the reference, and all poses are relative to it.

## Step 2: check every lens

The decision and notes come first.

<div class="termy">

```console
$ sed -n 4,9p out/calibration_report.txt
DECISION: PROCEED   (exit code 0)
  every check passed

-- notes --
  - no uncertainty limits are set; the weakest link is camera Cam_003 to camera Cam_005 at 0.055 deg / 0.00251  (set max_rotation_sigma_deg and max_centre_sigma to what your application needs)
  - the poses were not checked against a second capture  (set validate_config to a second capture of the rig before relying on the poses)
```

</div>

Each camera also gets its own error line.

<div class="termy">

```console
$ grep -A6 "cam status" out/calibration_report.txt
    cam status   median px  p95 px   >5px
Cam_001 ok           0.048   0.115      0
Cam_002 ok           0.038   0.112      0
Cam_003 ok           0.038   0.099      0
Cam_004 ok           0.038   0.101      0
Cam_005 ok           0.041   0.113      0
```

</div>

In this recorded run, every camera’s median image error is below 0.05 px. Across the rig, the median is 0.041 px on 2218 corners in 95 frames. The `p95 px` column is the error below which 95% of observations fall; `>5px` counts observations with error above five pixels. These are errors on the fitting images.

## Step 3: read the five poses

`Cam_002` and `Cam_003` sit on one side of `Cam_001`, and `Cam_004` and `Cam_005` on the other. Each is turned about the vertical axis.

<div class="termy">

```console
$ grep -A7 "^-- extrinsics" out/calibration_report.txt
-- extrinsics (camera pose relative to reference camera Cam_001; length in dataset units) --
    cam  baseline   center x          y          z  rot(deg)  axis
------------------------------------------------------------------
Cam_001    0.0000     0.0000     0.0000     0.0000     0.000  (reference)
Cam_002    1.0051     0.9918    -0.0000    -0.1627    14.999  [+0.00 +1.00 +0.00]
Cam_003    1.9714     1.9080     0.0001    -0.4961    30.023  [+0.00 +1.00 +0.00]
Cam_004    1.0047    -0.9916    -0.0001    -0.1612    14.981  [+0.00 -1.00 +0.00]
Cam_005    1.9998    -1.9339    -0.0001    -0.5092    30.024  [+0.00 -1.00 +0.00]
```

</div>

`Cam_002` and `Cam_004` lie on opposite sides of `Cam_001`. Compare their fitted distances from `Cam_001` and rotations with the known scene. The rotation axis gives the direction about which each camera turns.

| Quantity | Synthetic scene | Cam_002 | Cam_004 |
|---|---|---|---|
| Distance from Cam_001 | 1.005 m | 1.0051 m | 1.0047 m |
| Rotation angle | 15° | 14.999° | 14.981° |

The report identifies `Cam_003` and `Cam_005` as the pair with the greatest estimated uncertainty. Their connection runs through `Cam_002`, `Cam_001` and `Cam_004`. Each adjacent pair shares frames, even though the endpoints share none. See [Improve weak camera connections](06-weak-links.md) to test what happens when you remove observations.

<span id="next"></span>

## Continue with the calibration report

[5. Read the report](05-read-report.md)
