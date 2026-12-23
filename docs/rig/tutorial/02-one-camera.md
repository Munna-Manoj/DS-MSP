---
description: "Calibrate one camera from board images and inspect the resulting lens parameters, diagnostics, and decision."
---

<span id="2-one-camera"></span>

# 2. Calibrate one camera from the sample rig

Start with the first image folder. Check how closely the fitted lens and pose predict the observed board corners before you estimate the positions of the other cameras.

<details class="field-guide" markdown="1">
<summary>What does a successful single-camera fit look like?</summary>

Select **Offset +15 cm** to move the board away from its fitted position. Compare predicted corners with detections, then switch to the refined pose. Pixel differences measure image error. Board translation describes movement in 3D.

<div data-field="pose"></div>

</details>

Run the commands beside the configuration from [Prepare the rig images](01-install-and-data.md). The first folder is `Cam_001`. The report names each camera after its folder. For a browser workflow, see the [Studio one-camera guide](../../studio-tutorial/02-one-camera.md).

<span id="step-1-run-it-on-camera-1"></span>

## Step 1. Calibrate Cam_001

The two overrides select one camera and a separate output folder. The saved five-camera configuration stays unchanged.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set number_camera=1 --set save_path=out_one --quiet > one.log
$ echo $?
0
```

</div>

Exit code 0 means `PROCEED`. The report is in `one.log` and in `out_one/calibration_report.txt`.

## Step 2: read the decision

Read the notes under the decision. In the recorded run the enabled checks passed, but there was no second capture to check the poses.

<div class="termy">

```console
$ sed -n 4,12p out_one/calibration_report.txt
DECISION: PROCEED   (exit code 0)
  every check passed

-- notes --
  - the poses were not checked against a second capture  (set validate_config to a second capture of the rig before relying on the poses)

    cam status   median px  p95 px   >5px
Cam_001 ok           0.045   0.111      0
```

</div>

**Reprojection error** is the distance in pixels between a measured corner and the position predicted from the fitted lens and board pose. The median was 0.045 px across 518 corners in 35 images.

## Step 3: read the lens

The synthetic scene specifies a horizontal focal scale of 1579.63 px in its ground-truth file. Compare that value with the first fitted parameter below.

<div class="termy">

```console
$ grep -A3 "calibrated intrinsics" out_one/calibration_report.txt
-- calibrated intrinsics --
camera Cam_001  radtan  1824x1376
    fx=1579.81   fy=2106.42   cx=910.928   cy=690.24
    k1=-0.000221834   k2=0.0059761   p1=0.000332046   p2=-9.15585e-05
```

</div>

The fitted horizontal focal scale of 1579.81 px is within 0.02% of the reference. The [camera-model reference](../../reference/models.md) describes the remaining parameters.

| Fields | Meaning |
|---|---|
| `fx`, `fy` | Horizontal and vertical focal scales in pixels |
| `cx`, `cy` | Pixel where the optical axis meets the image, called the principal point |
| `k1`, `k2` | Radial distortion coefficients shown in the excerpt |
| `p1`, `p2` | Tangential distortion coefficients |

For a standalone camera, follow [Calibrate any model](../../how-to/calibrate_any_model.md). For a rig, add a second camera so you can estimate the distance and rotation between cameras.

<span id="next"></span>

## Continue with a stereo pair

[3. Stereo pair](03-stereo-pair.md)
