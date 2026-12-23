---
description: "Calibrate a stereo pair from shared board observations and inspect the transform between the two cameras."
---

<span id="3-stereo-pair"></span>

# 3. Calibrate a stereo pair

Estimate how far Cam_002 sits from Cam_001 and how Cam_002 is oriented relative to Cam_001. The solver uses the board as a common reference whenever both cameras see it at the same instant.

<details class="field-guide" markdown="1">
<summary>How is a stereo transform checked?</summary>

Practice on a separate TUM-VI stereo pair before checking the five-camera rig. Transform the fitted board origin from the first camera into the second camera’s coordinates. Compare it with the second camera’s estimate in millimetres. The left image error, in pixels, answers a different question about the fit to the image.

<div data-field="extrinsics"></div>

</details>

Run the commands beside the configuration from [Prepare the rig images](01-install-and-data.md). For a browser workflow, see the [Studio stereo guide](../../studio-tutorial/03-stereo.md).

## Step 1: run two cameras

The first two folders provide 15 shared frames. Together they constrain the **relative pose**, the position and orientation of one camera in the other camera’s coordinates.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set number_camera=2 --set save_path=out_stereo --quiet > stereo.log
$ echo $?
0
```

</div>

## Step 2: read the decision and the weakest link

The only camera pair is `Cam_001` and `Cam_002`. The notes give its estimated uncertainty as one standard deviation for rotation in degrees and position in metres.

<div class="termy">

```console
$ sed -n 4,10p out_stereo/calibration_report.txt
DECISION: PROCEED   (exit code 0)
  every check passed

-- notes --
  - no uncertainty limits are set; the weakest link is camera Cam_001 to camera Cam_002 at 0.040 deg / 0.0006525  (set max_rotation_sigma_deg and max_centre_sigma to what your application needs)
  - the poses were not checked against a second capture  (set validate_config to a second capture of the rig before relying on the poses)
```

</div>

The fit estimates a rotation uncertainty of 0.040°. The true error could be larger. The run had no acceptance limit for this quantity. [Improve weak camera connections](06-weak-links.md) shows how to set one.

## Step 3: read the pose of Cam_002

`Cam_001` is the reference. `Cam_002` is given relative to it.

<div class="termy">

```console
$ grep -A4 "^-- extrinsics" out_stereo/calibration_report.txt
-- extrinsics (camera pose relative to reference camera Cam_001; length in dataset units) --
    cam  baseline   center x          y          z  rot(deg)  axis
------------------------------------------------------------------
Cam_001    0.0000     0.0000     0.0000     0.0000     0.000  (reference)
Cam_002    1.0051     0.9918    -0.0000    -0.1627    15.005  [+0.00 +1.00 +0.00]
```

</div>

The **baseline** is the distance between camera centres. It uses the same unit as the board square size, metres here.

| Quantity | Synthetic scene | Fitted pair |
|---|---|---|
| Relative rotation | 15° | 15.005° |
| Baseline | 1.005 m | 1.0051 m |

The reference values come from the dataset’s ground-truth file. With five cameras, some pairs have no shared frames. The next step uses other cameras to connect them.

<span id="next"></span>

## Continue with the full rig

[4. Full rig](04-full-rig.md)
