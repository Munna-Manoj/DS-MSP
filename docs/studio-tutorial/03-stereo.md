---
description: "Calibrate two synchronized cameras in DS-MSP Studio and inspect their lenses and relative camera transform."
---

# Calibrate a stereo pair

A stereo calibration estimates each lens and the position and orientation of one camera relative to the other. Photograph the same board at the same instant so both cameras observe the same board pose.

Prepare the following inputs before starting Studio.

- Two folders of board photos, `Cam_001` and `Cam_002`, inside one parent folder.
- Each camera’s images use one resolution. Photos taken at the same moment carry the same file name in both folders.
- The size of one printed square, measured with a ruler.

The stereo example uses 99 images per camera of a 5 × 5 ChArUco board with 0.192 m squares. Enter your own square size. It sets the physical scale of every reported distance.

Check the file names before loading the parent folder. Matching names tell Studio which images belong to the same instant. A moving board in mistimed photos can look like a change in camera position.

<details class="field-guide" markdown="1">
<summary>Why does the board need to appear in both images?</summary>

The distance between camera centers is the **baseline**. Change the image pair and watch the board move while the baseline stays fixed. Each camera gives a separate estimate of the same board corner, the board origin. The displayed mismatch is the distance between those estimates after expressing both in one camera frame.

<div data-field="extrinsics"></div>

</details>

## Step 1: Open New calibration

[Install and start Studio](index.md#install-and-start-studio), then click **New calibration**.

![The New calibration tab in the top bar](../assets/studio/guide/stereo/01-new-calibration.webp){ .shot }

## Step 2: Choose My photos

![The My photos card on the New calibration page](../assets/studio/guide/stereo/02-my-photos.webp){ .shot }

## Step 3: Pick the photo folder

Click **Choose the photo folder**, paste the folder path <span class="mk">1</span>, press **Go**, then click **Use this folder** <span class="mk">2</span>.

![The folder dialog listing the camera folders, with the Use this folder button](../assets/studio/guide/stereo/03-use-this-folder.webp){ .shot }

Confirm that the counts match your input folders. The sample says **Found 2 cameras and 198 photos** <span class="mk">1</span>, then click **Next: Board** <span class="mk">2</span>.

![Found 2 cameras and 198 photos, and the Next: Board button](../assets/studio/guide/stereo/04-photos-found.webp){ .shot }

## Step 4: Describe the board

Click **Find the board in my photos**. Check the square count <span class="mk">1</span>, then type the size of one square and pick the unit <span class="mk">2</span>.

![5 squares across and down, square size 0.192 metres](../assets/studio/guide/stereo/05-board-size.webp){ .shot }

The label **The board was found in 8 of 9 sample photos** counts photos. Both cameras show **16 of 16 corners found** because a complete 5 × 5 board has four rows of four interior intersections.

![The board found in 8 of 9 sample photos, 16 of 16 corners in both cameras](../assets/studio/guide/stereo/06-board-check.webp){ .shot }

Click **Next: Lenses**.

## Step 5: Measure the lenses

Click **Measure my lenses**.

![The Measure my lenses button](../assets/studio/guide/stereo/07-measure-lenses.webp){ .shot }

Check that both lenses were measured. In the sample, Studio reports **Measured 2 of 2 lenses** and an estimated field of view of **58° to 60° across**; both use **Standard lens**.

![Measured 2 of 2 lenses, they see between 58 and 60 degrees across](../assets/studio/guide/stereo/08-lenses-measured.webp){ .shot }

Click through these three steps:

- **Next: Doubtful results**
- **Next: More settings**
- **Next: Name and start**

Keep the default settings for your first run. Review any doubtful results before starting.

## Step 6: Name it and start

Type a name <span class="mk">1</span> and click **Start calibration** <span class="mk">2</span>.

![The name stereo_demo and the Start calibration button](../assets/studio/guide/stereo/09-name-and-start.webp){ .shot }

## Step 7: Open the result

The job page shows progress. When it ends, read your run’s decision and any recommended action. The sample says **Proceed: every check passed** and **Result: typical error 0.04 px, 95% under 0.10 px** <span class="mk">2</span>, then click **Open the result** <span class="mk">1</span>.

![Proceed: every check passed, Result: typical error 0.04 px, 95% under 0.10 px, and the Open the result button](../assets/studio/guide/stereo/10-job-done.webp){ .shot }

## Step 8: Read the verdict

A green verdict means the enabled checks passed. The example reports **Your stereo pair is calibrated** for both cameras. Half the predicted board corners land within 0.04 pixels of the detections and 95% land within 0.10 pixels.

![Your stereo pair is calibrated, 2 of 2 cameras ready, typical error 0.04 px, 95% under 0.10 px](../assets/studio/guide/stereo/11-result-verdict.webp){ .shot }

## Step 9: Look at the pair in 3D

Open the tab **The rig in 3D**. The sentence at <span class="mk">2</span> gives the distance and turn between the cameras: **Cam_002 is 700 mm from Cam_001, turned 0.01°**.

The 3D view <span class="mk">1</span> shows both cameras and the board.

![The rig in 3D tab with the 3D view and the distance sentence marked](../assets/studio/guide/stereo/12-rig-3d.webp){ .shot }

<span id="step-10-check-how-well-the-cameras-agree"></span>

## Step 10: Check the estimated uncertainty

Open **All the numbers**. The table lists the one pair: **Cam_001 and Cam_002**, **at least ±0.011°** and **at least ±0.20 mm**.

![How well cameras agree table with the weakest pair marked](../assets/studio/guide/stereo/13-camera-links.webp){ .shot }

The estimates describe how precisely these photos constrain the relative camera positions and orientations. The actual error can be larger. Use [a second capture](../rig/tutorial/07-validate.md) to check repeatability.

The result folder holds the lens values and camera positions in `calibrated_cameras_data.yml`, one lens file per camera in `lensinfo/`, and `calib_param.yml`, the settings Studio used.

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

Run the saved settings without the browser. Here `save_path` is pointed at a new folder, because a folder that holds a result is [never written into again](../rig/reference/output-files.md#a-folder-that-holds-a-result). `--again` calibrates although Studio has [already calibrated](../rig/reference/output-files.md#already-calibrated-photos) these photos with these settings; without it the command shows the Studio result and runs nothing:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config stereo_demo/calib_param.yml --set save_path=/tmp/calibration/stereo_cli/ --again
DS-MSP | Rig calibration
  Configuration: stereo_demo/calib_param.yml
[front-end] calibrated 2 cameras
[groups] 1 group(s): [[0, 1]]
  BA: rms 0.0700px iters=3 intr=fixed sparse kernel=huber
  BA: rms 0.0556px iters=5 intr=fixed sparse kernel=huber
  BA: rms 0.0554px iters=1 intr=free sparse kernel=cauchy

Capture: calib_param.yml
  Cameras: 2 calibrated / 2 configured
  Boards:  1
  Camera Cam_001: radtan
  Camera Cam_002: radtan

DS-MSP rig evaluation  --  stereo_demo

RESULT: PROCEED
  Cameras besides reference: 1 ok, 0 to check, 0 to fix

What to do
  nothing: the calibration can be used as it is

Accuracy
  fit to the images:  median 0.04 px, 95% 0.10 px over all cameras
  precision (1-sigma): position 0.2-0.2 mm, rotation 0.011-0.011 deg (loosest: camera Cam_002)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

Where each camera is, relative to camera Cam_001 (lengths in mm, angles in deg)
    cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
Cam_001  ref              0       0       0       0    0.0 |               | 0.04
Cam_002  ok             700      -0      -0     700    0.0 |    0.2  0.011 | 0.04
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).


Full details: calibration_report.txt

Saved files
  Full report
    /tmp/calibration/stereo_cli/calibration_report.txt
  Report data
    /tmp/calibration/stereo_cli/calibration_report.json
  Evaluation
    /tmp/calibration/stereo_cli/evaluation.txt
  Manifest
    /tmp/calibration/stereo_cli/calibration_manifest.json
  Browser report
    /tmp/calibration/stereo_cli/report.html

Next step
view in DS-MSP Studio:  ds-msp studio --open "/tmp/calibration/stereo_cli"
```

</div>

The terminal reports a median error of 0.04 pixels, matching Studio.

</details>

## Use the result

Use the saved lens values and relative transform to work with the two cameras together. The sample’s 700 mm distance, 0.01° turn, and estimated ±0.20 mm uncertainty describe this run; inspect the same quantities for your pair. For code integration, see [relative pose conventions](../rig/reference/pose-convention.md).

Next: [Calibrate a rig](04-rig.md).
