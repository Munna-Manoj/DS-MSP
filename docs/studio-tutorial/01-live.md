---
description: "Capture board photos with DS-MSP Studio guidance, review coverage, and calibrate the saved camera images."
---

# Calibrate one camera live

Use Studio’s live view to see which parts of the image still need board corners. Move the board to fill those gaps, then calibrate the camera from the views Studio saved.

For live capture, connect a camera to the computer running Studio and measure one square of the printed board with a ruler.

For practice without a camera, use a folder of board photos and the corresponding square size. Studio can replay the folder as a camera. The screenshots show a replay of 58 photos of a 7 × 7 ChArUco board with 0.1 m squares.

Before the first step, [install Studio](index.md#install-and-start-studio). If it is already running and you want to change its replay option, stop it with Ctrl+C before starting it again below.

## Step 1: Start Studio

For an attached camera, start Studio with the usual command.

```bash
ds-msp studio
```

For replay, use the command below instead. Replace the example folder with the path to your photos.

<div class="termy">

```console
$ ds-msp studio --live-replay photos/one_camera
DS-MSP Studio: http://127.0.0.1:8765/?token=...
Press Ctrl+C to stop.
```

</div>

Click **New calibration**, then **Live camera**.

![The Live camera card on the New calibration page](../assets/studio/guide/live/01-live-camera-card.webp){ .shot }

## Step 2: Choose the camera

Click your camera. Here the replayed folder is listed as **one_camera**, **a folder of 58 images played as a camera**.

![The one_camera replay camera selected](../assets/studio/guide/live/02-pick-camera.webp){ .shot }

## Step 3: Set the board

Type the squares across <span class="mk">1</span>, the squares down <span class="mk">2</span> and the size of one square <span class="mk">3</span>.

![7 squares across, 7 down, one square 0.1](../assets/studio/guide/live/03-board.webp){ .shot }

## Step 4: Label the camera and start

Type a camera label <span class="mk">1</span> and a session name <span class="mk">2</span>, then click **Start the camera** <span class="mk">3</span>.

![The camera label, the session name and the Start the camera button](../assets/studio/guide/live/04-label-and-start.webp){ .shot }

## Step 5: Hold the board in view

Count the intersections inside the outer border. A 7 × 7 board has six interior intersections across and six down, so a complete detection gives **36 corners** <span class="mk">1</span>. Studio keeps views that add coverage.

![The live view with 36 corners found](../assets/studio/guide/live/05-board-found.webp){ .shot }

<details class="field-guide" markdown="1">
<summary>Can the detector miss a board that you can see?</summary>

In the separate [AprilGrid example](../learn/robust_aprilgrid_detection.md), the detector finds no numbered square markers at the original image size in pair 276. Combine the scales to search for markers at several image sizes. Check the recovered outlines against the printed markers before counting the edge of the image as covered.

<div data-field="detect"></div>

</details>

## Step 6: Watch the coverage grow

Move the board toward the suggestion under the live view.

Under **Where corners were seen**, darker squares contain more detected corners. Aim for the pale squares where no corners have appeared. After 10 saved views, the example covers **81% of the image**.

![Where corners were seen, 81% of the image](../assets/studio/guide/live/06-coverage-10-views.webp){ .shot }

## Step 7: Check the saved photos

Open **Saved photos** to see why Studio kept each view. In the example, **11 of 60 kept by itself** means Studio selected 11 frames automatically.

![Saved photos, 11 of 60 kept by itself](../assets/studio/guide/live/07-saved-photos.webp){ .shot }

## Step 8: Wait for enough views

Keep moving the board until Studio says **Enough views by every measure here**.

![The green Enough views by every measure here message](../assets/studio/guide/live/08-enough-views.webp){ .shot }

In the example, the board reaches a tilt of 36° and covers 94% of the image across all saved views. A preliminary fit places the predicted corners a median of 0.27 pixels from the detections. These checks tell you when to try calibration. A separate capture tests whether the result repeats.

![Every check ticked under Is the capture enough?](../assets/studio/guide/live/09-capture-checks.webp){ .shot }

## Step 9: Calibrate

Name the result <span class="mk">1</span> and click **Calibrate 24 photos** <span class="mk">2</span>.

![The result name field and the Calibrate button](../assets/studio/guide/live/10-calibrate.webp){ .shot }

The job page shows progress. When it ends, read the decision and any recommended action. The sample says **Proceed: every check passed** and **Result: typical error 0.28 px, 95% under 0.74 px** <span class="mk">2</span>, then click **Open the result** <span class="mk">1</span>.

![Proceed: every check passed, Result: typical error 0.28 px, 95% under 0.74 px, and the Open the result button](../assets/studio/guide/live/11-job-done.webp){ .shot }

## Step 10: Read the result

Read **Your camera is calibrated** together with the reported errors. In the example, half of the predicted corners lie within 0.28 pixels of their detections and 95% lie within 0.74 pixels.

The header says **Photos used 24**, matching the Calibrate button. Inspect the warnings and image previews as well as the numerical fit.

![Your camera is calibrated, typical error 0.28 px, 95% under 0.74 px, Photos used 24](../assets/studio/guide/live/12-result-verdict.webp){ .shot }

The result folder is like any other: it holds `calibrated_cameras_data.yml` and a lens file in `lensinfo/` for [export](06-export-ldc-lut.md) and [convert](08-convert.md).

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

To repeat calibration without a camera, use the saved settings with a new folder for the result and `--again`, as in [One camera](02-one-camera.md#from-the-command-line). The terminal excerpt omits detection progress and the report paths.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config live_demo_calib/calib_param.yml --set save_path=/tmp/calibration/live_again/ --again
[front-end] calibrated 1 camera
[groups] 1 group(s): [[0]]
  BA: rms 0.4310px iters=12 intr=fixed sparse kernel=huber
  BA: rms 0.4309px iters=1 intr=fixed sparse kernel=huber
  BA: rms 0.4119px iters=1 intr=free sparse kernel=cauchy
=== calib_param.yml: 1 camera, 1 board, 1 calibrated ===
per-camera model: {0: 'kb'}

DS-MSP rig evaluation  --  live_demo_calib

RESULT: PROCEED   (0 cameras besides the reference: 0 ok, 0 to check, 0 to fix)

Where each camera is, relative to camera 0 (lengths in board units, angles in deg)
cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
  0  ref              0       0       0       0    0.0 |               | 0.28
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).

Accuracy
  fit to the images:  median 0.28 px, 95% 0.74 px over all cameras
  precision: not applicable (one camera, no pose relative to another camera)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

What to do
  nothing: the calibration can be used as it is

Full details: calibration_report.txt
```

</div>

</details>

## Use the result

Use the saved lens file to [export for hardware or simulation](06-export-ldc-lut.md), or [convert to another model](08-convert.md). For an accuracy check beyond the fitting images, follow [validation with a second capture](../rig/tutorial/07-validate.md).

Next: [Calibrate one camera from a folder](02-one-camera.md).
