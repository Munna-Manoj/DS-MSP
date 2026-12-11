---
description: "Capture board photos with DS-MSP Studio guidance, review coverage, and calibrate the saved camera images."
---

# Calibrate one camera live

Capture board photos with Studio’s guidance, then calibrate the saved images. This walkthrough explains the live capture checks and how to inspect the resulting lens calibration.

You need:

- A camera attached to the computer that runs Studio.
- The printed board, and the size of one square measured with a ruler.

To try it without a camera, Studio can play a folder of photos as the camera. The screenshots use the sample folder of 58 photos of a 7 x 7 ChArUco board with 0.1 m squares.


Before the first step, [install Studio](index.md#install-and-start-studio). If it is already running and you want to change its replay option, stop it with Ctrl+C before starting it again below.

## Step 1: Start Studio

With a camera attached, run `ds-msp studio`. To replay a folder instead, add `--live-replay`:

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

Check that the detected corner count matches your board. The sample view says **36 corners** <span class="mk">1</span>. Studio checks incoming frames for the board and keeps views that add useful capture coverage.

![The live view with 36 corners found](../assets/studio/guide/live/05-board-found.webp){ .shot }

## Step 6: Watch the coverage grow

Move the board toward the suggestion under the live view.

Under **Where corners were seen**, darker squares have more corners and pale squares have none yet. Here: **81% of the image** after 10 kept views.

![Where corners were seen, 81% of the image](../assets/studio/guide/live/06-coverage-10-views.webp){ .shot }

## Step 7: Check the saved photos

**Saved photos** counts the views kept so far and lists each one with the reason it was kept. Here: **11 of 60 kept by itself**.

![Saved photos, 11 of 60 kept by itself](../assets/studio/guide/live/07-saved-photos.webp){ .shot }

## Step 8: Wait for enough views

Keep moving the board until Studio says **Enough views by every measure here**.

![The green Enough views by every measure here message](../assets/studio/guide/live/08-enough-views.webp){ .shot }

The displayed indicators are capture checks, not proof of physical calibration accuracy. Every line under **Is the capture enough?** is ticked in the sample: here a lens from the kept views at median 0.27 px, 36° of board tilt and 94% of the image covered.

![Every check ticked under Is the capture enough?](../assets/studio/guide/live/09-capture-checks.webp){ .shot }

## Step 9: Calibrate

Name the result <span class="mk">1</span> and click **Calibrate 24 photos** <span class="mk">2</span>.

![The result name field and the Calibrate button](../assets/studio/guide/live/10-calibrate.webp){ .shot }

The job page shows progress. When it ends, read the decision and any recommended action. The sample says **Proceed: every check passed** and **Result: typical error 0.28 px, 95% under 0.74 px** <span class="mk">2</span>, then click **Open the result** <span class="mk">1</span>.

![Proceed: every check passed, Result: typical error 0.28 px, 95% under 0.74 px, and the Open the result button](../assets/studio/guide/live/11-job-done.webp){ .shot }

## Step 10: Read the result

In the sample, Studio says **Your camera is calibrated**: typical error 0.28 px, 95% under 0.74 px. Here `px` means image pixels; the error measures how closely the model predicts detected board corners. Your numbers depend on your images.

The header says **Photos used 24**, matching the Calibrate button. Inspect the warnings and image previews as well as the numerical fit.

![Your camera is calibrated, typical error 0.28 px, 95% under 0.74 px, Photos used 24](../assets/studio/guide/live/12-result-verdict.webp){ .shot }

The result folder is like any other: it holds `calibrated_cameras_data.yml` and a lens file in `lensinfo/` for [export](06-export-ldc-lut.md) and [convert](08-convert.md).

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

Live capture needs a camera and the browser. The photos it saved are an ordinary folder, so calibrating them again needs no camera (the `[detect]` progress lines and the report-path lines are left out here):

<div class="termy">

```console
$ ds-msp-calibrate-rig --config live_demo_calib/calib_param.yml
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
