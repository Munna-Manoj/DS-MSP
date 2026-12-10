---
description: "Capture board photos with DS-MSP Studio guidance, review coverage, and calibrate the saved camera images."
---

# Calibrate one camera live

Take the board photos now, with Studio showing where to hold the board next, then calibrate the saved photos.

You need:

- A camera attached to the computer that runs Studio.
- The printed board, and the size of one square measured with a ruler.

To try it without a camera, Studio can play a folder of photos as the camera. The screenshots use the sample folder of 58 photos of a 7 x 7 ChArUco board with 0.1 m squares.


Before the first step, [install and start Studio](index.md#install-and-start-studio). Keep it running in your browser. The terminal alternatives use the same installed DS-MSP environment.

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

Check that the live view says **36 corners** <span class="mk">1</span>. Studio finds the board in every frame and keeps each view that differs from the ones it kept.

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

Every line under **Is the capture enough?** is ticked: here a lens from the kept views at median 0.27 px, 36° of board tilt and 94% of the image covered.

![Every check ticked under Is the capture enough?](../assets/studio/guide/live/09-capture-checks.webp){ .shot }

## Step 9: Calibrate

Name the result <span class="mk">1</span> and click **Calibrate 24 photos** <span class="mk">2</span>.

![The result name field and the Calibrate button](../assets/studio/guide/live/10-calibrate.webp){ .shot }

The job page shows progress. When it ends, check that Studio says **Proceed: every check passed** and **Result: typical error 0.28 px, 95% under 0.74 px** <span class="mk">2</span>, then click **Open the result** <span class="mk">1</span>.

![Proceed: every check passed, Result: typical error 0.28 px, 95% under 0.74 px, and the Open the result button](../assets/studio/guide/live/11-job-done.webp){ .shot }

## Step 10: Read the result

Check that Studio says **Your camera is calibrated**: typical error 0.28 px, 95% under 0.74 px. The header says **Photos used 24**, the number on the Calibrate button.

![Your camera is calibrated, typical error 0.28 px, 95% under 0.74 px, Photos used 24](../assets/studio/guide/live/12-result-verdict.webp){ .shot }

The result folder is like any other: it holds `calibrated_cameras_data.yml` and a lens file in `lensinfo/` for [export](06-export-ldc-lut.md) and [convert](08-convert.md).

## From the command line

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

## Use case

Use case: a new camera sits on the bench and you have no photos yet. Start Studio next to it, hold the board in view, and stop when every check is ticked. Here that took 24 photos and gave a typical error of 0.28 px.

## Recap

| Step | Click | You should see |
|---|---|---|
| 1 | `ds-msp studio`, **New calibration**, **Live camera** | The live camera page |
| 2 | Your camera | one_camera, a folder of 58 images played as a camera |
| 3 | Type 7, 7, 0.1 | The board set |
| 4 | Label, name, **Start the camera** | A live view |
| 5 | | 36 corners |
| 6 | Move the board | 81% of the image |
| 7 | | 11 of 60 kept by itself |
| 8 | | Enough views by every measure here |
| 9 | **Calibrate 24 photos**, **Open the result** | Result: typical error 0.28 px, 95% under 0.74 px |
| 10 | | Your camera is calibrated, 0.28 px, Photos used 24 |

Next: [Calibrate one camera from a folder](02-one-camera.md).
