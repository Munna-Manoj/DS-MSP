---
description: "Use DS-MSP Studio to calibrate one camera from board photos and inspect its lens values and diagnostic report."
---

# Calibrate one camera

Studio fits a lens to photographs of a printed board. The distance in pixels between a detected corner and the model’s prediction is the **reprojection error**.

<div data-optics="error"></div>

Select **Largest error** and compare both frames. In the enlarged crop, the cyan cross marks the recorded corner and the gold ring marks the prediction. The gap is measured in original image pixels.

| Frame | Median error | Largest error |
|---|---:|---:|
| 01 | 0.289 pixels | 1.031 pixels |
| 02 | 0.484 pixels | 1.725 pixels |

For this exercise we held the [bundled lens parameters](https://github.com/Munna-Manoj/DS-MSP/blob/main/test_config.json) fixed and fitted the board pose separately to each frame’s 30 corners. These errors describe the fit to those same observations. A larger gap tells you where to inspect the image. It cannot identify the cause on its own.

<details class="field-guide" markdown="1">
<summary>How can a lens choice move the predicted corners?</summary>

Keep the second board photo fixed. Change the focal scales to spread the predictions away from the image center or bring them closer together. Reset the slider, then move the principal point, the pixel where the camera’s forward axis meets the image. The predictions shift together.

<div data-field="lens"></div>

</details>

## Calibrate your own camera

The walkthrough uses a different set of photographs. Studio now estimates the lens from all the views together. Include views near the edges so the fit also depends on what the lens does there.

Before starting, [set up Python and a virtual environment](../learn/install.md), then return here to install Studio.

You need:

- A folder of roughly 20 to 60 sharp photos from one camera at one resolution. Vary the board’s position and tilt.
- The size of one printed square, measured with a ruler.

The screenshots show 58 photos of a 7 × 7 ChArUco board with 0.1 m squares. Enter the dimensions of your own board.

## Step 1: Start Studio

<div class="termy">

```console
$ pip install "ds-msp[ui]"
$ ds-msp studio
DS-MSP Studio: http://127.0.0.1:8765/?token=...
Press Ctrl+C to stop.
```

</div>

Studio opens in your browser. Click **New calibration**.

![The New calibration tab in the top bar](../assets/studio/guide/one/01-new-calibration.webp){ .shot }

## Step 2: Choose My photos

![The My photos card on the New calibration page](../assets/studio/guide/one/02-my-photos.webp){ .shot }

## Step 3: Pick the photo folder

Click **Choose the photo folder**.

![The Choose the photo folder button](../assets/studio/guide/one/03-choose-folder.webp){ .shot }

Paste the folder path <span class="mk">1</span>, press **Go**, then click **Use this folder** <span class="mk">2</span>.

![The folder dialog with the path typed in and the Use this folder button](../assets/studio/guide/one/04-use-this-folder.webp){ .shot }

Check the detected camera and photo counts <span class="mk">1</span>. They should match the folder you selected; this example reports **Found 1 camera and 58 photos**. Then click **Next: Board** <span class="mk">2</span>.

![Found 1 camera and 58 photos, and the Next: Board button](../assets/studio/guide/one/05-photos-found.webp){ .shot }

## Step 4: Describe the board

Click **Find the board in my photos**. Studio reads the board type and the number of squares from your photos.

![The Find the board in my photos button](../assets/studio/guide/one/06-find-board.webp){ .shot }

Check the square count <span class="mk">1</span>. Type the size of one square and pick the unit <span class="mk">2</span>.

![7 squares across and down, square size 0.1 metres](../assets/studio/guide/one/07-board-size.webp){ .shot }

Inspect the markers on the photo. A 7 × 7 board has six interior intersections in each direction, so a complete detection reads **36 of 36 corners found**.

![The board was found in all 4 sample photos, 36 of 36 corners](../assets/studio/guide/one/08-board-check.webp){ .shot }

Click **Next: Lenses**.

## Step 5: Measure the lens

Click **Measure my lenses**.

![The Measure my lenses button](../assets/studio/guide/one/09-measure-lenses.webp){ .shot }

Studio fits candidate lens models and suggests a type <span class="mk">1</span>. **Standard** and **Fisheye** describe the projection models being compared.

In this sample, the estimated field of view is 130 degrees <span class="mk">2</span>. The **Fisheye** fit has an error of 0.30 pixels; the Standard fit is 2.4 times worse. Inspect your own comparison before continuing.

![Lens type Fisheye, 130 degrees wide, this type fits at 0.30 px](../assets/studio/guide/one/10-lenses-measured.webp){ .shot }

Click through these three steps:

- **Next: Doubtful results**
- **Next: More settings**
- **Next: Name and start**

The defaults of those steps suit a first calibration.

## Step 6: Name it and start

Type a name <span class="mk">1</span> and click **Start calibration** <span class="mk">2</span>.

![The name field and the Start calibration button](../assets/studio/guide/one/11-name-and-start.webp){ .shot }

The job page shows progress. When it ends, read the decision and any corrective action. This sample reports **Result: typical error 0.31 px, 95% under 0.93 px** <span class="mk">2</span>; your values will depend on your images. Click **Open the result** <span class="mk">1</span> to inspect them.

![Proceed: every check passed, Result: typical error 0.31 px, 95% under 0.93 px, and the Open the result button](../assets/studio/guide/one/13-job-done.webp){ .shot }

## Step 7: Read the result

![Your camera is calibrated, typical error 0.31 px, 95% under 0.93 px](../assets/studio/guide/one/14-result-verdict.webp){ .shot }

Read the verdict first. In this run Studio reported **PROCEED** because all enabled checks passed. Then compare the typical gap with the larger gaps.

| Sample result | How to read it |
|---|---|
| Median of 0.31 pixels | Half the measured gaps are at or below this size. |
| 95th percentile of 0.93 pixels | About one corner in twenty has a larger gap. |

??? question "Does this guarantee the same accuracy tomorrow?"
    These measurements come from the photos used to fit the lens. Inspect the images and warnings, then [check a separate capture](../rig/tutorial/07-validate.md) to see how well the result holds up.

| Inside the result folder | Purpose |
|---|---|
| `calibrated_cameras_data.yml` | Camera parameters |
| `lensinfo/` | Lens files for [export](06-export-ldc-lut.md) or [conversion](08-convert.md) |

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

To repeat the calibration, point the command at the settings file saved in your result folder, and give it a new folder for the result: a folder that holds a result is [never written into again](../rig/reference/output-files.md#a-folder-that-holds-a-result). The last option of the command calibrates although Studio has [already calibrated](../rig/reference/output-files.md#already-calibrated-photos) these photos with these settings. Without it, the command shows the Studio result and runs nothing.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config one_camera/calib_param.yml --set save_path=/tmp/calibration/one_camera_again/ --again
DS-MSP | Rig calibration
  Configuration: one_camera/calib_param.yml
[ds-msp] one_camera: 2 files left out, not an image (e.g. calibration.xml).
[front-end] calibrated 1 camera
[groups] 1 group(s): [[0]]
  BA: rms 0.4904px iters=19 intr=fixed sparse kernel=huber
  BA: rms 0.4904px iters=1 intr=fixed sparse kernel=huber
  BA: rms 0.4777px iters=1 intr=free sparse kernel=cauchy

Capture: calib_param.yml
  Cameras: 1 calibrated / 1 configured
  Boards:  1
  Camera one_camera: kb

DS-MSP rig evaluation  --  one_camera

RESULT: PROCEED
  Cameras besides reference: 0 ok, 0 to check, 0 to fix

What to do
  nothing: the calibration can be used as it is

Accuracy
  fit to the images:  median 0.31 px, 95% 0.93 px over all cameras
  precision: not applicable (one camera, no pose relative to another camera)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

Where each camera is, relative to camera one_camera (lengths in mm, angles in deg)
       cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
one_camera  ref              0       0       0       0    0.0 |               | 0.31
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).


Full details: calibration_report.txt

Saved files
  Full report
    /tmp/calibration/one_camera_again/calibration_report.txt
  Report data
    /tmp/calibration/one_camera_again/calibration_report.json
  Evaluation
    /tmp/calibration/one_camera_again/evaluation.txt
  Manifest
    /tmp/calibration/one_camera_again/calibration_manifest.json
  Browser report
    /tmp/calibration/one_camera_again/report.html

Next step
view in DS-MSP Studio:  ds-msp studio --open "/tmp/calibration/one_camera_again"
```

</div>

</details>

## Use the result

Keep the result folder so you can reload the calibration and inspect its report later. Continue with an [LDC mesh or LUT](06-export-ldc-lut.md) for hardware, or a [conversion](08-convert.md) to the camera model your software expects. Here 58 photos gave a typical error of 0.31 px.

Next: [Calibrate a stereo pair](03-stereo.md).
