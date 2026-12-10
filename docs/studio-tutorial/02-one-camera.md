---
description: "Use DS-MSP Studio to calibrate one camera from board photos and inspect its lens values and diagnostic report."
---

# Calibrate one camera

Get the lens values of one camera from a folder of board photos.

Before starting, [set up Python and a virtual environment](../learn/install.md), then return here to install Studio.

You need:

- A folder of roughly 20 to 60 sharp board photos from this camera, all at the same resolution. Include different positions and tilts; image count alone does not ensure useful coverage.
- The size of one printed square, measured with a ruler.

The screenshots show 58 photos of a 7 x 7 ChArUco board with 0.1 m squares. Use your own photo count and measured board dimensions; the sample values are not required results.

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

Studio marks the corners it finds in a few sample photos. Here: **36 of 36 corners found**.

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

A green result means the enabled checks passed for this run. In the sample, the typical error is 0.31 px and 95% of detected corners have an error below 0.93 px. `px` means pixels in the image. These values measure how closely the fitted camera predicts the board observations in the input photos.



Inspect the images and warnings before using the result. A small fit error alone does not establish accuracy on a new capture; the [validation walkthrough](../rig/tutorial/07-validate.md) explains a separate check.



The result folder holds the lens values in `calibrated_cameras_data.yml`, and a lens file in
`lensinfo/` that the [export](06-export-ldc-lut.md) and [convert](08-convert.md) guides use.

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

Studio saved its settings as `calib_param.yml` in the result folder. Run that file to repeat
the calibration without the browser:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config one_camera/calib_param.yml
[front-end] calibrated 1 camera
[groups] 1 group(s): [[0]]
  BA: rms 0.4904px iters=19 intr=fixed sparse kernel=huber
  BA: rms 0.4904px iters=1 intr=fixed sparse kernel=huber
  BA: rms 0.4777px iters=1 intr=free sparse kernel=cauchy
=== calib_param.yml: 1 camera, 1 board, 1 calibrated ===
per-camera model: {0: 'kb'}

DS-MSP rig evaluation  --  one_camera

RESULT: PROCEED   (0 cameras besides the reference: 0 ok, 0 to check, 0 to fix)

Where each camera is, relative to camera 0 (lengths in mm, angles in deg)
cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
  0  ref              0       0       0       0    0.0 |               | 0.31
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).

Accuracy
  fit to the images:  median 0.31 px, 95% 0.93 px over all cameras
  precision: not applicable (one camera, no pose relative to another camera)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

What to do
  nothing: the calibration can be used as it is

Full details: calibration_report.txt

interactive report: /tmp/calibration/one_camera/report.html  (open in any browser, no server needed)
report saved: /tmp/calibration/one_camera/calibration_report.txt  +  /tmp/calibration/one_camera/calibration_report.json  +  /tmp/calibration/one_camera/evaluation.txt
run manifest: /tmp/calibration/one_camera/calibration_manifest.json
view in DS-MSP Studio:  ds-msp studio --open "/tmp/calibration/one_camera"
```

</div>

</details>

## Use the result

Keep the result folder so you can reload the calibration and inspect its report later. Continue with an [LDC mesh or LUT](06-export-ldc-lut.md) for hardware, or a [conversion](08-convert.md) to the camera model your software expects. Here 58 photos gave a typical error of 0.31 px.

Next: [Calibrate a stereo pair](03-stereo.md).
