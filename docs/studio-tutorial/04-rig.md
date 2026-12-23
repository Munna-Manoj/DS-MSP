---
description: "Calibrate a camera rig in DS-MSP Studio and review the lenses, relative poses, and run decision."
---

# Calibrate a camera rig

A rig calibration places every camera in one coordinate frame. In the five-camera example, you’ll check how shared views of a board connect the cameras, then find the pair with the greatest estimated uncertainty.

Prepare the following inputs before starting Studio.

- One folder of board photos per camera, inside a parent folder. The five-camera sample uses `Cam_001` to `Cam_005`.
- Each camera’s images use one resolution. Photos taken at the same moment carry the same file name in every folder.
- The size of one printed square, measured with a ruler.

The five-camera example uses 99 images per camera of a 5 × 5 ChArUco board with 0.192 m squares. Enter your own square size. It sets the physical scale of every reported distance.

Check the file names before loading the parent folder. Matching names tell Studio which images belong to the same instant. A moving board in mistimed photos can look like a change in camera position.

<details class="field-guide" markdown="1">
<summary>Can every camera reach the reference?</summary>

A solid line joins cameras that saw the board at the same time. In **Full capture**, follow camera 4 through camera 3 to the reference camera, camera 0. Choose **Disconnected** to see the effect of losing the last shared views. Without a path back to the reference, the photos can still describe the lens but cannot place that camera in the rig.

<div data-field="links"></div>

</details>

## Step 1: Open New calibration

[Install and start Studio](index.md#install-and-start-studio), then click **New calibration**.

![The New calibration tab in the top bar](../assets/studio/guide/rig/01-new-calibration.webp){ .shot }

## Step 2: Choose My photos

![The My photos card on the New calibration page](../assets/studio/guide/rig/02-my-photos.webp){ .shot }

## Step 3: Pick the photo folder

Click **Choose the photo folder**, paste the folder path <span class="mk">1</span>, press **Go**, then click **Use this folder** <span class="mk">2</span>.

![The folder dialog listing the camera folders, with the Use this folder button](../assets/studio/guide/rig/03-use-this-folder.webp){ .shot }

Confirm that the counts match your input folders. The sample says **Found 5 cameras and 495 photos** <span class="mk">1</span>, then click **Next: Board** <span class="mk">2</span>.

![Found 5 cameras and 495 photos, and the Next: Board button](../assets/studio/guide/rig/04-photos-found.webp){ .shot }

## Step 4: Describe the board

Click **Find the board in my photos**. Check the square count <span class="mk">1</span>, then type the size of one square and pick the unit <span class="mk">2</span>.

![5 squares across and down, square size 0.192 metres](../assets/studio/guide/rig/05-board-size.webp){ .shot }

The example reports **The board was found in 20 of 90 sample photos**. That counts photos. The **16 of 16 corners found** label counts the four rows of four interior corners in an individual detection.

![The board found in 20 of 90 sample photos, 16 of 16 corners in each of the five cameras](../assets/studio/guide/rig/06-board-check.webp){ .shot }

Click **Next: Lenses**.

## Step 5: Measure the lenses

Click **Measure my lenses**.

![The Measure my lenses button](../assets/studio/guide/rig/07-measure-lenses.webp){ .shot }

Check that every lens was measured. The sample says **Measured 5 of 5 lenses**, with an estimated field of view of **about 60° across**. Its cameras use **Standard lens**.

![Measured 5 of 5 lenses, they see about 60 degrees across](../assets/studio/guide/rig/08-lenses-measured.webp){ .shot }

Click through these three steps:

- **Next: Doubtful results**
- **Next: More settings**
- **Next: Name and start**

Keep the default settings for your first run. Review any doubtful results before starting.

## Step 6: Name it and start

Type a name <span class="mk">1</span> and click **Start calibration** <span class="mk">2</span>.

![The name rig_demo and the Start calibration button](../assets/studio/guide/rig/09-name-and-start.webp){ .shot }

## Step 7: Open the result

The job page shows progress. When it ends, read your run’s decision and any recommended action. The sample says **Proceed: every check passed** and **Result: typical error 0.04 px, 95% under 0.11 px** <span class="mk">2</span>, then click **Open the result** <span class="mk">1</span>.

![Proceed: every check passed, Result: typical error 0.04 px, 95% under 0.11 px, and the Open the result button](../assets/studio/guide/rig/10-job-done.webp){ .shot }

## Step 8: Read the verdict

A green verdict means the enabled checks passed. The example reports **Your rig is calibrated** for 5 of 5 cameras. Half the predicted board corners land within 0.04 pixels of the detections and 95% land within 0.11 pixels. **Moments used 95** counts the synchronized sets of photos used in the fit.

![Your rig is calibrated, 5 of 5 cameras ready, typical error 0.04 px, 95% under 0.11 px](../assets/studio/guide/rig/11-result-verdict.webp){ .shot }

## Step 9: Look at the rig in 3D

Open the tab **The rig in 3D**. Click a camera <span class="mk">1</span> to measure from the reference camera to it. The sentence at <span class="mk">2</span> reads **Cam_004 is 1.00 m from Cam_001, turned 14.98°**.

![The rig in 3D tab with the 3D view and the distance sentence marked](../assets/studio/guide/rig/12-rig-3d.webp){ .shot }

<span id="step-10-check-how-well-the-cameras-agree"></span>

## Step 10: Check the estimated uncertainty

Open **All the numbers**. The table lists all 10 camera pairs, weakest first. The weakest is **Cam_003 and Cam_005**, **at least ±0.055°** and **at least ±2.51 mm**.

![How well cameras agree table with the weakest pair marked](../assets/studio/guide/rig/13-camera-links.webp){ .shot }

The estimates describe how precisely these photos constrain the relative camera positions and orientations. The actual error can be larger. Use [a second capture](../rig/tutorial/07-validate.md) to check repeatability.

The result folder holds the lens values and camera positions in `calibrated_cameras_data.yml`, one lens file per camera in `lensinfo/`, and `calib_param.yml`, the settings Studio used.

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

Run the saved settings without the browser. Here `save_path` is pointed at a new folder, because a folder that holds a result is [never written into again](../rig/reference/output-files.md#a-folder-that-holds-a-result). `--again` calibrates although Studio has [already calibrated](../rig/reference/output-files.md#already-calibrated-photos) these photos with these settings; without it the command shows the Studio result and runs nothing:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config rig_demo/calib_param.yml --set save_path=/tmp/calibration/rig_cli/ --again
DS-MSP | Rig calibration
  Configuration: rig_demo/calib_param.yml
[front-end] calibrated 5 cameras
[groups] 1 group(s): [[0, 1, 2, 3, 4]]
  BA: rms 0.1978px iters=17 intr=fixed sparse kernel=huber
  BA: rms 0.0795px iters=8 intr=fixed sparse kernel=huber
  BA: rms 0.0577px iters=1 intr=free sparse kernel=cauchy

Capture: calib_param.yml
  Cameras: 5 calibrated / 5 configured
  Boards:  1
  Camera Cam_001: radtan
  Camera Cam_002: radtan
  Camera Cam_003: radtan
  Camera Cam_004: radtan
  Camera Cam_005: radtan

DS-MSP rig evaluation  --  rig_demo

RESULT: PROCEED
  Cameras besides reference: 4 ok, 0 to check, 0 to fix

What to do
  nothing: the calibration can be used as it is

Accuracy
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  precision (1-sigma): position 0.5-1.1 mm, rotation 0.030-0.046 deg (loosest: camera Cam_005)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

Where each camera is, relative to camera Cam_001 (lengths in mm, angles in deg)
    cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
Cam_001  ref              0       0       0       0    0.0 |               | 0.05
Cam_002  ok             992      -0    -163    1005   15.0 |    0.5  0.030 | 0.04
Cam_003  ok            1908       0    -496    1971   30.0 |    0.8  0.040 | 0.04
Cam_004  ok            -992      -0    -161    1005   15.0 |    0.9  0.036 | 0.04
Cam_005  ok           -1934      -0    -509    2000   30.0 |    1.1  0.046 | 0.04
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).


Full details: calibration_report.txt

Saved files
  Full report
    /tmp/calibration/rig_cli/calibration_report.txt
  Report data
    /tmp/calibration/rig_cli/calibration_report.json
  Evaluation
    /tmp/calibration/rig_cli/evaluation.txt
  Manifest
    /tmp/calibration/rig_cli/calibration_manifest.json
  Browser report
    /tmp/calibration/rig_cli/report.html

Next step
view in DS-MSP Studio:  ds-msp studio --open "/tmp/calibration/rig_cli"
```

</div>

The terminal reports a median error of 0.04 pixels, matching Studio.

### Check it against a second capture

The result above says `repeatability: not checked`. Studio does not check a second capture yet, and its result page says **Not validated with a second capture**. The command line does.

A fit to the images shows that the data agree with themselves. A second capture of the same rig shows whether a new calibration puts the cameras in the same places. Name it in `validate_config`.

The following commands require a Bash-compatible shell and Unix tools, as described in [terminal setup](../rig/tutorial/01-install-and-data.md). They apply to the sample’s PNG files with numeric filename stems, such as `00001.png`; they do not accept arbitrary names or JPEG files. For your own data, prepare two matching capture configurations and use the validation command below rather than copying this filename-specific split.

The sample has one recording, so this run splits it: odd-numbered photos go to `session_a`, even-numbered ones to `session_b`. This is the other half of the same recording, not a new day.

The consistency check catches mistakes such as swapped cameras. It cannot show that the rig stayed fixed over time. For that, use a capture taken another day.

<div class="termy">

```console
$ for c in 1 2 3 4 5; do mkdir -p session_a/Cam_00$c session_b/Cam_00$c; done
$ for f in photos/rig/Cam_*/*.png; do n=$(basename $f .png); c=$(basename $(dirname $f)); if [ $((10#$n % 2)) -eq 1 ]; then cp $f session_a/$c/; else cp $f session_b/$c/; fi; done
$ sed -e 's#^root_path:.*#root_path: "session_a"#' -e 's#^save_path:.*#save_path: "out_a"#' rig_demo/calib_param.yml > calib_a.yml
$ sed -e 's#^root_path:.*#root_path: "session_b"#' -e 's#^save_path:.*#save_path: "out_b"#' rig_demo/calib_param.yml > calib_b.yml
$ ds-msp-calibrate-rig --config calib_a.yml --set validate_config=calib_b.yml --quiet > a.log
$ echo $?
0
$ grep "agree" out_a/calibration_report.txt
  - all 4 camera poses agree with the second capture within both sessions' uncertainty (median difference 0.0002181)  (no action)
$ ds-msp-calibrate-rig --evaluate out_a --length-unit m
DS-MSP rig evaluation  --  rig

RESULT: PROCEED
  Cameras besides reference: 4 ok, 0 to check, 0 to fix

What to do
  nothing: the calibration can be used as it is

Accuracy
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  precision (1-sigma): position 0.6-2.2 mm, rotation 0.032-0.069 deg (loosest: camera Cam_005)
  repeatability (2nd capture): 4 of 4 cameras agree, within 0.5 mm / 0.005 deg
  against independent truth: not supplied

Where each camera is, relative to camera Cam_001 (lengths in mm, angles in deg)
  Camera Cam_001  [ref]
    Position: x 0, y 0, z 0 mm
    Distance: 0 mm; turn: 0.0 deg
    Fit median: 0.05 px

  Camera Cam_002  [ok]
    Position: x 992, y 0, z -163 mm
    Distance: 1005 mm; turn: 15.0 deg
    1-sigma: 0.6 mm / 0.032 deg
    2nd capture: 0.2 mm / 0.003 deg [pass]
    Fit median: 0.04 px

  Camera Cam_003  [ok]
    Position: x 1908, y 0, z -497 mm
    Distance: 1971 mm; turn: 30.1 deg
    1-sigma: 1.1 mm / 0.045 deg
    2nd capture: 0.2 mm / 0.004 deg [pass]
    Fit median: 0.04 px

  Camera Cam_004  [ok]
    Position: x -992, y -0, z -161 mm
    Distance: 1005 mm; turn: 15.0 deg
    1-sigma: 1.2 mm / 0.060 deg
    2nd capture: 0.3 mm / 0.005 deg [pass]
    Fit median: 0.04 px

  Camera Cam_005  [ok]
    Position: x -1934, y -0, z -509 mm
    Distance: 2000 mm; turn: 30.0 deg
    1-sigma: 2.2 mm / 0.069 deg
    2nd capture: 0.5 mm / 0.002 deg [pass]
    Fit median: 0.03 px

  1-sigma: precision estimated from this capture.
  2nd pos, rot: how far the camera lands when the rig is calibrated again (repeatability);
  'fail' means the change exceeds the uncertainty of both captures.


Full details: calibration_report.txt
```

</div>

All four camera poses agree. The `repeatability` line replaces `not checked`.

The `2nd capture` line under each camera shows how far it lands in the second capture:

- Position: at most 0.5 mm.
- Rotation: at most 0.005°.

To see the check fail, swap the folders `Cam_002` and `Cam_004` in a copy of the second capture, as a wiring mistake would:

<div class="termy">

```console
$ cp -r session_b session_bad && mv session_bad/Cam_002 session_bad/tmp && mv session_bad/Cam_004 session_bad/Cam_002 && mv session_bad/tmp session_bad/Cam_004
$ sed -e 's#session_b#session_bad#' -e 's#out_b#out_bad#' calib_b.yml > calib_bad.yml
$ ds-msp-calibrate-rig --config calib_a.yml --set save_path=out_a_bad --set validate_config=calib_bad.yml --quiet > bad.log
$ echo $?
3
$ sed -n 4,5p out_a_bad/calibration_report.txt
DECISION: DO NOT USE   (exit code 3)
  cameras Cam_002, Cam_004: pose differs between the two captures beyond both sessions' uncertainty. Worst: camera Cam_002 by 30.011 deg / 1.983 (rotation d^2 1013445.0, centre d^2 113908654.3 > 19.6)
$ ds-msp-calibrate-rig --evaluate out_a_bad --length-unit m | grep -A2 "repeatability (2nd"
  repeatability (2nd capture): 2 of 4 cameras agree, within 0.9 mm / 0.013 deg
    camera Cam_004 moved 30.016 deg / 1983.5 mm between captures
    camera Cam_002 moved 30.011 deg / 1983.3 mm between captures
```

</div>

The verdict changes to DO NOT USE and the exit code to 3. The report names the two swapped folders, `Cam_002` and `Cam_004`; the other two cameras pass.

Add `validate_config` to the config file and every run is checked. The full rig tutorial covers this in [Validate](../rig/tutorial/07-validate.md).

</details>

## Use the result

Keep the report, settings, and camera files together. If the mounting changes, capture a new sequence and compare the results using [the validation walkthrough](../rig/tutorial/07-validate.md). To integrate the camera positions into software, read [the pose convention](../rig/reference/pose-convention.md).

Next: [Export LDC and LUT](06-export-ldc-lut.md).
