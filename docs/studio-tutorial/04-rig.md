# Calibrate a camera rig

Get the lens values of five cameras and where each camera sits from the others. About two minutes.

You need:

- Five folders of board photos, `Cam_001` to `Cam_005`, inside one parent folder.
- Photos taken at the same moment carry the same file name in every folder.
- The size of one printed square, measured with a ruler.

The screenshots use the sample rig: 99 photos per camera of a 5 x 5 ChArUco board with 0.192 m squares.

## Step 1: Open New calibration

Start Studio as in [Calibrate one camera](02-one-camera.md), then click **New calibration**.

![The New calibration tab in the top bar](../assets/studio/guide/rig/01-new-calibration.webp){ .shot }

## Step 2: Choose My photos

![The My photos card on the New calibration page](../assets/studio/guide/rig/02-my-photos.webp){ .shot }

## Step 3: Pick the photo folder

Click **Choose the photo folder**, paste the folder path <span class="mk">1</span>, press **Go**, then click **Use this folder** <span class="mk">2</span>.

![The folder dialog listing the camera folders, with the Use this folder button](../assets/studio/guide/rig/03-use-this-folder.webp){ .shot }

Check that Studio says **Found 5 cameras and 495 photos** <span class="mk">1</span>, then click **Next: Board** <span class="mk">2</span>.

![Found 5 cameras and 495 photos, and the Next: Board button](../assets/studio/guide/rig/04-photos-found.webp){ .shot }

## Step 4: Describe the board

Click **Find the board in my photos**. Check the square count <span class="mk">1</span>, then type the size of one square and pick the unit <span class="mk">2</span>.

![5 squares across and down, square size 0.192 metres](../assets/studio/guide/rig/05-board-size.webp){ .shot }

Studio looks for the board in sample photos of each camera. It says **The board was found in 20 of 90 sample photos**. Every camera shows **16 of 16 corners found**.

![The board found in 20 of 90 sample photos, 16 of 16 corners in each of the five cameras](../assets/studio/guide/rig/06-board-check.webp){ .shot }

Click **Next: Lenses**.

## Step 5: Measure the lenses

Click **Measure my lenses**.

![The Measure my lenses button](../assets/studio/guide/rig/07-measure-lenses.webp){ .shot }

Check that Studio says **Measured 5 of 5 lenses** and **They see about 60° across**. Every camera stays on **Standard lens**.

![Measured 5 of 5 lenses, they see about 60 degrees across](../assets/studio/guide/rig/08-lenses-measured.webp){ .shot }

Click **Next** three times to skip the doubtful-results and settings steps. Their defaults suit a first calibration.

## Step 6: Name it and start

Type a name <span class="mk">1</span> and click **Start calibration** <span class="mk">2</span>.

![The name rig_demo and the Start calibration button](../assets/studio/guide/rig/09-name-and-start.webp){ .shot }

## Step 7: Open the result

The job page shows progress. When it ends, check that Studio says **Proceed: every check passed** and **Result: typical error 0.04 px, 95% under 0.11 px** <span class="mk">2</span>, then click **Open the result** <span class="mk">1</span>.

![Proceed: every check passed, Result: typical error 0.04 px, 95% under 0.11 px, and the Open the result button](../assets/studio/guide/rig/10-job-done.webp){ .shot }

## Step 8: Read the verdict

Check that Studio says **Your rig is calibrated**: 5 of 5 cameras ready, typical error 0.04 px, 95% under 0.11 px. The header says **Moments used 95**.

![Your rig is calibrated, 5 of 5 cameras ready, typical error 0.04 px, 95% under 0.11 px](../assets/studio/guide/rig/11-result-verdict.webp){ .shot }

## Step 9: Look at the rig in 3D

Open the tab **The rig in 3D**. Click a camera <span class="mk">1</span> to measure from the reference camera to it. The sentence at <span class="mk">2</span> reads **cam03 is 1.00 m from cam00, turned 14.98°**.

![The rig in 3D tab with the 3D view and the distance sentence marked](../assets/studio/guide/rig/12-rig-3d.webp){ .shot }

## Step 10: Check how well the cameras agree

Open **All the numbers**. The table lists all 10 camera pairs, weakest first. The weakest is **cam02 and cam04**, **at least ±0.055°** and **at least ±2.51 mm**.

![How well cameras agree table with the weakest pair marked](../assets/studio/guide/rig/13-camera-links.webp){ .shot }

The result folder holds the lens values and camera positions in `calibrated_cameras_data.yml`, one lens file per camera in `lensinfo/`, and `calib_param.yml`, the settings Studio used.

## The same rig from a terminal

Run the saved settings without the browser. Here `save_path` is pointed at a separate folder so the Studio result stays as it is:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config rig_demo/calib_param.yml --set save_path=/tmp/calibration/rig_cli/
[front-end] calibrated 5 cameras
[groups] 1 group(s): [[0, 1, 2, 3, 4]]
  BA: rms 0.1999px iters=17 intr=fixed sparse kernel=huber
  BA: rms 0.0795px iters=8 intr=fixed sparse kernel=huber
  BA: rms 0.0577px iters=1 intr=free sparse kernel=cauchy
=== calib_param.yml: 5 cameras, 1 board(s), 5 calibrated ===
per-camera model: {3: 'radtan', 4: 'radtan', 1: 'radtan', 2: 'radtan', 0: 'radtan'}

DS-MSP rig evaluation  --  rig_demo

RESULT: PROCEED   (4 cameras besides the reference: 4 ok, 0 to check, 0 to fix)

Where each camera is, relative to camera 0 (lengths in board units, angles in deg)
cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
  0  ref              0       0       0       0    0.0 |               | 0.05
  1  ok               1      -0      -0       1   15.0 |    0.0  0.030 | 0.04
  2  ok               2       0      -0       2   30.0 |    0.0  0.040 | 0.04
  3  ok              -1      -0      -0       1   15.0 |    0.0  0.036 | 0.04
  4  ok              -2      -0      -1       2   30.0 |    0.0  0.046 | 0.04
  +-pos, +-rot: 1-sigma of the pose from this capture (precision).

Accuracy
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  precision (1-sigma): position 0.0-0.0 board units, rotation 0.030-0.046 deg (loosest: camera 4)
  repeatability: not checked (name a second capture in validate_config)
  against independent truth: not supplied

What to do
  nothing: the calibration can be used as it is

Full details: calibration_report.txt

interactive report: /tmp/calibration/rig_cli/report.html  (open in any browser, no server needed)
report saved: /tmp/calibration/rig_cli/calibration_report.txt  +  /tmp/calibration/rig_cli/calibration_report.json  +  /tmp/calibration/rig_cli/evaluation.txt
run manifest: /tmp/calibration/rig_cli/calibration_manifest.json
view in DS-MSP Studio:  ds-msp studio --open "/tmp/calibration/rig_cli"
```

</div>

The same typical error as Studio's result page: median 0.04 px.

## Recap

| Step | Click (or command) | You should see |
|---|---|---|
| 1 | **New calibration** | The setup page |
| 2 | **My photos** | Six setup steps |
| 3 | **Choose the photo folder**, **Use this folder** | Found 5 cameras and 495 photos |
| 4 | **Find the board in my photos**, type the square size | 20 of 90 sample photos, 16 of 16 corners |
| 5 | **Measure my lenses** | Measured 5 of 5 lenses, about 60° |
| 6 | **Start calibration** | Name rig_demo |
| 7 | **Open the result** | Result: typical error 0.04 px, 95% under 0.11 px |
| 8 | | Your rig is calibrated, 0.04 px, Moments used 95 |
| 9 | **The rig in 3D** | cam03 is 1.00 m from cam00, turned 14.98° |
| 10 | **All the numbers** | 10 pairs, weakest cam02 and cam04, at least ±0.055°, ±2.51 mm |
| terminal | `ds-msp-calibrate-rig --config rig_demo/calib_param.yml` | RESULT: PROCEED |

Next: [Export LDC and LUT](06-export-ldc-lut.md).
