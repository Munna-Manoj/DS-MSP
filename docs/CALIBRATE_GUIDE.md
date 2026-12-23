---
description: "Calibrate one camera from board photos with the command-line tool and inspect its lens parameters and output files."
---

# Calibrate a single camera

Estimate one camera’s lens parameters from board photos using the terminal. The result includes a camera file you can load in Python or export to another tool.

<details class="field-guide" markdown="1">
<summary>Are empty detections a reason to start over?</summary>

In the example, select pair 276 and change the detection scale. Look at the marked corners in the photograph. If the marks miss the printed intersections, inspect your detections before fitting the lens.

<div data-field="detect"></div>

</details>

![The board views of the sample calibration drawn through the calibrated lens](assets/studio/guide/lenspng/lens-plain.webp){ .shot }

## Prepare your images and board measurements

Follow [installation](learn/install.md) first, then activate that environment. You need:

- A flat folder of 20 to 60 photos of a ChArUco, AprilGrid or checkerboard board, all from this camera at the same resolution, crop, focus, and lens settings.
- The size of one printed square, measured with a ruler.
- `pip install ds-msp`. AprilGrid also needs `pip install "ds-msp[calib]"`.

The transcripts below are recorded runs on 58 photos of a 2592 x 1800 fisheye camera and a 7 x 7 ChArUco board with 0.1 m squares. Replace the sample folder and board measurements with your own; the printed errors are examples to interpret, not acceptance targets.
To click through the same job instead, follow the [Studio guide](studio-tutorial/02-one-camera.md).

## Step 1: Write a config

<div class="termy">

```console
$ ds-msp-calibrate --init-config calib_config.yml
wrote base calib_config template to: calib_config.yml
```

</div>

The file is fully commented. [Section 3](#3-make-a-config) explains every key.

## Step 2: Describe the board and the lens

Edit these keys. `rows` and `cols` count the interior corners, where four squares meet, so a board of 7 x 7 squares has 6 x 6.

```yaml
board:
  type: charuco
  rows: 6
  cols: 6
  square_size: 0.1        # metres, as measured
camera_model: kb          # radtan | kb | ucm | eucm | ds
images_path: photos
save_path: results
```

## Step 3: Run it

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet
=== charuco / kb: 58 images, 2592x1800 ===

board: charuco   model: kb   images: 58/58 detected
     n    mean  median     p95     max     rms
----------------------------------------------
  1954   0.371   0.287   0.946   3.735   0.506

training-fit verdict: PASS  median 0.287px, p95 0.946px <= 1.00/3.00px
Physical accuracy: NOT_EVALUATED (requires independent metric validation).

wrote results/camchain.yaml
wrote results/intrinsics.json
wrote results/lensinfo.dsl (657 B)
wrote results/lens.png
```

</div>

The recorded run took about 12 s on one CPU core; your time depends on the images and hardware. Read three parts of your result: the fraction of images where the board was detected, the error distribution, and the verdict. In this sample they are 58/58 detected images, a 0.287 px median error, and `PASS`.

`median` is the middle image error; `p95` is the error below which 95% of the observations fall. Root-mean-square error (`rms`) gives large errors more weight. The maximum here is 3.735 px, so the mean and RMS describe a different part of the distribution from the median. All values are measured on the fitted observations, including those given less weight during fitting.

The verdict grades the reprojection error on the images used for the fit. It does not say the lens values are physically accurate.

## Step 4: Use the exit code

| Exit code | Meaning |
|---|---|
| 0 | PASS or WARN |
| 1 | FAIL |

Two flags set the decision thresholds. `PASS` requires the median to be at most `--pass-px` and `p95` to be at most three times that value. `WARN` uses the same pair of checks with `--warn-px`; otherwise the result is `FAIL`.

- `--pass-px`: default 1.0 px.
- `--warn-px`: default 3.0 px.

With `--pass-px 0.1 --warn-px 0.2` the run above exits 1, because its median of 0.287 px is over the 0.2 px bar.

The rig command `ds-msp-calibrate-rig` exits 0, 2 or 3 for PROCEED, PROCEED_WITH_CAUTION and DO_NOT_USE, and keeps 1 for crashes and configuration errors. See [Rig decision](rig/reference/decision.md).

## Step 5: Load the camera in Python

If you use Python, save this as `load_cam.py` beside the `results/` folder. It loads the calibration and maps two 3D points in the camera frame to image pixels:

```python
import numpy as np
import ds_msp.calib as calib

cam = calib.load_camera("results/camchain.yaml")
print(cam)
uv, valid = cam.project(np.array([[0.1, 0.05, 1.0], [0.0, 0.0, 1.0]]))
print(uv.round(2).tolist(), valid.tolist())
```

<div class="termy">

```console
$ python load_cam.py
KannalaBrandtModel(fx=997.268, fy=997.133, cx=1274.282, cy=877.881, k=[0.23338, 0.00027, -0.13741, 0.05577])
[[1373.88, 927.67], [1274.28, 877.88]] [True, True]
```

</div>

A point straight ahead (`[0, 0, 1]`) lands on the principal point.

`load_camera` works for every model the command writes with `output_format: kalibr`:

- `radtan`
- `ds`
- `ucm`
- `eucm`
- `kb`

If you need the image size too:

```python
from ds_msp.io.kalibr import load_kalibr_with_resolution

cam, (width, height) = load_kalibr_with_resolution("results/camchain.yaml")   # (2592, 1800)
```

## Step 6: Try another model

Override one key and nothing else changes:

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet --set camera_model=radtan --set save_path=results_radtan
```

</div>

The table records earlier fits on the same 58 photos, one run per model (image error in pixels). Solver defaults can change; rerun the command for a comparison with your installed version.

| Model | Median | p95 | Max | Verdict |
|---|---|---|---|---|
| `kb` | 0.287 | 0.946 | 3.735 | PASS |
| `radtan` | 0.479 | 1.304 | 474.837 | PASS |
| `eucm` | 2.239 | 5.955 | 33.071 | WARN |
| `ucm` | 3.298 | 10.914 | 77.883 | FAIL |
| `ds` | 3.299 | 10.914 | 77.881 | FAIL |

The recorded numbers show how the command ended on this lens with its default start values. They are not a limit of any model. A FAIL names its likely causes: a wrong model, a bad start, or contaminated detections.

To compare models for your data and intended use, see [Choosing a model](explain/choosing_a_camera_model.md). To derive another model from this result without the photos, see [Convert from a calibration lensinfo](how-to/convert_with_lensinfo.md).

Next: [Calibrate a camera rig](rig/tutorial/index.md), or export the result as an [LDC mesh](how-to/export_ldc_mesh.md) or an [Isaac Sim LUT](how-to/export_isaac_sim_lut.md).

---

## Single-camera command reference

Use these tables to locate output files and choose options after completing the calibration steps above.

### 1. What the command writes

| File | Contents |
|------|----------|
| `<save_path>/camchain.yaml` | Kalibr-format intrinsics: `camera_model`, `intrinsics`, `distortion_model`, `distortion_coeffs`, `resolution` ([Step 5](#step-5-load-the-camera-in-python) loads it into a `CameraModel`) |
| `<save_path>/intrinsics.json` | the lens record (`ds_msp.intrinsics.v1`): the lens, the board and detector settings, the reprojection statistics and the SHA-256 of every input image. It is marked provisional because this run has no held-out check. |
| `<save_path>/lensinfo.dsl` | the conversion-ready export, under 1 KB: about 95 representative board views plus the lens. `ds-msp convert --lensinfo lensinfo.dsl --to eucm` derives another model from it without the images, see [Convert from a calibration lensinfo](how-to/convert_with_lensinfo.md) |
| `<save_path>/lens.png` | a picture of where the board was seen, carrying the same bytes as `lensinfo.dsl` in a PNG chunk |
| console report | detection yield (images detected vs. total), the full reprojection-error **distribution** (mean/median/p95/max/<abbr title="Root Mean Square">RMS</abbr>), and a PASS/WARN/FAIL verdict |

### 2. Prepare your data

Single-camera calibration needs **one flat folder of images**, with any file names.

- Unlike the rig command’s `Cam_001/00000.png` multi-camera folder convention, there is no naming scheme to follow.
- You can mix resolutions across separate runs, not within one run: intrinsics are for one physical camera and lens.
- Other files can stay in the folder. Notes, raw or depth data and cut-off photos are left out, and one line names them with the reason. No file is moved or changed.

```
my_capture/
├── calib_0000.png
├── calib_0001.png
├── calib_0002.png
└── ...
```

Supported image formats:

- `.png`, `.jpg`, `.jpeg`
- `.bmp`, `.tif`, `.tiff`

To select a subset by glob, set `pattern` in the config or pass `--pattern` on the CLI, for example `"*.png"`.

#### The calibration target

| Board | Best for | Notes |
|---|---|---|
| **ChArUco** | Fisheye / wide-FOV (recommended default) | Marker IDs disambiguate partial and oblique views; supports **multiple simultaneous board definitions**, see `boards:` in [§3](#3-make-a-config) |
| **AprilGrid** | Fisheye / wide-FOV | Kalibr's own recommended target for exactly this case |
| **Checkerboard** | Start with narrow or moderate views; check detection on your images | The command recommends ChArUco or AprilGrid beyond about 120 degrees of field of view. That is guidance for detection, not a mathematical limit on calibration. The [recorded comparison](#7-worked-example-and-robustness-real-data) shows a failure to detect this particular wide-angle capture |

You must know the board's physical geometry (interior corner rows and cols, square size in metres) and put it in the config.

### 3. Make a config

`ds-msp-calibrate --init-config calib_config.yml` copies [`ds_msp/calib/configs/calib_config.template.yml`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/configs/calib_config.template.yml). Every field that matters:

#### Board geometry (must match your printed board)

The board description connects detected image points to their known physical positions. A wrong size changes scale; a wrong pattern can prevent detection or produce mismatched observations.

| Key | Meaning |
|-----|---------|
| `board.type` | `checkerboard` \| `charuco` \| `aprilgrid` |
| `board.rows`, `board.cols` | **interior corner** counts (checkerboard/charuco): count corners where four squares meet, not squares |
| `board.square_size` | physical square size in metres. **This sets the metric scale** of the fit |
| `board.length_marker` | (ChArUco only) inner ArUco marker length; defaults to `0.75 * square_size` if unspecified |
| `board.legacy` | (ChArUco only) `true` matches boards generated before OpenCV 4.7's marker-pattern change |
| `board.boards` | (ChArUco only) a list of `{rows, cols, square_size, length_marker}` dicts for **multiple simultaneous physical boards**: each board sighting (whichever board, in whichever image) becomes its own independent observation, no rigid-fusion setup needed |
| `board.tag_rows`, `board.tag_cols`, `board.tag_size`, `board.tag_spacing`, `board.family` | (AprilGrid only) grid geometry and AprilTag family (default `t36h11`) |

#### Camera model

The model selects the equations used to map directions to pixels. Compare fitted errors and validity in the part of the image your application uses.

| Key | Meaning |
|-----|---------|
| `camera_model` | `radtan`, `kb`, `ucm`, `eucm`, or `ds` |

See [Choosing a model](explain/choosing_a_camera_model.md) for how to pick one for your lens's FOV.

#### Inputs and outputs

The following settings locate the image folder and control the saved calibration. Relative paths resolve against the configuration file’s directory.

| Key | Meaning |
|-----|---------|
| `images_path` | folder of calibration images |
| `pattern` | glob pattern selecting files within it (default `"*"`) |
| `save_path` | output directory (`camchain.yaml` written here); omit to skip writing a file |
| `output_format` | only `kalibr` is supported today |
| `verbose` | live detection progress and stage banners (default `true`); `--quiet` sets it to `false` |

#### Optional exports

Enable only the formats your downstream application needs. The linked export guides explain their additional files and approximation checks.

| Key | Meaning |
|-----|---------|
| `lensinfo` | write `lensinfo.dsl` next to `camchain.yaml` (default `true`); `--no-lensinfo` turns it off |
| `lensinfo_png` | also write `lens.png` (default `true`) |
| `lensinfo_png_qr` | add QR codes to `lens.png`, so a screenshot or resized copy still decodes (default `false`) |
| `ldc.enabled`, `ldc.output_dir`, `ldc.output_width`, `ldc.output_height`, `ldc.downsample_factor`, `ldc.balance`, `ldc.overwrite` | TI LDC mesh export, off by default. `output_dir` defaults to `ldc` under `save_path`; width and height `0` mean the calibrated image size; `downsample_factor: 4` puts a mesh node every 16 output pixels; `balance` 0 keeps the widest view and 1 crops tightest. See [Export a TI LDC mesh](how-to/export_ldc_mesh.md) |
| `isaac_lut.enabled`, `isaac_lut.output_dir`, `isaac_lut.texture_width`, `isaac_lut.texture_height`, `isaac_lut.overwrite` | Isaac Sim lens LUT bundle, off by default. `output_dir` defaults to `isaac_lut` under `save_path`; texture size `0` means the calibrated image size. See [Export an Isaac Sim camera LUT](how-to/export_isaac_sim_lut.md) |

#### Bundle-adjustment tuning

Bundle adjustment fits the lens parameters and board pose in each image together. Start with the defaults; inspect data quality before changing solver settings.

| Key | Meaning |
|-----|---------|
| `robust` | robust loss kernel: `cauchy` (default), `huber`, `geman_mcclure`, `barron`, `none` |
| `robust_scale` | `"auto"` or a fixed float |
| `gnc` | Start with a wider robust weighting scale and reduce it during fitting. Off by default; validate any benefit on your data. |
| `multi_start` | Screen additional starts with varied model-shape parameters (default `true`). |
| `n_restarts` | number of multi-start attempts (default 4) |
| `seed` | random seed for the multi-start (default 0) |
| `max_nfev` | Solver iteration budget for each fit (default 200). |

Relative paths (`images_path`, `save_path`) resolve against the **config file's** directory.

Override any value on the CLI without editing the file:

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --set board.rows=7 --set camera_model=eucm --set save_path=results_eucm
```

</div>

### 4. What the run does, and one-off flags

1. Detect the configured board in each image; an interactive terminal shows progress.
2. Estimate starting camera and board-pose parameters from the detections.
3. Refine the lens parameters and board poses together, using the selected loss.
4. **Report** the full reprojection-error distribution plus a PASS/WARN/FAIL verdict.
5. **Write** these files to `save_path`:
   - `camchain.yaml`
   - `intrinsics.json`
   - `lensinfo.dsl`
   - `lens.png`

Without a config, flags work for a quick check:

<div class="termy">

```console
$ ds-msp-calibrate photos --board charuco --rows 6 --cols 6 --square-size 0.1 --model kb --quiet
```

</div>

| Flag | Meaning |
|------|---------|
| `--ldc` | also export a TI LDC mesh, default folder `<save-dir>/ldc` |
| `--ldc-output-dir LDC_OUTPUT_DIR` | write the LDC mesh to this directory instead |
| `--isaac-lut` | also export an Isaac Sim `OmniLensDistortionLutAPI` bundle, default folder `<save-dir>/isaac_lut` |
| `--lut-output-dir LUT_OUTPUT_DIR` | Isaac LUT directory |
| `--lut-texture-size WIDTH HEIGHT` | Isaac LUT texture size, default the calibrated image size |
| `--lut-overwrite` | replace an existing content-matched Isaac LUT bundle |
| `--no-lensinfo` | do not write `lensinfo.dsl` and `lens.png` |
| `--quiet` | silence the live detection progress, for CI logs |
| `--pass-px`, `--warn-px` | median-px verdict thresholds, defaults 1.0 and 3.0 |
| `--again` | calibrate even when these photos were [already calibrated](rig/reference/output-files.md#already-calibrated-photos) with these settings; the output folder must still hold no result |

With `--ldc --isaac-lut` on the config above, in a new folder, the run also prints the lines below. The folder `results` already holds the first run's result, which is [never replaced](rig/reference/output-files.md#a-folder-that-holds-a-result):

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet --ldc --isaac-lut --save-dir results_export
...
wrote Isaac LUT manifest results_export/isaac_lut/kb_2592x1800_3311ec1c79a7_isaac_lut.json
wrote LDC mesh results_export/ldc/cam0_ldc.json (worst mesh error 0.131 px)
```

</div>

### 5. Detection front end and backend

Every board type is a different way to turn images into 2D-3D correspondences (`ds_msp.calib.board.Board.detect() -> List[Observation]`). The bundle-adjustment backend (`ds_msp.calib.bundle.calibrate`) that fits the chosen camera model does not know which board produced them.

- **ChArUco** supports multiple simultaneous board definitions with no fusion machinery: single-camera calibration only needs independent *views* of a *known* pattern. That differs from rig calibration with several boards fixed together, where observations from multiple cameras share one rigid 3D target.
- **AprilGrid** has the same shape: one grid sighting per image becomes one observation.
- **Checkerboard** is single-board only in this release. See [§7](#7-worked-example-and-robustness-real-data) for a measured limit on wide-FOV fisheye.

See [ADR-0009](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0009-board-protocol.md) for the design rationale.

### 6. Troubleshooting

| Symptom | Likely cause and fix |
|---------|--------------------|
| "no images directory given" | neither `images_path` (config) nor the CLI's positional argument was set |
| "no board detected in any of the given images" | wrong `board.rows` or `board.cols` (interior corners, not squares), wrong `board.type` for the physical board, or the images do not show the board |
| Low detection yield with `board.type: checkerboard` on a wide lens | Inspect board visibility and settings; see [§2](#2-prepare-your-data) and [§7](#7-worked-example-and-robustness-real-data); switch to `charuco` or `aprilgrid` |
| `cv2.error` about `markerLength` or `squareLength` | `board.length_marker` conflicts with `board.square_size`: leave it unset for the `0.75x` default, or set it below `square_size` |
| Wrong real-world scale | `board.square_size` must be the **physically measured** square size |
| Silence live progress (CI logs) | `--quiet`, or `verbose: false` in the config |

### 7. Worked example and robustness (real data)

On a real 58-image, 2592 x 1800 fisheye capture (an MC-Calib-style dataset, not included in this repo), the same physical ChArUco board was calibrated with the KB model by reading its ArUco markers, and again as a plain 6 x 6 checkerboard that ignores the markers.

| Board | Model | Images detected | Observations | RMS px | Median px | p95 px | Max px |
|---|---|---|---|---|---|---|---|
| ChArUco | KB | 58/58 | 1954 | 0.506 | 0.287 | 0.946 | 3.74 |
| Checkerboard | KB | 0/58 | 0 | not available | not available | not available | not available |

Both rows are historical measurements with OpenCV 5.0.0; they are not a new validation of the current release. An earlier run on the same images detected 11 of 58 frames with the checkerboard detector, and 0 of 58 now.

Plain checkerboard detection is unreliable on this wide-FOV lens, and the embedded ArUco markers occupy some of the checkerboard's own squares. The checkerboard result also depends on the OpenCV build, so check the detection yield on your own images before relying on it.

On this capture the ChArUco fit is lower than MC-Calib's own reprojection error for this camera:

| Statistic | This fit | MC-Calib reference |
|---|---|---|
| Median | 0.287 px | 0.481 px |
| Mean | 0.371 px | 0.593 px |

The reference comes from `extra_yamls/reprojection_error_data.yml`. The RMS is 0.506 px and the maximum is 3.74 px. These statistics include corners whose influence on the fit is reduced by the Cauchy loss; they do not identify the cause of each error.

An earlier version of this page also listed the removed DS+ model. Its lower single-camera error did not carry over to a rig, because its tilt terms absorb camera rotation ([ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)).

### See also

- [`calib_config.template.yml`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/configs/calib_config.template.yml): the annotated base config
- [ADR-0009](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0009-board-protocol.md): the `Board` protocol design
- [Rig calibration tutorial](rig/tutorial/index.md): the multi-camera analogue (extrinsics and intrinsics, ChArUco only)
- [Studio guide: calibrate one camera](studio-tutorial/02-one-camera.md)
- [Learn the concepts](learn/book.md): the geometry curriculum
