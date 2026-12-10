---
description: "Calibrate one camera from board photos with the command-line tool and inspect its lens parameters and output files."
---

# Calibrate a single camera

Get one camera's lens values, focal length, centre and distortion, from a folder of board photos with one command.

![The board views of the sample calibration drawn through the calibrated lens](assets/studio/guide/lenspng/lens-plain.webp){ .shot }

You need:

- A flat folder of 20 to 60 photos of a ChArUco, AprilGrid or checkerboard board, all from this camera.
- The size of one printed square, measured with a ruler.
- `pip install ds-msp`. AprilGrid also needs `pip install "ds-msp[calib]"`.

The commands below run on a folder of 58 photos (2592 x 1800 fisheye, 7 x 7 ChArUco board, 0.1 m squares).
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

The run takes about 12 s on one CPU core. Check three things: **58/58** images detected, a median of **0.287 px**, and the verdict **PASS**.

The mean and rms sit above the median because a few outlying corners (max 3.735 px) are down-weighted by the robust loss. That is why the report prints the whole distribution and not one rms number.

The verdict grades the reprojection error on the images used for the fit. It does not say the lens values are physically accurate.

## Step 4: Use the exit code

| Exit code | Meaning |
|---|---|
| 0 | PASS or WARN |
| 1 | FAIL |

Two flags set the median thresholds:

- `--pass-px`: default 1.0 px.
- `--warn-px`: default 3.0 px.

With `--pass-px 0.1 --warn-px 0.2` the run above exits 1, because its median of 0.287 px is over the 0.2 px bar.

The rig command `ds-msp-calibrate-rig` exits 0, 2 or 3 for PROCEED, PROCEED_WITH_CAUTION and DO_NOT_USE, and keeps 1 for crashes and configuration errors. See [Rig decision](rig/reference/decision.md).

## Step 5: Load the camera in Python

`camchain.yaml` loads straight back into a camera you can project with:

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

The same 58 photos, one run per model with this command (training fit, px):

| Model | Median | p95 | Max | Verdict |
|---|---|---|---|---|
| `kb` | 0.287 | 0.946 | 3.735 | PASS |
| `radtan` | 0.479 | 1.304 | 474.837 | PASS |
| `eucm` | 2.239 | 5.955 | 33.071 | WARN |
| `ucm` | 3.298 | 10.914 | 77.883 | FAIL |
| `ds` | 3.299 | 10.914 | 77.881 | FAIL |

These numbers say how this command ended on this lens with its default start values. They are not a limit of any model. A FAIL names its likely causes: a wrong model, a bad start, or contaminated detections.

To pick a model by field of view, see [Choosing a model](explain/choosing_a_camera_model.md). To derive another model from this result without the photos, see [Convert from a calibration lensinfo](how-to/convert_with_lensinfo.md).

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

- Unlike `ds_msp[rig]`'s strict `Cam_001/00000.png` multi-camera folder convention, there is no naming scheme to follow.
- You can mix resolutions across separate runs, not within one run: intrinsics are for one physical camera and lens.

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
| **Checkerboard** | Narrow and mid FOV only (about 120 degrees and under) | `cv2.findChessboardCornersSB` (Duda and Frese, BMVC 2018) is not documented or benchmarked as fisheye-robust. MC-Calib has no checkerboard support, and Kalibr's docs recommend AprilGrid over it for wide lenses. See `ds_msp/detect/checkerboard.py` and [§7](#7-worked-example-and-robustness-real-data) for a measured example |

You must know the board's physical geometry (interior corner rows and cols, square size in metres) and put it in the config.

### 3. Make a config

`ds-msp-calibrate --init-config calib_config.yml` copies [`ds_msp/calib/configs/calib_config.template.yml`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/configs/calib_config.template.yml). Every field that matters:

#### Board geometry (must match your printed board)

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

| Key | Meaning |
|-----|---------|
| `camera_model` | `radtan`, `kb`, `ucm`, `eucm`, or `ds` |

See [Choosing a model](explain/choosing_a_camera_model.md) for how to pick one for your lens's FOV.

#### Inputs and outputs

| Key | Meaning |
|-----|---------|
| `images_path` | folder of calibration images |
| `pattern` | glob pattern selecting files within it (default `"*"`) |
| `save_path` | output directory (`camchain.yaml` written here); omit to skip writing a file |
| `output_format` | only `kalibr` is supported today |
| `verbose` | live detection progress and stage banners (default `true`); `--quiet` sets it to `false` |

#### Optional exports

| Key | Meaning |
|-----|---------|
| `lensinfo` | write `lensinfo.dsl` next to `camchain.yaml` (default `true`); `--no-lensinfo` turns it off |
| `lensinfo_png` | also write `lens.png` (default `true`) |
| `lensinfo_png_qr` | add QR codes to `lens.png`, so a screenshot or resized copy still decodes (default `false`) |
| `ldc.enabled`, `ldc.output_dir`, `ldc.output_width`, `ldc.output_height`, `ldc.downsample_factor`, `ldc.balance`, `ldc.overwrite` | TI LDC mesh export, off by default. `output_dir` defaults to `ldc` under `save_path`; width and height `0` mean the calibrated image size; `downsample_factor: 4` puts a mesh node every 16 output pixels; `balance` 0 keeps the widest view and 1 crops tightest. See [Export a TI LDC mesh](how-to/export_ldc_mesh.md) |
| `isaac_lut.enabled`, `isaac_lut.output_dir`, `isaac_lut.texture_width`, `isaac_lut.texture_height`, `isaac_lut.overwrite` | Isaac Sim lens LUT bundle, off by default. `output_dir` defaults to `isaac_lut` under `save_path`; texture size `0` means the calibrated image size. See [Export an Isaac Sim camera LUT](how-to/export_isaac_sim_lut.md) |

#### Bundle-adjustment tuning

| Key | Meaning |
|-----|---------|
| `robust` | robust loss kernel: `cauchy` (default), `huber`, `geman_mcclure`, `barron`, `none` |
| `robust_scale` | `"auto"` or a fixed float |
| `gnc` | graduated non-convexity (more robust to heavy outlier contamination, slower) |
| `multi_start` | try multiple focal-length starting points (default `true`) |
| `n_restarts` | number of multi-start attempts (default 4) |
| `seed` | random seed for the multi-start (default 0) |
| `max_nfev` | maximum solver function evaluations per fit (default 200) |

Relative paths (`images_path`, `save_path`) resolve against the **config file's** directory.

Override any value on the CLI without editing the file:

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --set board.rows=7 --set camera_model=eucm
```

</div>

### 4. What the run does, and one-off flags

1. **Detect** the configured board in every image (live per-image progress on a TTY).
2. **Seed** a from-scratch pinhole `K` from the detected correspondences.
3. **Bundle-adjust** the chosen model's intrinsics against every detected view, robustly.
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

With `--ldc --isaac-lut` on the config above, the run also prints:

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet --ldc --isaac-lut
...
wrote Isaac LUT manifest results/isaac_lut/kb_2592x1800_1f973521c7ca_isaac_lut.json
wrote LDC mesh results/ldc/cam0_ldc.json (worst mesh error 0.131 px)
```

</div>

### 5. Detection front end and backend

Every board type is a different way to turn images into 2D-3D correspondences (`ds_msp.calib.board.Board.detect() -> List[Observation]`). The bundle-adjustment backend (`ds_msp.calib.bundle.calibrate`) that fits the chosen camera model does not know which board produced them.

- **ChArUco** supports multiple simultaneous board definitions with no fusion machinery: single-camera calibration only needs independent *views* of a *known* pattern. That differs from `ds_msp[rig]`'s multi-board rigid-object fusion, a harder problem where many boards fixed to each other are seen by many cameras and share one 3D point cloud.
- **AprilGrid** has the same shape: one grid sighting per image becomes one observation.
- **Checkerboard** is single-board only in this release. See [§7](#7-worked-example-and-robustness-real-data) for a measured limit on wide-FOV fisheye.

See [ADR-0009](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0009-board-protocol.md) for the design rationale.

### 6. Troubleshooting

| Symptom | Likely cause and fix |
|---------|--------------------|
| "no images directory given" | neither `images_path` (config) nor the CLI's positional argument was set |
| "no board detected in any of the given images" | wrong `board.rows` or `board.cols` (interior corners, not squares), wrong `board.type` for the physical board, or the images do not show the board |
| Low detection yield with `board.type: checkerboard` on a wide lens | expected, see [§2](#2-prepare-your-data) and [§7](#7-worked-example-and-robustness-real-data); switch to `charuco` or `aprilgrid` |
| `cv2.error` about `markerLength` or `squareLength` | `board.length_marker` conflicts with `board.square_size`: leave it unset for the `0.75x` default, or set it below `square_size` |
| Wrong real-world scale | `board.square_size` must be the **physically measured** square size |
| Silence live progress (CI logs) | `--quiet`, or `verbose: false` in the config |

### 7. Worked example and robustness (real data)

On a real 58-image, 2592 x 1800 fisheye capture (an MC-Calib-style dataset, not included in this repo), the same physical ChArUco board was calibrated with the KB model by reading its ArUco markers, and again as a plain 6 x 6 checkerboard that ignores the markers.

| Board | Model | Images detected | Observations | RMS px | Median px | p95 px | Max px |
|---|---|---|---|---|---|---|---|
| ChArUco | KB | 58/58 | 1954 | 0.506 | 0.287 | 0.946 | 3.74 |
| Checkerboard | KB | 0/58 | 0 | not available | not available | not available | not available |

Both rows were run on the current code with OpenCV 5.0.0. An earlier run on the same images detected 11 of 58 frames with the checkerboard detector, and 0 of 58 now.

Plain checkerboard detection is unreliable on this wide-FOV lens, and the embedded ArUco markers occupy some of the checkerboard's own squares. The checkerboard result also depends on the OpenCV build, so check the detection yield on your own images before relying on it.

On this capture the ChArUco fit is lower than MC-Calib's own reprojection error for this camera:

| Statistic | This fit | MC-Calib reference |
|---|---|---|
| Median | 0.287 px | 0.481 px |
| Mean | 0.371 px | 0.593 px |

The reference comes from `extra_yamls/reprojection_error_data.yml`. The RMS of 0.506 px and the maximum of 3.74 px come from a few outlying corners that the Cauchy loss down-weights.

An earlier version of this page also listed the removed DS+ model. Its lower single-camera error did not carry over to a rig, because its tilt terms absorb camera rotation ([ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)).

### See also

- [`calib_config.template.yml`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/configs/calib_config.template.yml): the annotated base config
- [ADR-0009](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0009-board-protocol.md): the `Board` protocol design
- [Rig calibration tutorial](rig/tutorial/index.md): the multi-camera analogue (extrinsics and intrinsics, ChArUco only)
- [Studio guide: calibrate one camera](studio-tutorial/02-one-camera.md)
- [`docs/learn/`](learn/README.md): the geometry curriculum
