---
description: "Calibrate camera intrinsics from board correspondences with a chosen DS-MSP model and inspect the fitted result."
---

<span id="calibrate-a-camera"></span>

# Calibrate a camera in Python or from a configuration

A printed board gives you known corner positions. Match those positions to pixels across several photos to estimate the lens parameters, also called **intrinsics**.

Choose a route below. For a guided example that also covers diagnostics, follow the [calibration capstone](../learn/capstone_calibrating_a_real_camera.md).

## Choose Python or a configuration file { #pick-your-recipe }

Use Python if you already have matching board points and pixels. The terminal can detect those matches directly from photos.

| Starting point | Where to begin |
|---|---|
| Existing board points and matching pixels | [Python fit](#recipe-1-generic-calibrator-any-model). Skip to step 3 for a complete example with bundled data. |
| Photos of an AprilGrid, a board of individually numbered square tags | [Python detection and fitting](#recipe-1-generic-calibrator-any-model) or the [terminal](#recipe-2-the-ds-msp-calibrate-cli-no-python) |
| Checkerboard or ChArUco photos | [Terminal calibration](#recipe-2-the-ds-msp-calibrate-cli-no-python). ChArUco uses markers to identify corners even when only part of the board is visible. |
| An existing Kalibr calibration | [Load the saved model](read_write_kalibr.md) |
| An existing Basalt calibration | Load the saved parameters directly. |

[Install DS-MSP](../learn/install.md) for checkerboard or ChArUco images. For AprilGrid detection in either route, install the extra detector in the same environment.

```bash
python -m pip install "ds-msp[calib]"
```

## Recipe 1 — generic calibrator (any model)

The [calibrator](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/bundle.py) predicts where each 3D board corner will appear in each image. It adjusts one lens model and a separate board pose for every photo to reduce the gaps between the predictions and the measured pixels. This joint fit is called **bundle adjustment**.

Follow [the source setup](../learn/README.md#setup-once) and run the examples from the repository root. Steps 1 and 2 use TUM-VI. Step 3 includes a separate checkerboard example you can run without that download.

### 1. Detect AprilGrid corners

For the [TUM-VI calibration example](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/03_calibrate_tumvi_aprilgrid.py#L92-L96), download the calibration images first.

```bash
bash scripts/download_datasets.sh tumvi
```

The [AprilGrid detector](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/detect.py) reads a list of image paths. Each retained frame gives a dictionary that maps a tag identifier to the four corner pixels of that tag.

```python
import glob
from ds_msp.calib import detect_aprilgrid

frames = sorted(glob.glob(
    "datasets/tumvi/dataset-calib-cam1_512_16/mav0/cam0/data/*.png"))
detections = detect_aprilgrid(frames, family="t36h11", scales=(1, 2, 3))
print(len(detections))            # -> number of frames that kept >= min_tags (6) tags
```

The printed number counts retained frames. A frame needs at least six detected tags with these settings. If few frames survive, inspect the detections and where they fall across the image before fitting a lens.

`detect_aprilgrid` has these requirements and defaults:

- It needs the optional `aprilgrid` backend: `pip install ds_msp[calib]`.
- It uses the 2-cell tag border expected by Kalibr-style AprilGrid boards; the detector and printed board must agree.
- `scales=(1, 2, 3)` runs a multi-pass that recovers peripheral tags the fisheye shrinks below the detector's size gate.

### 2. Build 3D↔2D correspondences

[`AprilGridTarget`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/targets.py)
holds the board geometry and turns the detections into the three lists `calibrate` consumes.
Set these to match your printed board:

- `tag_rows`, `tag_cols`: tag grid size.
- `tag_size`: tag side in metres.
- `tag_spacing`: Kalibr's gap/size ratio.

Continue with the `detections` produced in step 1. These lines are an excerpt from
[`examples/03`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/03_calibrate_tumvi_aprilgrid.py#L95-L99):

```python
# continues from step 1 (detections)
from ds_msp.calib import AprilGridTarget

target = AprilGridTarget(tag_rows=6, tag_cols=6, tag_size=0.088, tag_spacing=0.3)
X_world, keypoints, visibility = target.build_correspondences(detections)
# X_world[i]:   (Nᵢ, 3) board points, metres
# keypoints[i]: (Nᵢ, 2) detected pixels
# visibility[i]:(Nᵢ,)   bool mask of corners to use in image i
print(len(X_world), X_world[0].shape)   # -> n_kept_frames, (Nᵢ, 3)
```

`build_correspondences` marks every returned corner `True` — it only returns corners it
detected.

To exclude corners you flagged as mis-detected, replace an entry in `visibility` with your own boolean mask before calling `calibrate`.

Uniformly scaling an otherwise correct board geometry scales the recovered translations in the ideal camera model. It does not make a wrong board specification harmless: incorrect spacing, printing distortion, or a warped board can affect the fit. Measure the physical board and use the correct geometry.

### 3. Bundle-adjust from a seed model

Start the fit with an approximate camera, called the **seed model**. Its class selects the projection to fit. Its parameter values give the solver a starting point.

Two arguments control robustness:

- `loss="cauchy"` down-weights mis-detected corners instead of letting one drag the fit.
- `f_scale` is the residual scale, in pixels, where down-weighting kicks in.

The following standalone program uses the bundled checkerboard observations, with 30 corners in each of two photographs. It starts a new example. To continue with AprilGrid data, use the call after the example.

{* docs_src/how_to/calibrate_any_model/bundle_adjust.py hl[30:33] *}

<div class="termy">

```console
$ python -m docs_src.how_to.calibrate_any_model.bundle_adjust
True
0.5767
DoubleSphereModel(fx=737.946, fy=737.075, cx=951.362, cy=517.718, xi=0.2349, alpha=0.8202)
```

</div>

The first line reports solver success. The second shows a root-mean-square reprojection error of 0.5767 pixels on the fitted corners. The final line gives the fitted Double Sphere parameters.

The result dictionary contains the following entries.

- `model`: the fitted model.
- `poses`: a `(rvec, tvec)` per image.
- `rms_px` records the root-mean-square pixel error over valid corners.
- `success` reports solver termination. Check `status` for details.

The optimizer can converge to a lens that misses your accuracy target. Check the distribution of pixel errors against your application tolerance. Incorrect detections, a warped board, a poor initial estimate and a lens model that fits badly can all increase the pixel errors. See [projection validity and field of view](../explain/projection_validity_and_fov.md) if the model rejects points.

Continuing from steps 1–2 (AprilGrid correspondences) instead? The call is identical:

- Pass the three lists from `target.build_correspondences(...)`.
- Pass a seed matching your camera. For a 512×512 TUM-VI frame:

```python
from ds_msp.calib import calibrate
from ds_msp.models import KannalaBrandtModel

W, H = 512, 512
seed = KannalaBrandtModel(fx=180, fy=180, cx=W/2, cy=H/2)
result = calibrate(seed, X_world, keypoints, visibility)
```

See the exact call in
[`examples/03`, lines 104–112](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/03_calibrate_tumvi_aprilgrid.py#L104-L112).

The [capstone](../learn/capstone_calibrating_a_real_camera.md) runs the AprilGrid path end-to-end on real TUM-VI cam0 footage. It adds detection diagnostics and a check against the published YAML.

To fit a different model, swap the seed for another `ds_msp.models` class. The seed's type picks the model to fit:

- `KannalaBrandtModel(fx, fy, cx, cy)`
- `EUCMModel(fx, fy, cx, cy, alpha, beta)`

The fit enforces parameter bounds, but you must still respect the fitted model’s valid input domain; see
[Projection validity and FOV](../explain/projection_validity_and_fov.md).

## Recipe 2 — the `ds-msp-calibrate` CLI (no Python)

The [calibration command](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/cli.py) reads the board geometry and photo folder from a configuration file, detects corners, fits the camera and saves a report.

Choose a checkerboard, ChArUco board or AprilGrid. The configuration supports five [camera models](../reference/models.md).

### 1. Write and edit a config

<div class="termy">

```console
$ pip install ds-msp
$ ds-msp-calibrate --init-config calib_config.yml
wrote base calib_config template to: calib_config.yml
```

</div>

Checkerboard and ChArUco detection use OpenCV from the base install. AprilGrid detection additionally needs the `[calib]` extra listed above.

The command copies
[`calib_config.template.yml`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/configs/calib_config.template.yml)
to the requested path in your current directory. Edit these fields:

- `board.type`: the board kind.
- `board.rows`, `board.cols`: **interior** corners, not squares.
- `board.square_size`: metres. This sets the fit's metric scale.
- `camera_model`: the model to fit.
- `images_path`: your photo folder.

```yaml
board:
  type: charuco        # checkerboard | charuco | aprilgrid
  rows: 6
  cols: 6
  square_size: 0.1
  legacy: true          # only needed for boards generated before OpenCV 4.7
camera_model: kb        # radtan | ds | ucm | eucm | kb
images_path: "calibration_images_0"
save_path: "Results_dsmsp_calib_charuco"
```

### 2. Run it

The following historical transcript used that configuration on a 58-image, 2592×1800 fisheye capture of a ChArUco board with 6×6 interior corners. Your current output and fitted values may differ:

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet
=== charuco / kb: 58 images, 2592x1800 ===

board: charuco   model: kb   images: 58/58 detected
     n    mean  median     p95     max     rms
----------------------------------------------
  1949   0.372   0.286   0.963   3.768   0.509

verdict: PASS  median 0.286px, p95 0.963px <= 1.00/3.00px

wrote Results_dsmsp_calib_charuco/camchain.yaml
```

</div>

The run detected a board in all 58 photos. Half the 1,949 corner predictions were within 0.286 pixels of their detections. The 95th percentile was 0.963 pixels. Both fall below the configured limits of 1 and 3 pixels, so the report says **PASS**.

Read the verdict alongside the full error distribution. For automation, the command also reports an exit code of 0 or 1.

### 3. Load the result back

The excerpt below expects a NumPy array `points_3d` of shape `(N, 3)` containing points in the camera’s coordinate frame. To try a complete small projection program first, use [your first Python example](../learn/first-steps.md).

```python
import ds_msp.calib as calib

cam = calib.load_camera("Results_dsmsp_calib_charuco/camchain.yaml")
print(cam)
# -> KannalaBrandtModel(fx=996.099, fy=995.973, cx=1276.329, cy=876.123,
#                        k=[0.24009, -0.02803, -0.09016, 0.02923])

uv, valid = cam.project(points_3d)   # points_3d: (N, 3) camera-frame points, metres
```

`load_camera` reads the `camchain.yaml` this run just wrote and returns a ready `CameraModel`, so `cam.project(...)` works immediately. It works for every model the CLI can write.

The `robust`/`robust_scale`/`gnc` config keys are recipe 2's equivalent of recipe 1's `loss`/`f_scale` arguments: the same Cauchy-by-default robust kernel, tuned from the config.

The [CALIBRATE_GUIDE](../CALIBRATE_GUIDE.md#3-make-a-config) §3 covers:

- The full field reference.
- Why ChArUco detects the board on wide-field-of-view frames where the plain checkerboard detector does not (58 of 58 frames against 0 of 58 on this capture, OpenCV 5.0.0).
- Troubleshooting.

<details class="field-guide" markdown="1">
<summary>What if one observation is wrong?</summary>

Move one detected corner by 20 pixels. Refit the board position and orientation, then compare the errors at the other 29 corners. The simulation holds the lens fixed so you can see how changing the weight given to a bad detection affects the rest of the fit.

<div data-field="loss"></div>

</details>

## Compare calibration settings { #try-it-yourself }

Fit the same detected corners twice. The robust fit gives large errors less influence. Ordinary least squares (L2) minimizes the sum of squared errors, so a few large errors can move many predictions. Compare the typical error with the largest error.

The recorded fit shows why the choice depends on which errors matter to you. All values are in pixels.

| Fit | Mean | Median | 95th percentile | Maximum | RMS |
|---|---:|---:|---:|---:|---:|
| Cauchy | 0.372 | 0.286 | 0.963 | 3.768 | 0.509 |
| Ordinary least squares | 0.381 | 0.309 | 0.944 | 2.373 | 0.481 |

The robust fit had the smaller median. Ordinary least squares reduced the worst error and the RMS. Compare the two calibrations on separate images before deciding which to use.

To try it:

- Recipe 1: pass `loss="linear"` to `calibrate(...)` and compare `result["rms_px"]`.
- Recipe 2: run `ds-msp-calibrate --config calib_config.yml --set robust=none --set save_path=Results_ols` (a new folder: the first result is never replaced), then compare the full mean/median/p95/max/rms row against the `cauchy` run above.

<span id="related"></span>

## Continue with calibration diagnostics

- **Walk it through with diagnostics:** [calibration capstone](../learn/capstone_calibrating_a_real_camera.md).
- **Understand the parameter domain:** [Projection validity and FOV](../explain/projection_validity_and_fov.md).
- **Convert the fitted model** to another representation, or undistort images with it — see the
  other [how-to recipes](README.md).
