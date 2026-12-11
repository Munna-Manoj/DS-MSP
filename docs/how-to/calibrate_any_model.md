---
description: "Calibrate camera intrinsics from board correspondences with a chosen DS-MSP model and inspect the fitted result."
---

<span id="calibrate-a-camera"></span>

# Calibrate a camera in Python or from a configuration

Fit a camera’s intrinsics—the focal scales, principal point, and distortion parameters—from board observations. Choose the Python recipe when building an application, or the terminal recipe when you already have a folder of board photos.

For the model’s valid projection domain, see [Projection validity and field of view](../explain/projection_validity_and_fov.md).

For the full guided walk-through with diagnostics, see the
[calibration capstone](../learn/capstone_calibrating_a_real_camera.md).

A ChArUco board combines chessboard corners with ArUco identification markers. The marker identities help associate visible corners with board coordinates when only part of the board is seen.

What you need:

- DS-MSP installed: `pip install ds_msp`.
- Recipe 1 (AprilGrid, Python API): `pip install ds_msp[calib]` and AprilGrid footage, for example TUM-VI calib.
- Recipe 2 (`ds-msp-calibrate` CLI), checkerboard or ChArUco: real photos of your printed board. `opencv-python` ships with the base install.
- Recipe 2, AprilGrid: the same `pip install ds_msp[calib]` extra as recipe 1.


For the Python example modules on this page, follow [the source-repository setup](../learn/README.md#setup-once) and run `python -m docs_src...` from the repository root. Bundled-example programs do not require the optional TUM-VI download.

## Choose Python or a configuration file { #pick-your-recipe }

Choose by what data you have and whether you want to write Python.

| You have… | Use | Model | Detector |
| :-- | :-- | :-- | :-- |
| AprilGrid footage and want the Python API — or you already have your own 2D↔3D correspondences | [Recipe 1 — generic calibrator](#recipe-1-generic-calibrator-any-model) | any (`KannalaBrandtModel`, `DoubleSphereModel`, …) | `detect_aprilgrid` (needs `[calib]`) |
| A folder of checkerboard/ChArUco/AprilGrid images and want a config-driven run, no Python | [Recipe 2 — the ds-msp-calibrate CLI](#recipe-2-the-ds-msp-calibrate-cli-no-python) | any of the 5 models (`radtan`, `kb`, `ucm`, `eucm`, `ds`) | built-in board detectors (`ds_msp.calib.board`) |
| Only an existing Kalibr/Basalt YAML | nothing to calibrate — load it directly | as written | n/a |

## Recipe 1 — generic calibrator (any model)

[`ds_msp.calib.calibrate`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/bundle.py)
bundle-adjusts *any* `CameraModel` from 3D↔2D correspondences, using the model's analytic projection Jacobian and a robust loss. Bundle adjustment refines the camera model and every per-image pose together by minimizing total reprojection error.

You supply correspondences one of two ways: detect them from AprilGrid frames (steps 1–2
below), or build them yourself from known board geometry and call `calibrate` directly (step 3).

### 1. Detect AprilGrid corners

[`detect_aprilgrid`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/detect.py)
takes a list of image paths and returns one `{tag_id: (4, 2) pixels}` dict per kept frame. It
needs TUM-VI's calibration footage (`bash scripts/download_datasets.sh tumvi`), so this excerpt
doesn't run standalone — the real, runnable version is
[`examples/03_calibrate_tumvi_aprilgrid.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/03_calibrate_tumvi_aprilgrid.py#L92-L96):

```python
import glob
from ds_msp.calib import detect_aprilgrid

frames = sorted(glob.glob(
    "datasets/tumvi/dataset-calib-cam1_512_16/mav0/cam0/data/*.png"))
detections = detect_aprilgrid(frames, family="t36h11", scales=(1, 2, 3))
print(len(detections))            # -> number of frames that kept >= min_tags (6) tags
```

`len(detections)` is normally smaller than `len(frames)`. `detect_aprilgrid` silently drops
any frame that resolves fewer than `min_tags` (6) tags — a shorter list means some frames did not meet that threshold. Inspect detection yield and image coverage before fitting.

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

Pass a **seed model** — its type picks the model to fit, its values seed the intrinsics — plus
the three correspondence lists.

Two arguments control robustness:

- `loss="cauchy"` down-weights mis-detected corners instead of letting one drag the fit.
- `f_scale` is the residual scale, in pixels, where down-weighting kicks in.

This example builds its own correspondences from a real bundled checkerboard fixture, so it
runs standalone with no dataset download:

{* docs_src/how_to/calibrate_any_model/bundle_adjust.py hl[30:33] *}

<div class="termy">

```console
$ python -m docs_src.how_to.calibrate_any_model.bundle_adjust
True
0.5767
DoubleSphereModel(fx=737.946, fy=737.075, cx=951.362, cy=517.718, xi=0.2349, alpha=0.8202)
```

</div>

`result` is a dict with these keys:

- `model`: the fitted model.
- `poses`: a `(rvec, tvec)` per image.
- `rms_px` and `success`: described below.

Read solver status and image error separately; they are not a complete calibration acceptance test:

- `success`: whether the solver reported successful termination; also inspect `status` and the residuals.
- `rms_px`: reprojection root-mean-square error over valid corners, the same under any loss.
- This bundled example lands at `rms_px ≈ 0.58` from only two checkerboard views, using real detected corners.
- Investigate errors against your image scale and application tolerance. Possible causes include incorrect detections, board geometry, initialization, or model mismatch; a universal 1 px cutoff cannot distinguish them.

Continuing from steps 1–2 (AprilGrid correspondences) instead? The call is identical:

- Pass the three lists from `target.build_correspondences(...)`.
- Pass a seed matching your camera. For a 512×512 TUM-VI frame:

```python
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

If you have a folder of board images and don't want to write any Python,
[`ds-msp-calibrate`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/cli.py) is a
config-driven console command. It runs the same detect → bundle-adjust → report pipeline as
recipe 1.

The calibration command supports checkerboard, ChArUco and AprilGrid boards, and five models: `radtan`, `kb`, `ucm`, `eucm`, `ds`.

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

You get the same two things as recipe 1: a fitted model and a reprojection-error number. The CLI adds:

- The full error distribution: mean, median, p95, max, rms.
- A PASS/WARN/FAIL verdict whose exit code (`0`/`1`) a CI job can check directly.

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

## Compare calibration settings { #try-it-yourself }

Re-run the fit with plain L2 instead of the robust default. Predict first: with a few
mis-localized peripheral corners, does the reprojection error go up or down?

The robust kernel keeps every corner but down-weights large residuals, which typically tightens the *median*. Not every statistic moves the same way. On this exact dataset, switching to L2:

- worsens mean (0.372 → 0.381) and median (0.286 → 0.309),
- improves p95 (0.963 → 0.944), max (3.768 → 2.373), and rms (0.509 → 0.481).

In that recorded comparison, the statistics changed in different directions. Read the whole distribution on the same observation set, then evaluate separate images before deciding which calibration to use.

To try it:

- Recipe 1: pass `loss="linear"` to `calibrate(...)` and compare `result["rms_px"]`.
- Recipe 2: run `ds-msp-calibrate --config calib_config.yml --set robust=none`, then compare the full mean/median/p95/max/rms row against the `cauchy` run above.

<span id="related"></span>

## Continue with calibration diagnostics

- **Walk it through with diagnostics:** [calibration capstone](../learn/capstone_calibrating_a_real_camera.md).
- **Understand the parameter domain:** [Projection validity and FOV](../explain/projection_validity_and_fov.md).
- **Convert the fitted model** to another representation, or undistort images with it — see the
  other [how-to recipes](README.md).
