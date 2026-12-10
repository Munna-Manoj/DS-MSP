---
description: "Calibrate a fisheye camera from TUM-VI AprilGrid images and compare fitted parameters and residuals with a published calibration."
---

# Calibrate a real fisheye camera

Fit camera intrinsics from AprilGrid images and compare the result with TUM-VI’s published calibration. Use this worked example after learning how pixels and rays relate; for your own photos, start with the [single-camera guide](../CALIBRATE_GUIDE.md).

<figure markdown="span">
![Detected corners and the fitted model’s projections overlaid on TUM-VI frames. Inspect residuals as well as the picture when judging a calibration.](../assets/learn/calibration_reprojection.gif)
<figcaption>Detected corners and the fitted model’s projections overlaid on TUM-VI frames. Inspect residuals as well as the picture when judging a calibration.</figcaption>
</figure>

## Before you start

Complete [the repository and TUM-VI setup](README.md#setup-once), including the `[calib]` extra. Run commands from the repository root. The example uses the `dataset-calib-cam1_512_16` images and the `dataset-room1_512_16` reference calibration.

Run `python examples/03_calibrate_tumvi_aprilgrid.py`. The results below are recorded results for the documented dataset and settings, not guaranteed values for your camera or a fresh run.

## Follow the calibration pipeline

```mermaid
graph LR
    A["raw frames"] --> B["detect AprilGrid<br/>detect_aprilgrid()"]
    B --> C["3D↔2D correspondences<br/>AprilGridTarget"]
    C --> D["bundle-adjust<br/>calibrate()"]
    D --> E["compare to<br/>published reference"]
```

### Connect detections to the fitted camera

1. Detect the board corners — `ds_msp.calib.detect_aprilgrid` (the one piece that needs
   a tag backend; see the detector diagnosis below).
2. Correspond — `ds_msp.calib.AprilGridTarget` knows where every tag corner sits in 3D
   board metres, so a detected `tag_id` becomes a `(X,Y,Z) ↔ (u,v)` pair.
3. Calibrate — `ds_msp.calib.calibrate` jointly refines the 6/8 intrinsics and a pose
   per frame by Levenberg-Marquardt, using each model's analytic projection Jacobian
   (see the [camera-model API](../reference/models.md)).
4. Compare — line our `fx, fy, cx, cy, k1..k4` up against the published reference.

We calibrate a Kannala-Brandt model precisely because TUM-VI's published reference is
KB, which allows a direct comparison of parameters in the same model family.

### The code, trimmed

Here are those four steps as real, runnable code — the actual pipeline
[`examples/03_calibrate_tumvi_aprilgrid.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/03_calibrate_tumvi_aprilgrid.py)
runs, trimmed of argument parsing and print formatting:

```python
import glob, os
from ds_msp.calib import AprilGridTarget, calibrate, detect_aprilgrid
from ds_msp.io.kalibr import load_kalibr_with_resolution
from ds_msp.models import KannalaBrandtModel

CALIB_DIR = "datasets/tumvi/dataset-calib-cam1_512_16/mav0/cam0/data"
CAMCHAIN = "datasets/tumvi/dataset-room1_512_16/dso/camchain.yaml"

# 1. detect -- multi-scale by default (scales=(1, 2, 3)), so peripheral tags the
#    fisheye shrinks below a single-scale detector's size gate are still recovered.
paths = sorted(glob.glob(os.path.join(CALIB_DIR, "*.png")))
detections = detect_aprilgrid(paths, family="t36h11", min_tags=6, refine=True)

# 2. correspond -- board geometry -> (X,Y,Z world) <-> (u,v pixel) pairs.
target = AprilGridTarget(tag_rows=6, tag_cols=6, tag_size=0.088, tag_spacing=0.3)
Xs, UVs, VIs = target.build_correspondences(detections, min_corners=8)

# 3. calibrate -- a generic seed, NOT the published answer; Cauchy keeps every
#    corner but down-weights outliers instead of discarding them.
seed = KannalaBrandtModel(fx=180.0, fy=180.0, cx=256.0, cy=256.0)
result = calibrate(seed, Xs, UVs, VIs, loss="cauchy", f_scale=0.5)
model = result["model"]

# 4. compare -- against TUM-VI's own published Kalibr camchain for this camera.
published, (w, h) = load_kalibr_with_resolution(CAMCHAIN, cam="cam0")
print(model)                    # KannalaBrandtModel(fx=191.007, fy=190.994, ...)
print(published)                # KannalaBrandtModel(fx=190.978, fy=190.973, ...)
print(f"median reprojection: {result['median_px']:.3f} px")   # 0.080 px
```

The output below records a run of the complete script. The shortened code illustrates the pipeline; use the full script and its settings when comparing results.

## Read the calibration result

The transcript records a particular run on TUM-VI. Compare the statistic definitions and settings before comparing your output.

### Recorded run

<div class="termy">

```console
$ python examples/03_calibrate_tumvi_aprilgrid.py
Detecting AprilGrid in 109 frames ...
  109 usable frames, 14464 corners (6.0s)

Calibrating Kannala-Brandt from a generic seed (fx=fy=180), Cauchy loss ...
  all 14464 corners kept (none dropped); median 0.080 px, inlier RMS 0.160 px (96% within 1 px) (1.5s)

            fx        fy        cx        cy        k1        k2        k3        k4
published  190.978   190.973   254.932   256.897   0.00348   0.00072  -0.00205   0.00020
mine       191.017   191.004   254.950   256.860   0.00642  -0.00493   0.00172  -0.00059
|Δ|          0.039     0.030     0.018     0.037
```

</div>

![Reprojected corners vs detected corners](../assets/learn/calibration_reprojection.gif)

Green markers show detected corners; red markers show the fitted projections. The overlay helps locate disagreement, but the reported median does not bound every corner’s error. Inspect the residual distribution as well as the image.

### Reading the numbers

- Principal point to ~0.04 px. `cx` lands within 0.018 px; `cy` within 0.037 px.
- Focal length to ~0.02%. `fx` agrees to 0.039 px — from a single camera, against a
  reference fit with the full Basalt/Kalibr pipeline (both cameras + <abbr title="Inertial Measurement Unit">IMU</abbr>).
- The higher-order `k1`–`k4` terms differ more: they're weakly constrained and trade off
  against each other. That's why we judge the camera by reprojection error, not by staring
  at `k4`.
- The recorded median residual is 0.080 px on the observations used for fitting. This measures training fit; independent observations are needed to assess physical accuracy.
- Report the median, the inlier RMS with its threshold and retained fraction, and the full residual distribution. Large residuals still matter even when a robust loss reduces their influence.

This near-exact agreement is recent: it took multi-scale detection to recover the
wide-FOV corners that pin down focal length and distortion — see the deep-dive
[detecting every AprilGrid tag](robust_aprilgrid_detection.md).

With single-scale detection the focal agreed only to ~0.7%; the periphery is where the
constraint lives.

### Same corners, different model

The recorded Double Sphere fit has the same median residual on these corners
(0.080 px median — run the snippet above with `DoubleSphereModel(fx=180, fy=180, cx=256,
cy=256, xi=0.0, alpha=0.5)` as the seed to see it yourself).

Its focal lands elsewhere (`fx≈249.0, ξ≈0.30`) — not a bug: `fx` is model-relative (the true
paraxial focal is `fx_DS/(1+ξ) ≈ 191.1`, close to the KB focal scale).

DS parameters can be strongly correlated in a fit. Different seeds can produce different parameter values with similar sampled projections; compare those projections across the observed field rather than treating raw parameter agreement as the only criterion.

A sampled comparison of the DS and KB projections and its limits is in [are two models the same camera?](../explain/are_two_models_the_same_camera.md).
Judge a model by reprojection error, not by its raw focal.

## Diagnose a detector that finds no tags

When a visible board produces no detections, check that the tag family and border convention match the printed target.

Our first attempts with OpenCV's `aruco` AprilTag detector and `pupil-apriltags` (the
standard AprilTag-3 binding) returned 0 tags on every frame — even on frames where the
grid is large and sharp. The tags were obviously *there*. So what gives?

### Check tag-border sampling

The detectors weren't broken: a *synthetic* `tag36h11` decoded fine. The difference is the
board:

- Kalibr-style AprilGrids print each tag with a 2-cell-wide black border.
- Stock AprilTag-3 / aruco assume a 1-cell border.

The detector finds the tag's outer quad either way, but then samples the 6×6 code bits at
the wrong grid positions → every tag fails its checksum → silently dropped. Zero detections,
no error message.

The fix is a detector that matches the board: the pure-Python
[`aprilgrid`](https://github.com/powei-lin/aprilgrid) package, which *defaults to Kalibr's
2-cell border*. One line changes, and detection jumps from 0 to ~15–33 tags per frame.

### The off-centre problem

But that's only half the battle — off-centre boards still lose most of their tags (a
fully-visible corner board can drop to 4 of 36), because the fisheye shrinks peripheral tags
below the detector's size gate.

Those are the wide-FOV corners that constrain the distortion, so losing them is exactly what
kept the focal at ~0.7% instead of ~0.02%.

The fix — *multi-scale detection* plus two subpixel/pixel-centre subtleties that decide
whether the recovered corners *help or hurt* — is its own deep-dive:
[detecting every AprilGrid tag](robust_aprilgrid_detection.md).

It's why this capstone now uses `scales=(1, 2, 3)` by default and lands on the published
numbers near-exactly.

### Check the board convention

The lesson isn't "use library X." It's: when a detector returns nothing on data you can
see is valid, suspect a layout/convention mismatch, not your eyes — and confirm it the way
we did.

Check that the *same* detector succeeds on a synthetic tag and fails on a 2-border one.
(`blackTagBorder = 2` is the default in Kalibr's own `GridCalibrationTargetAprilgrid` — this
is exactly how the official benchmark detected the same board.)

### Refine corners and choose a loss

The recorded experiment also uses corner refinement and a robust loss:

- Subpixel refinement. The raw detector localizes corners to ~1 px; `cv2.cornerSubPix`
  sharpens them to the underlying intensity edge (median reprojection ~0.6 px → ~0.08 px) —
  done *at the scale each tag was detected*, per the [detection deep-dive](robust_aprilgrid_detection.md).
- A robust loss, not a hard cut. A few peripheral corners are still mis-localized
  (curved-lens tags where `cornerSubPix` grabs the wrong edge) and would drag a plain L2 fit.
- We don't *drop* them: we calibrate with a Cauchy loss that keeps every corner but
  down-weights large residuals continuously (`calibrate(..., loss="cauchy", f_scale=0.5)`).
  This preserves the observations while reducing the influence of large residuals. The [loss comparison](robust_losses_and_evaluation.md) reports cases where hard rejection gives better focal agreement; there is no universal winner.
- This has its own [learning-by-doing page](robust_losses_and_evaluation.md) with the
  <abbr title="Iteratively Reweighted Least Squares">IRLS</abbr> math and a runnable
  hard-reject-vs-robust comparison (`examples/04`) — including how to interpret median, inlier RMS, and all-corner RMS together.

## Locate the calibration implementation

The capstone adds two small modules that mirror the rest of the library — terse core,
heavy dependencies isolated at the edge:

| Module | Depends on | Role |
|---|---|---|
| [`ds_msp/calib/targets.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/targets.py) | numpy only | `AprilGridTarget`: board geometry + correspondence assembly. Pure, unit-tested without any image. |
| [`ds_msp/calib/detect.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/detect.py) | OpenCV + `aprilgrid` (optional) | the *only* place that touches a tag backend; lazily imported so `import ds_msp` never needs it. |
| [`ds_msp/calib/bundle.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/bundle.py) | scipy + the model contract | the model-agnostic LM optimizer; calibrates *any* `CameraModel`, with `loss=`/`f_scale=` for robust kernels. |

`detect_aprilgrid` is exposed through a lazy `__getattr__`, and `aprilgrid` lives in the
`[calib]` optional extra.

Install the core lean; opt into the detector only when you calibrate from real images.
That's the "layer it, don't blend it" rule the whole repo follows.

## Try it yourself

1. Run with `--stride 2` (more frames). Does `fx` tighten toward 191? More wide-angle
   coverage constrains focal length better.
2. Calibrate `cam1` instead of `cam0` and compare to that camera's published row in the
   camchain — the two stereo lenses differ slightly.
3. Turn off subpixel refinement (`refine=False` in `detect_aprilgrid`) and watch the median
   climb. Then switch the Cauchy loss back to plain `loss="linear"` and watch `fx` drift away
   from 191.

   Compare the results with the [loss and evaluation lesson](robust_losses_and_evaluation.md).

## Beyond one camera: the stereo rig

A rig has a second number that matters just as much as the intrinsics — the rigid transform
between the two cameras. Because TUM-VI's `cam0` and `cam1` are hardware-synced, each
instant sees the *same* board from both:

![Synchronized stereo views of the AprilGrid](../assets/learn/stereo_pair.gif)

Calibrate each camera, compose the per-frame board poses, and you recover the stereo extrinsic
`T_cam1_cam0` — matching TUM-VI's published transform to 0.062° rotation and 0.22 mm
translation (~0.2% of the baseline, `--stride 8`).

That's the next step up: see the [stereo extrinsics chapter](stereo_extrinsics_calibration.md)
and run `python examples/06_stereo_extrinsics_tumvi.py --stride 8`.

For the geometry behind the next experiment, revisit [projection validity](03_projection_validity.md). Planned material is listed in the [roadmap](../ROADMAP.md).
