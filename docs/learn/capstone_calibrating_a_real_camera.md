---
description: "Calibrate a fisheye camera from TUM-VI AprilGrid images and compare fitted parameters and residuals with a published calibration."
---

# Calibrate a real fisheye camera

The TUM Visual-Inertial benchmark (TUM-VI) includes photographs of an AprilGrid, a printed board of individually numbered square markers. Use the measured corners to estimate the lens parameters and compare them with the published calibration.

<details class="field-guide" markdown="1" open>
<summary>Inspect the observations before fitting</summary>

Change the frame and detection scale. Look for corners near the image edge. If every detection lies near the center, even an accurate fit there tells you little about the border.

<div data-field="grid"></div>

</details>


## Prepare the TUM-VI calibration data { #before-you-start }

Complete [the repository and TUM-VI setup](README.md#setup-once), including the `[calib]` extra. Run commands from the repository root. The example uses the `dataset-calib-cam1_512_16` images and the `dataset-room1_512_16` reference calibration.

Run the full example. You will compare its fitted camera with the published calibration. For your own photographs, follow the [single-camera guide](../CALIBRATE_GUIDE.md).

~~~bash
python examples/03_calibrate_tumvi_aprilgrid.py
~~~

[Fit these TUM-VI images in two OpenCV passes](opencv_fisheye_calibration.md), compare predictions on new photographs and trace an ill-conditioned view to its first lens update.

## Follow the calibration pipeline

```mermaid
graph LR
    A["raw frames"] --> B["detect AprilGrid<br/>detect_aprilgrid()"]
    B --> C["3D↔2D correspondences<br/>AprilGridTarget"]
    C --> D["bundle-adjust<br/>calibrate()"]
    D --> E["compare to<br/>published reference"]
```

### Connect detections to the fitted camera

1. Find each numbered tag and measure the image positions of its four corners.
   If the detector finds no tags, check the printed border and detector settings below.
2. Match each image position to its known location on the board.
   The tag number and corner order identify a point in metres in the board’s coordinate system.
3. Predict where each board point should appear in each photo. The difference between the prediction and the measured pixel is the **reprojection residual**. The Levenberg–Marquardt optimizer uses model derivatives to adjust the shared lens parameters and each photo’s board pose together. See the [camera-model API](../reference/models.md) for the parameter definitions.
4. Compare the two focal lengths, the principal point and the four distortion coefficients with the published values.

TUM-VI publishes a Kannala–Brandt (KB) calibration. Fitting the same model lets you compare
each parameter directly. A different model can assign a different meaning to the same parameter name.

<span id="the-code-trimmed"></span>

### Follow the Python pipeline

The [complete calibration example](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/03_calibrate_tumvi_aprilgrid.py) includes command-line parsing and formatted output. Save the shorter version below in the repository root under the filename in this command.

~~~bash
python calibrate_example.py
~~~

```python
import glob, os
from ds_msp.calib import AprilGridTarget, calibrate, detect_aprilgrid
from ds_msp.io.kalibr import load_kalibr_with_resolution
from ds_msp.models import KannalaBrandtModel, DoubleSphereModel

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

### Recorded TUM-VI calibration output { #recorded-run }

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

Green markers show detected corners; red markers show the fitted projections. The overlay helps locate disagreement, but the reported median does not bound every corner’s error. Inspect the residual distribution as well as the image.

### Interpret parameter differences and residuals { #reading-the-numbers }

- The principal point agrees within about 0.04 px. The column differs by 0.018 px and the row by 0.037 px.
- The horizontal focal length differs by 0.039 px, about 0.02%. The example uses one camera.
  The Basalt/Kalibr reference uses both cameras and an inertial measurement unit.
- The four distortion coefficients differ more. Their effects can compensate for each other
  over the angles covered by the observations. Compare predicted pixels across the image
  before interpreting a difference in any single coefficient.
- The median residual of 0.080 px describes the observations used to fit the lens. Test the fitted camera on independent images to assess how well it predicts new observations.
- Read the root mean square (RMS) error alongside its selection rule. The reported inlier RMS of 0.160 px covers the 96% of corners within 1 px. The other corners still contributed to the fit. Inspect their errors too.

The [detection comparison](robust_aprilgrid_detection.md) reports how multi-scale detection affected coverage and parameter agreement on this dataset. More peripheral observations can improve constraints, provided their corner locations are reliable.

### Same corners, different model

The Double Sphere fit also reached a median error of 0.080 px. To repeat the comparison, initialize the model with these values.

~~~python
DoubleSphereModel(fx=180, fy=180, cx=256, cy=256, xi=0.0, alpha=0.5)
~~~

The stored horizontal focal parameter is about 249 px. For this lens, divide by one plus the axial shift to compare near-axis scales in pixels per radian. The result is close to the Kannala–Brandt slope.

$$
f_{\mathrm{eff}}=\frac{f_x}{1+\xi}\approx191.1
$$

DS parameters can be strongly correlated in a fit. Different seeds can produce different parameter values with similar sampled projections; compare those projections across the observed field rather than treating raw parameter agreement as the only criterion.

A sampled comparison of the DS and KB projections and its limits is in [are two models the same camera?](../explain/are_two_models_the_same_camera.md).
For a different model, compare image predictions at the viewing angles your application needs.

## Diagnose a detector that finds no tags

When a visible board produces no detections, check that the tag family and border convention match the printed target.

<span id="check-the-board-convention"></span>

<span id="check-tag-border-sampling"></span>

### Check the tag-border convention

The [AprilGrid package](https://github.com/powei-lin/AprilGrid) defaults to the two-cell black border used by Kalibr-style boards. A one-cell AprilTag border requires a matching detector configuration. A mismatch can leave visible tags undecoded because the detector samples the code at the wrong locations.

In the recorded investigation, changing to the matching detector recovered roughly 15–33 tags per frame. These counts depend on the images and settings; they are not expected results for every board.

Test the configured detector on a known tag with the same family and border as your printed target. Then inspect several real frames, including the image edges, before fitting a camera.

<span id="the-off-centre-problem"></span>

### Improve peripheral coverage

Small peripheral tags may need detection at a larger scale. The [AprilGrid recovery lesson](robust_aprilgrid_detection.md) explains scale-aware refinement and coordinate mapping, both of which affect corner accuracy.

This example uses `scales=(1, 2, 3)` by default. Compare coverage and residuals on your data rather than assuming that additional detections always improve the calibration.

### Refine corners and choose a loss

The recorded experiment also uses corner refinement and a robust loss:

- The raw detector locates a corner to about 1 px. Subpixel refinement uses the local intensity edge
  at the scale where the detector found the tag. The recorded median error fell from about 0.6 px
  to about 0.08 px. See the [corner refinement experiment](robust_aprilgrid_detection.md).
- Near the image edge, refinement can follow the wrong edge of a curved tag.
  A squared-error fit gives a large error considerable influence over the lens estimate.
- The Cauchy loss retains every corner and gradually reduces the influence of large errors.
  The example sets the loss scale to 0.5 px.
  The [loss comparison](robust_losses_and_evaluation.md) reports cases where hard rejection gives better focal agreement.
- Use the [worked example](robust_losses_and_evaluation.md) with the
  equations for iteratively reweighted least squares and a comparison of hard rejection with robust fitting.
  Compare the median, the inlier RMS and the RMS over all corners.

## Locate the calibration implementation

Use these modules when adapting the example to another target or application:

| Module | Responsibility |
|---|---|
| [`calib/targets.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/targets.py) | Board coordinates and correspondence assembly |
| [`detect/detect.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/detect/detect.py) | AprilGrid image detection and refinement |
| [`calib/bundle.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/bundle.py) | Calibration interface and robust-loss settings |

Install the `[calib]` extra for the optional AprilGrid detector. The [calibration API](../reference/calib.md) describes the inputs and outputs used in this pipeline.

## Compare capture and fitting settings { #try-it-yourself }

1. Run with `--stride 2` to use more frames. Compare coverage, runtime, fitted parameters, and residuals with the original run.
2. Calibrate `cam1` and compare against its own published row in the camchain.
3. Disable subpixel refinement, then separately change the loss to `linear`. Record how each change affects the fit; do not change both at once.

Use the [loss and evaluation lesson](robust_losses_and_evaluation.md) to interpret the differences.

## Beyond one camera: the stereo rig

The two TUM-VI cameras share a hardware trigger. Use the paired images above to check which tag IDs both cameras detected at the same instant.

Compose the board poses from both cameras at each synchronized timestamp. Using every eighth frame, one run differed from the published transform by 0.062° in rotation and 0.22 mm in translation, about 0.2% of the baseline.

Follow the [stereo extrinsics chapter](stereo_extrinsics_calibration.md) to inspect that comparison.

~~~bash
python examples/06_stereo_extrinsics_tumvi.py --stride 8
~~~

For the geometry behind the next experiment, revisit [projection validity](03_projection_validity.md). Planned material is listed in the [roadmap](../ROADMAP.md).
