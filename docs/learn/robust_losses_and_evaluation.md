---
description: "Compare least squares, Cauchy loss, and hard rejection on calibration observations, then interpret residual statistics."
---

# Choose a calibration loss and evaluate the fit

Take one of the 30 measured corners and shift it by a few pixels. When you fit the board pose again, how far does that deliberate change move the other 29 predictions?

<details class="field-guide" markdown="1" open>
<summary>Where does a bad observation send the other corners?</summary>

Move the first observation horizontally. Keep the offset fixed as you compare three ways to fit the board pose. Give every measurement equal weight, reduce the influence of large errors or reject them outright. Watch the error on the other 29 corners.

<div data-field="loss"></div>

</details>

## Prepare the loss-comparison experiment { #before-you-start }

Complete the [camera calibration lesson](capstone_calibrating_a_real_camera.md) and [TUM-VI setup](README.md#setup-once) with the calibration extra. From the repository root, restrict detection to native scale.

~~~bash
python examples/04_robust_vs_rejection.py --scales 1
~~~

The experiment deliberately uses single-scale detections with an outlier population. Its recorded values describe that experiment; they are not a ranking that applies to every dataset.

## 1. Understand what the fit minimizes

A **residual** is the difference between a measured image position and the position the camera model predicts. Its length is the reprojection error in pixels. A corner whose error falls well outside the pattern of reliable detections is a possible **outlier**.

For corner i, the 3D point X is in camera coordinates and u is the measured pixel. The distance from its projection to u gives the error r. Plain least squares minimizes the sum of those squared errors.

$$
\min \; \sum_i r_i^2, \qquad r_i = \lVert \operatorname{project}(X_i) - u_i \rVert
$$


A 6 px error contributes 900 times as much as a 0.2 px error.

Large errors can therefore affect the fitted parameters strongly. Before changing the loss, inspect the detections, board dimensions, image coverage, and camera model. A robust loss cannot correct a wrongly specified board.

## 2. Choose how to handle outliers

Decide whether the observation should leave the fit entirely or keep contributing with less weight.

### When to reject a corner

Fit once, remove corners above a threshold, then refit. With a cutoff of one pixel, an error of 0.99 pixels stays and an error of 1.01 pixels goes. Report the threshold, the number retained and the error on held-out observations.

### When to reduce a corner’s weight

A **loss function** assigns a cost to each error. A robust loss keeps the corner in the fit while limiting how quickly its cost grows. Here rho denotes the cost of one error. The optimizer minimizes the sum of those costs.

$$
\min \; \sum_i \rho(r_i)
$$


A steep cost curve gives the optimizer a strong incentive to reduce that error.
To express the same influence as a weight w, divide the slope of the curve by the error r.

$$
w(r) = \frac{\rho'(r)}{r}
$$


At zero error use the limiting weight of one. **Iteratively reweighted least squares** updates each weight after every step.

```mermaid
graph LR
    A["compute residuals<br/>rᵢ = ‖project − observed‖"] --> B["weight each corner<br/>wᵢ = ρ'(rᵢ)/rᵢ"]
    B --> C["weighted least-squares step<br/>(analytic Jacobian)"]
    C --> A
```

### Read the weights

Use a nonnegative residual length in pixels. The Huber threshold and Cauchy scale are positive and use the same units.

**Least squares** gives every observation equal weight. Its influence grows with error.

$$
\rho(r)=\tfrac12 r^2,\qquad w(r)=1
$$

**Huber** caps the influence once the error passes the threshold.

$$
w(r)=
\begin{cases}
1 & r\leq\delta\\
\delta/r & r>\delta
\end{cases}
$$

**Cauchy** progressively reduces the influence of very large errors.

$$
\rho(r)=\tfrac12 c^2\log(1+(r/c)^2)
$$

$$
w(r)=\frac{1}{1+(r/c)^2}
$$

For a 6 px residual and a scale of half a pixel, the weight falls to about 0.007.

In the interactive exercise, the lens stays fixed while you adjust the board pose. The fit treats horizontal and vertical errors separately and uses a one-pixel scale.

Robust weighting does not identify the cause of an error. Inspect observations with large residuals even when the robust fit gives them little weight.

### Choosing the scale

Choose a scale that reflects the expected error of reliable detections. The library estimates the Cauchy scale automatically by default. To isolate the effect of the loss, the example below fixes that scale at half a pixel.

The calibration solver weights each two-dimensional corner residual as a unit. The interactive pose exercise above weights the two coordinates separately. Their fitted values answer different questions.

If you supply pixel covariances, the solver computes weights in uncertainty-normalized units and reports reprojection errors in pixels. See the [calibration API](../reference/calib.md) for the available settings.

## 3. Compare fits on the same observations

The recorded experiments below use a fixed observation set. Read each error statistic together with its inclusion rule before comparing the methods.

### Compare least squares and Cauchy

Download the TUM-VI data using the setup above. The [complete comparison program](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/04_robust_vs_rejection.py) uses identical observations for both losses.

<details markdown="1">
<summary>Read the complete two-fit excerpt</summary>

```python
import glob, os
import cv2
import numpy as np
from ds_msp.calib import AprilGridTarget, calibrate, detect_aprilgrid
from ds_msp.io.kalibr import load_kalibr_with_resolution
from ds_msp.models import KannalaBrandtModel

CAM_DIR = "datasets/tumvi/dataset-calib-cam1_512_16/mav0/cam0/data"
CAMCHAIN = "datasets/tumvi/dataset-room1_512_16/dso/camchain.yaml"

# Single-scale detection, deliberately: the multi-scale detector this library uses by
# default (see the capstone) recovers wide-FOV corners well enough that L2/Cauchy/hard-reject
# barely differ. Reverting to single-scale here reproduces a real outlier population, so the
# effect below is honestly observable, not synthesized.
ref, (W, H) = load_kalibr_with_resolution(CAMCHAIN, cam="cam0")
paths = sorted(glob.glob(os.path.join(CAM_DIR, "*.png")))[::4]
target = AprilGridTarget(6, 6, 0.088, 0.3)
dets = detect_aprilgrid(paths, family="t36h11", min_tags=6, refine=True, scales=(1,))
Xs, UVs, VIs = target.build_correspondences(dets, min_corners=8)

seed = KannalaBrandtModel(180.0, 180.0, W / 2, H / 2)
l2 = calibrate(seed, Xs, UVs, VIs, max_nfev=120, loss="linear")
cauchy = calibrate(seed, Xs, UVs, VIs, max_nfev=120, loss="cauchy", f_scale=0.5)
print(f"L2:     fx delta = {abs(l2['model'].fx - ref.fx):.2f} px")
print(f"Cauchy: fx delta = {abs(cauchy['model'].fx - ref.fx):.2f} px")
```

</details>

### Full three-way comparison

The full program also tries hard rejection. First fit with least squares. Keep only corners whose errors fall below 1 px, then fit the remaining corners with least squares again.

The transcript below is a historical recorded run, not expected output for the current solver. Initialization and solver defaults have changed; run the command to obtain results for your installed version. Use the record to practice interpreting the columns.

<div class="termy">

```console
$ python examples/04_robust_vs_rejection.py --scales 1
78 frames, 5180 detected corners. Published fx = 190.978

method                   corners     Δfx   median  inlierRMS  naiveRMS
----------------------------------------------------------------------
L2 (no robustness)     5180/5180    1.65    0.117      0.249     0.869
hard reject >1px       4677/5180    0.99    0.109      0.242     0.893
Cauchy f_scale=0.5     5180/5180    1.32    0.110      0.242     0.880
```

</div>

### Compare focal agreement and residuals separately

Hard rejection came closest to the published focal length. Least squares had the smallest root mean square (RMS) error across all corners. Those metrics answer different questions.

| Fit | Absolute focal difference | All-corner RMS |
|---|---:|---:|
| Hard rejection | 0.99 px | 0.893 px |
| Cauchy | 1.32 px | 0.880 px |
| Least squares | 1.65 px | 0.869 px |

Keep the evaluation population explicit. Comparing one method on its retained corners with another on all original corners answers different questions. Evaluate on a common observation set when comparing methods, and report which observations each method used to fit.

### Read the statistics together

- **Median:** the 50th percentile, less sensitive to extreme residuals than RMS. A minority of outliers can still move the median; its 50% breakdown point does not mean complete immunity. Here, Cauchy (0.110 px) and hard rejection (0.109 px) have similar medians.
- **Inlier RMS:** RMS below the stated threshold, here 1 px. Report the threshold and included count; a low value on a small retained subset can hide poor coverage.
- **Retained and inlier fractions:** the observations retained for fitting and the observations below an evaluation threshold are different sets. Hard rejection retained `4677/5180` corners for its refit; L2 and Cauchy used all `5180`.
- **All-corner RMS and residual plots:** show the remaining large errors, including observations down-weighted or excluded during fitting. These errors may reveal detection failures, mismatches, or poorly covered image regions.

A low inlier fraction calls for investigation of the data, threshold, model, initialization, and fitting method. No one statistic establishes calibration quality. Use independent observations when assessing whether the fitted camera generalizes.

## Compare losses and residual statistics { #try-it-yourself }

1. Repeat the native-scale run with all three detection scales. Record how many corners enter each fit.
2. Try Cauchy scales of 0.3, 0.5, 1 and 2 pixels. Compare the distributions of errors and the differences from the published focal length.
3. Repeat with Huber. Does the ranking change between focal agreement and RMS?
4. Compute the median and RMS on the 4,677 retained corners alone. Explain the difference from the RMS over all 5,180 observations.

~~~bash
python examples/04_robust_vs_rejection.py --scales 1,2,3
~~~

Return to the [capstone](capstone_calibrating_a_real_camera.md), which uses the Cauchy
fit and median/inlier reporting throughout.
