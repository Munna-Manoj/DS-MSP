---
description: "Compare least squares, Cauchy loss, and hard rejection on calibration observations, then interpret residual statistics."
---

# Choose a calibration loss and evaluate the fit

Compare least squares, a robust loss and hard rejection when calibration observations contain outliers. This guide helps you choose an error statistic and understand what each fit preserves or discards.

## Prepare the loss-comparison experiment { #before-you-start }

Complete the [camera calibration lesson](capstone_calibrating_a_real_camera.md) and [TUM-VI setup](README.md#setup-once), including `[calib]`. Run `python examples/04_robust_vs_rejection.py --scales 1` from the repository root.

The experiment deliberately uses single-scale detections with an outlier population. Its recorded values describe that experiment; they are not a ranking that applies to every dataset.

## 1. Understand what the fit minimizes

A **residual** is the difference between a detected board corner and where the fitted camera projects that corner. Its length is the reprojection error, measured in pixels (px). An **outlier** is an observation that does not follow the error pattern of the reliable detections; a badly detected corner is one possible cause.

Plain least squares, also called L2, minimizes the sum of squared errors:

$$
\min \; \sum_i r_i^2, \qquad r_i = \lVert \operatorname{project}(X_i) - u_i \rVert
$$


Here, $X_i$ is a board point in camera coordinates, $u_i$ is its detected image position, and $r_i$ is the distance between the predicted and observed positions. A 6 px error contributes 36 to this sum; a 0.2 px error contributes 0.04. The larger error contributes 900 times as much.

Large errors can therefore affect the fitted parameters strongly. Before changing the loss, inspect the detections, board dimensions, image coverage, and camera model. A robust loss cannot correct a wrongly specified board.

## 2. Choose how to handle outliers

Hard rejection removes selected observations; a robust loss reduces their influence during optimization. Compare both choices on the same observations and report which ones were retained.

### Hard rejection: fit, drop, refit

Hard rejection is a two-pass loop: fit once, *delete* every corner with `r > τ`, refit.
The threshold makes an explicit tradeoff:

- Observations above the threshold are excluded, including any usable corners in that group.
- Nearby errors can receive different treatment: with `τ = 1 px`, a `0.99 px` corner stays and a `1.01 px` corner is removed.

Report the threshold and how many observations remain. Repeat the evaluation on observations that were not used to fit the model.

### Robust loss: reduce the influence of large errors

A robust loss keeps the eligible observations in the fit but replaces `r²` with a function `ρ(r)` that
grows more slowly for large `r`:

$$
\min \; \sum_i \rho(r_i)
$$


The derivative describes how changing a residual changes the cost. The optimizer effectively solves a weighted least
squares where each corner's weight is

$$
w(r) = \frac{\rho'(r)}{r}
$$


For $r=0$, use the limiting weight. The functions below all give a weight of 1 at zero.

The repeated weighted solve is <abbr title="Iteratively Reweighted Least Squares">IRLS</abbr>: each iteration
re-weights every corner by its *current* residual, so an outlier's pull shrinks as the fit
reveals it to be an outlier.

```mermaid
graph LR
    A["compute residuals<br/>rᵢ = ‖project − observed‖"] --> B["weight each corner<br/>wᵢ = ρ'(rᵢ)/rᵢ"]
    B --> C["weighted least-squares step<br/>(analytic Jacobian)"]
    C --> A
```

### Reading the weight functions

`w(r)` is how much that corner is allowed to influence the answer. Compare three choices:

| loss | $\rho(r)$ (small → large $r$) | weight $w(r)$ | what large outliers do |
|---|---|---|---|
| L2 | $\tfrac12 r^2$ | $1$ (constant) | full influence — they dominate |
| Huber | quadratic, then linear past $\delta$ | $\min(1,\, \delta/\lvert r\rvert)$ | bounded: capped, but never zero |
| Cauchy | $\tfrac12 c^2 \log\!\big(1+(r/c)^2\big)$ | $1 / \big(1 + (r/c)^2\big)$ | redescending: influence → 0 |

Huber limits the influence of large errors. Cauchy reduces their influence further as their size increases. For example, a 6 px residual with Cauchy scale `c = 0.5 px` receives weight `1/(1+144) ≈ 0.007`.

Robust weighting does not identify the cause of an error. Inspect observations with large residuals even when the robust fit gives them little weight.

### Choosing the scale

The scale sets where large errors begin to receive less weight. Choose it using the expected error of reliable detections, then check the effect on your observations. This experiment compares a fixed `f_scale = 0.5 px`; detector accuracy varies with image quality and board coverage.

Current `calibrate` uses Cauchy loss with automatic scale estimation by default. Request `loss="linear"` explicitly for plain least squares. Supplying `loss="cauchy", f_scale=0.5` selects the fixed-scale comparison used here.

DS-MSP applies these weights to each corner's two-dimensional residual in its own solver. The `loss` and `f_scale` names preserve an older SciPy-style interface; this calibration path does not call SciPy's `least_squares`. See the [calibration API](../reference/calib.md) for the current options. With supplied pixel covariances, weighting operates in uncertainty-normalized units; the reported reprojection statistics remain in pixels.

## 3. Compare fits on the same observations

The recorded experiments below use a fixed observation set. Read each error statistic together with its inclusion rule before comparing the methods.

### Run it: L2 vs Cauchy

The following excerpt compares the same observations with two losses. The complete program is
[`examples/04_robust_vs_rejection.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/04_robust_vs_rejection.py)
. Download the TUM-VI data using the setup linked above before running it.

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

The full program adds hard rejection: fit with L2, retain corners below 1 px, and refit with L2.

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

In this recorded run, hard rejection has the smallest difference from the published focal value: `Δfx = 0.99 px`, compared with `1.32 px` for Cauchy and `1.65 px` for L2. That ranking describes this experiment, not all datasets or model parameters.

The all-corner RMS gives a different ranking: `0.893 px` for hard rejection, `0.880 px` for Cauchy, and `0.869 px` for L2. Squaring residuals makes RMS sensitive to large errors. Hard rejection removes selected observations from the refit objective, but each dropped observation's residual can still improve or worsen as shared camera parameters change.

Keep the evaluation population explicit. Comparing one method on its retained corners with another on all original corners answers different questions. Evaluate on a common observation set when comparing methods, and report which observations each method used to fit.

### Read the statistics together

- **Median:** the 50th percentile, less sensitive to extreme residuals than RMS. A minority of outliers can still move the median; its 50% breakdown point does not mean complete immunity. Here, Cauchy (`0.110 px`) and hard rejection (`0.109 px`) have similar medians.
- **Inlier RMS:** RMS below the stated threshold, here `1 px`. Report the threshold and included count; a low value on a small retained subset can hide poor coverage.
- **Retained and inlier fractions:** the observations retained for fitting and the observations below an evaluation threshold are different sets. Hard rejection retained `4677/5180` corners for its refit; L2 and Cauchy used all `5180`.
- **All-corner RMS and residual plots:** show the remaining large errors, including observations down-weighted or excluded during fitting. These errors may reveal detection failures, mismatches, or poorly covered image regions.

A low inlier fraction calls for investigation of the data, threshold, model, initialization, and fitting method. No one statistic establishes calibration quality. Use independent observations when assessing whether the fitted camera generalizes.

## Compare losses and residual statistics { #try-it-yourself }

1. Run `python examples/04_robust_vs_rejection.py --scales 1` yourself and compare against
   the recorded run above. Then repeat with `--scales 1,2,3`, the library default, to measure how using multiple detection scales changes the observations and results.
2. Sweep `f_scale` (0.3, 0.5, 1.0, 2.0) in the Cauchy run. Compare the full residual distributions and focal differences; a training-median minimum alone does not identify the measurement noise scale. Larger scales make the loss closer to L2 for fixed residuals, while smaller scales reduce the weight of more corners.
3. Swap `loss="cauchy"` for `"huber"` and compare `Δfx`. Huber bounds the scalar residual influence, but its focal error need not lie between the L2 and Cauchy results.
4. Print `median` *and* `naiveRMS` for hard rejection's *kept* corners only (not the original
   5,180). Compare that to the all-corner naiveRMS in the table.
   Explain how changing the evaluation population changes the reported error.

Back to: the [capstone](capstone_calibrating_a_real_camera.md), which uses the Cauchy
fit and median/inlier reporting throughout.
