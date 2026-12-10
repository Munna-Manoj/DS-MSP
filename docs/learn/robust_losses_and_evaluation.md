---
description: "Compare least squares, Cauchy loss, and hard rejection on calibration observations, then interpret residual statistics."
---

# Choose a calibration loss and evaluate the fit

Compare least squares, a robust loss and hard rejection when calibration observations contain outliers. This guide helps you choose an error statistic and understand what each fit preserves or discards.

## Before you start

Complete the [camera calibration lesson](capstone_calibrating_a_real_camera.md) and [TUM-VI setup](README.md#setup-once), including `[calib]`. Run `python examples/04_robust_vs_rejection.py --scales 1` from the repository root.

The experiment deliberately uses single-scale detections with an outlier population. Its recorded values describe that experiment; they are not a ranking that applies to every dataset.

## 1. Why one bad corner wrecks a least-squares fit

Calibration minimizes reprojection error. Plain least squares (L2) minimizes the sum of
squared residuals:

$$\min \; \sum_i r_i^2, \qquad r_i = \lVert \operatorname{project}(X_i) - u_i \rVert \;\; \text{(pixels)}$$

The square is the problem. A corner at `r = 6 px` contributes `36`; a good corner at
`0.2 px` contributes `0.04` — 900× less.

A handful of outliers shout down thousands of good corners and pull the parameters
(here: focal length) toward themselves.

In the example below, L2's focal is off by 1.65 px for exactly this reason — real AprilGrid
corners, not synthetic outliers.

The effect is large enough to see clearly, but not so exaggerated that it stops looking like
a real bad calibration.

## 2. Choose how to handle outliers

Hard rejection removes selected observations; a robust loss reduces their influence during optimization. Compare both choices on the same observations and report which ones were retained.

### Hard rejection: fit, drop, refit

Hard rejection is a two-pass loop: fit once, *delete* every corner with `r > τ`, refit.
It works, but it has two faults:

- It throws away data — a `1.01 px` corner that was mostly fine is gone.
- It's brittle at the threshold — `0.99 px` stays, `1.01 px` vanishes; move `τ` slightly
  and the answer jumps.

It's a binary in/out decision applied to a continuous problem.

### Robust M-estimation: down-weight, don't drop

Robust M-estimation keeps every corner but replaces `r²` with a function `ρ(r)` that
grows more slowly for large `r`:

$$\min \; \sum_i \rho(r_i)$$

The derivative describes the influence of a residual. The optimizer effectively solves a weighted least
squares where each corner's weight is

$$w(r) = \frac{\rho'(r)}{r}$$

This is <abbr title="Iteratively Reweighted Least Squares">IRLS</abbr>: each iteration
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

Read the weights as "how loud each corner is allowed to shout":

- L2: everyone shouts in proportion to their error — outliers loudest.
- Huber: past the scale `δ` a corner's influence stops growing. A 6 px outlier pulls no
  harder than a corner at `δ`. Bounded, never silenced.
- Cauchy: influence *rises then falls*. A 6 px outlier with `c = 0.5` gets weight
  `1/(1+144) ≈ 0.007` — strongly down-weighted for this chosen scale. The scale remains a user choice, and observations with large residuals still need inspection.

### Choosing the scale

The scale parameter (`f_scale` in SciPy / `ds_msp.calib.calibrate`) is `δ` / `c` — the
residual size where down-weighting begins.

Choose the scale using the expected inlier error and check the effect on your observations. This experiment uses `f_scale = 0.5 px`; detector accuracy varies with image quality, board coverage, and calibration.

`calibrate` just forwards `loss=` / `f_scale=` to `scipy.optimize.least_squares` — the
analytic Jacobian is unchanged, SciPy applies the reweighting internally.

## 3. Compare fits on the same observations

The recorded experiments below use a fixed observation set. Read each error statistic together with its inclusion rule before comparing the methods.

### Run it: L2 vs Cauchy

Here it is as real, runnable code, excerpted from
[`examples/04_robust_vs_rejection.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/04_robust_vs_rejection.py)
— the same corners, two ways to fit them:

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
l2 = calibrate(seed, Xs, UVs, VIs, max_nfev=120)
cauchy = calibrate(seed, Xs, UVs, VIs, max_nfev=120, loss="cauchy", f_scale=0.5)
print(f"L2:     fx delta = {abs(l2['model'].fx - ref.fx):.2f} px")       # 1.65 px
print(f"Cauchy: fx delta = {abs(cauchy['model'].fx - ref.fx):.2f} px")  # 1.32 px
```

This needs the TUM-VI dataset on disk, so it stays here as a verified excerpt rather than a
`docs_src/` file — see [`docs_src/README.md`](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs_src/README.md)
for why bundled-fixture-only examples live under `docs_src/` and dataset-dependent ones don't.

### Full three-way comparison

The full comparison adds hard rejection (fit, drop corners `> 1 px`, refit) — see
`examples/04_robust_vs_rejection.py` for the complete three-way harness:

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

| method | corners kept | Δfx (px) | median (px) | inlier RMS (px) | naive RMS (px) |
|---|---|---|---|---|---|
| L2 (no robustness) | 5180 / 5180 | 1.65 | 0.117 | 0.249 | 0.869 |
| hard reject `> 1 px` | 4677 / 5180 | 0.99 | 0.109 | 0.242 | 0.893 |
| Cauchy `f_scale=0.5` | 5180 / 5180 | 1.32 | 0.110 | 0.242 | 0.880 |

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

## Try it yourself

1. Run `python examples/04_robust_vs_rejection.py --scales 1` yourself and compare against
   the table above (`--scales 1,2,3`, the library default, shows how small the effect gets
   once the detector stops producing severe outliers in the first place).
2. Sweep `f_scale` (0.3, 0.5, 1.0, 2.0) in the Cauchy run. Compare the full residual distributions and focal differences; a training-median minimum alone does not identify the measurement noise scale. Larger scales make the loss closer to L2 for fixed residuals, while smaller scales reduce the weight of more corners.
3. Swap `loss="cauchy"` for `"huber"` and compare `Δfx`. Huber bounds the scalar residual influence, but its focal error need not lie between the L2 and Cauchy results.
4. Print `median` *and* `naiveRMS` for hard rejection's *kept* corners only (not the original
   5,180). Compare that to the all-corner naiveRMS in the table.
   The gap between them is the trap made visible.

Back to: the [capstone](capstone_calibrating_a_real_camera.md), which uses the Cauchy
fit and median/inlier reporting throughout.
