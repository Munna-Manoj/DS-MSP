---
description: "Diagnose missing AprilGrid corners near fisheye image edges and compare detection scales, refinement, and coordinate conventions."
---

# Recover AprilGrid corners near the image edge

Investigate missing AprilGrid detections before changing your camera calibration. This guide is for readers who have run the [calibration lesson](capstone_calibrating_a_real_camera.md) and need better observation coverage.

<figure markdown="span">
![AprilGrid detections on TUM-VI frames. Peripheral tags can require a different detection scale from tags near the image center.](../assets/learn/aprilgrid_detection.gif)
<figcaption>AprilGrid detections on TUM-VI frames. Peripheral tags can require a different detection scale from tags near the image center.</figcaption>
</figure>

## Prepare the detection experiment { #before-you-start }

Use the [repository and TUM-VI setup](README.md#setup-once), with the `[calib]` extra installed, and run from the repository root. The snippets on this page use downloaded calibration images; they are excerpts from the experiment, not dataset-free examples.

The capstone command, `python examples/03_calibrate_tumvi_aprilgrid.py`, uses multi-scale detection by default. The tables below record particular detection experiments; compare settings on the same images before drawing a conclusion.

## 1. The symptom: most of the board goes undetected

Point the detector at TUM-VI's calib footage and count tags per frame (the board has 36):

```python
import glob
from aprilgrid import Detector
from ds_msp.detect.detect import _load_gray_u8

paths = sorted(glob.glob("datasets/tumvi/dataset-calib-cam1_512_16/mav0/cam0/data/*.png"))
det = Detector("t36h11")
for i in (158, 316, 276):                      # frames where the board is off-centre
    g = _load_gray_u8(paths[i])
    print(f"frame {i}: {len(det.detect(g))}/36 tags")
```

```
frame 158: 22/36 tags
frame 316: 4/36 tags
frame 276: 0/36 tags
```

In this recorded frame, the board is visible but only four tags are detected. Compare detection settings on the same image before deciding whether to recapture it.

<span id="2-why-it-happens-and-why-its-not-curved-edges"></span>

## 2. Test detection at a larger image scale

Peripheral tags can occupy few pixels. Upscaling can change the detector's response even though it adds no new scene information. This experiment is consistent with size-sensitive detection; it does not show that tag size is the only cause of missed corners.

The following diagnostic uses private helpers from DS-MSP. Their names and behavior may change; use the public `detect_aprilgrid` function in application code.

Continuing the `paths` and `det` from §1's setup:

```python
from ds_msp.detect.detect import _detect_union          # detect at several scales, union by id

g = _load_gray_u8(paths[316])
print("native     :", len(_detect_union(det, g, (1,))), "/36")        # 4
print("multi-scale:", len(_detect_union(det, g, (1, 2, 3))), "/36")   # 26
```

```
native     : 4 /36
multi-scale: 26 /36
```

4 → 26 from upscaling alone. Across a 12-frame spread the recall goes from 155/432 (36%)
to 408/432 (94%).

<span id="3-what-the-robust-libraries-actually-do-myth-vs-reality"></span>

## 3. Choose a recovery method

DS-MSP offers two complementary methods: detect at several image scales, or use nearby board detections to predict a small search region for a missing tag. The following sections explain their assumptions and failure cases.

Board-guided recovery requires a correct target definition. It cannot recover image detail that was never captured, and a decoded tag still needs accurate corner localization.

<span id="4-fix-1-multi-scale-detection-the-big-cheap-win"></span>

## 4. Detect at several scales

Detect on up-scaled copies of the image and union the results by tag id. The default
`scales=(1, 2, 3)` is what took recall from 36% to 94% above:

```python
from ds_msp.calib import detect_aprilgrid
dets = detect_aprilgrid(paths, scales=(1, 2, 3))     # default; pass (1,) for the old behaviour
```

Adding corners the wrong way makes the calibration worse, not better. Two subtleties
decide whether multi-scale detection helps or hurts.

<span id="subtlety-a-refine-at-the-detection-scale-not-at-native-resolution"></span>

### Refine at the detection scale

`cv2.cornerSubPix` needs a search window. A window that suits a big central tag (say 5 px)
spans several corners of a tiny peripheral tag and drags it onto the wrong one.

If you detect at 3× but then refine at native resolution, you corrupt exactly the corners
you just gained:

| Setting | Median reprojection error | Focal error |
|---|---|---|
| single-scale | 0.126 px | 0.84% |
| multi-scale, refine at native res | 0.87 px | 1.7% |
| multi-scale, refine at detection scale | 0.105 px | 0.7% |

The fix is to refine each tag *in the up-scaled image where it's big*, with a window sized
to the tag, and only then map the corner back
([`_subpix`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/detect/detect.py#L73-L83)
clamps the window to ~¼ the tag's shortest edge).

<span id="subtlety-b-map-corners-back-with-the-pixel-centre-convention"></span>

### Map corners back using pixel centers

`cv2.resize` follows a pixel-*centre* convention: a feature at native coordinate `N` lands
at `(N + 0.5)·s − 0.5` in the up-scaled image.

Inverting that naïvely as `c / s` over-shifts every corner by a constant `0.5·(1 − 1/s)`
(0.25 px at 2×, 0.33 px at 3×). A *constant* shift in all corners doesn't blur the fit — it
moves the principal point:

| Coordinate mapping | Principal-point error |
|---|---|
| map back with `c / s` | ~0.83 px (biased) |
| map back with `(c + 0.5)/s − 0.5` | ~0.03 px |

In this experiment, `cx, cy` shifted by about 0.8 px in the same direction even though focal agreement and reprojection residuals looked good.

A systematic coordinate offset can be absorbed into the principal point. A small root mean square (RMS) residual alone may therefore miss it.

<span id="5-fix-2-board-guided-recovery-opt-in-for-the-last-mile"></span>

## 5. Recover tags using the board layout

For tags multi-scale still misses, use the board's known geometry. Fit a *local* homography
from the nearest detected tags, predict where the missing tag must be, and re-detect inside
a small up-scaled <abbr title="Region of Interest">ROI</abbr>.

The recovery step accepts a candidate only when its tag ID is decoded again. This helps reject incorrect candidates; it does not guarantee correct IDs or accurate corner positions:

```python
from ds_msp.calib import AprilGridTarget
target = AprilGridTarget(6, 6, 0.088, 0.3)           # TUM-VI board
dets = detect_aprilgrid(paths, scales=(1, 2, 3), target=target, recover=True)
```

On this dataset multi-scale already grabs everything recoverable, so recovery is mostly
redundant here.

A separate recorded test recovered 25 tags from six initial detections. Try recovery when fewer scales leave gaps, then inspect the recovered corners before trusting the fit.

Its honest limit: a homography *extrapolates* poorly to tags right on the image border —
which is where the next idea comes in.

<span id="6-the-frontier-detect-on-a-reprojected-view"></span>

## 6. Explore reprojection before detection

A further experiment reprojects a fisheye image into a virtual pinhole view aimed at the board, detects there, then maps corners back through the camera model. It requires an initial camera estimate and introduces resampling error.

A recorded prototype recovered six additional tags on frame 316, from 26 to 32. This is experimental work, not an additional recovery mode exposed by `detect_aprilgrid`.

<span id="7-the-payoff-a-tighter-calibration-for-free"></span>

## 7. Evaluate the resulting calibration

The following recorded comparison uses the same TUM-VI calibration task. Multi-scale detection improved these reported measures, but extra detections do not guarantee improvement on another dataset. Focal and principal-point differences are comparisons to the published reference, not independent physical ground truth.

| Setting | Corners | Median error | Focal difference | Principal-point difference |
|---|---|---|---|---|
| single-scale | 5,180 | 0.110 px | ~0.7% | ~0.11 px |
| multi-scale (default) | 14,472 | 0.080 px | ~0.02% | ~0.04 px |

<div class="termy">

```console
$ python examples/03_calibrate_tumvi_aprilgrid.py --stride 4
Detecting AprilGrid in 109 frames ...
  109 usable frames, 14472 corners (5.6s)

Calibrating Kannala-Brandt from a generic seed (fx=fy=180), Cauchy loss ...
  all 14472 corners kept (none dropped); median 0.080 px, inlier RMS 0.160 px (96% within 1 px)

            fx        fy        cx        cy
published  190.978   190.973   254.932   256.897
mine       191.020   191.007   254.951   256.859
|Δ|          0.042     0.034     0.019     0.039
```

</div>

`|Δfx| = 0.042 px` on an `fx ≈ 191 px` focal — a 0.02% agreement with TUM-VI's published
Kannala-Brandt calibration, tightened from ~0.7% with single-scale detection.

## Compare detection scales and recovery { #try-it-yourself }

1. Repeat the first diagnostic on `cam1` instead of `cam0`. Compare the dropout locations.
2. Run the capstone with `scales=(1,)`, then `(1, 2, 3)`. Compare corner counts, spatial coverage, runtime, and the complete residual distribution.
3. Try `(1, 2)` and board-guided recovery separately. Inspect whether added corners are well localized before comparing calibration results.

<span id="references"></span>

## Continue reading

Return to [the calibration example](capstone_calibrating_a_real_camera.md) to fit the detected observations, then read [robust losses and evaluation](robust_losses_and_evaluation.md) to interpret residuals.

The [AprilGrid detector documentation](https://github.com/powei-lin/AprilGrid) explains its Kalibr-compatible tag-border convention. Check that convention whenever a visible board produces no decoded tags.
