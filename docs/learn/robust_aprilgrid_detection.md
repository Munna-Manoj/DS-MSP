---
description: "Diagnose missing AprilGrid corners near fisheye image edges and compare detection scales, refinement, and coordinate conventions."
---

# Recover AprilGrid corners near the image edge

In pair 316 of the TUM-VI calibration photographs, the detector finds only four of the 36 numbered square markers on the AprilGrid board in the left image. Can enlarging the same photograph recover more markers?

<details class="field-guide" markdown="1" open>
<summary>Can a second detection scale rescue this image?</summary>

Each marker, or **tag**, has a unique number. Switch to the combined detections and check which tag numbers appear in both cameras. Try pair 276 next.

<div data-field="detect"></div>

</details>


## Prepare the detection experiment { #before-you-start }

Use the [repository and TUM-VI setup](README.md#setup-once), with the `[calib]` extra installed, and run from the repository root. The snippets on this page use downloaded calibration images; they are excerpts from the experiment, not dataset-free examples.

The capstone combines detections across image scales. Use the same frames for each comparison.

~~~bash
python examples/03_calibrate_tumvi_aprilgrid.py
~~~

## 1. The symptom: most of the board goes undetected

Count the tags in three calibration frames at their original resolution. A full board has 36 tags.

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

Return to frame 316. You can see the board even though the detector found only four tags. Before taking new photographs, change the detection scale and repeat the count on that same frame.

<span id="2-why-it-happens-and-why-its-not-curved-edges"></span>

## 2. Test detection at a larger image scale

Peripheral tags can occupy few pixels. Upscaling can change the detector's response even though it adds no new scene information. This experiment is consistent with size-sensitive detection; it does not show that tag size is the only cause of missed corners.

The following diagnostic uses private helpers from DS-MSP. Their names and behavior may change; use the public `detect_aprilgrid` function in application code.

Reuse the image paths and detector from the first step.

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

Combining the scales raises the count in frame 316 from 4 to 26. Across 12 frames there are 432 possible tag detections.
The fraction found rises from 155/432 (36%) to 408/432 (94%). This count uses every board position in each frame as the denominator.

<span id="3-what-the-robust-libraries-actually-do-myth-vs-reality"></span>

## 3. Choose a recovery method

DS-MSP offers two complementary methods: detect at several image scales, or use nearby board detections to predict a small search region for a missing tag. The following sections explain their assumptions and failure cases.

Board-guided recovery requires a correct target definition. It cannot recover image detail that was never captured, and a decoded tag still needs accurate corner localization.

<span id="4-fix-1-multi-scale-detection-the-big-cheap-win"></span>

## 4. Detect at several scales

Run the detector at the original, double and triple resolutions. Combine the results by tag number
so that a tag seen at several scales counts once. These are the default scales used in the recorded comparison.

```python
from ds_msp.calib import detect_aprilgrid
dets = detect_aprilgrid(paths, scales=(1, 2, 3))     # default; pass (1,) for the old behaviour
```

Finding more tags helps only if you locate their corners accurately.
Check where refinement happens and how the refined positions return to the original image.

<span id="subtlety-a-refine-at-the-detection-scale-not-at-native-resolution"></span>

### Refine at the detection scale

`cv2.cornerSubPix` needs a search window. A window that suits a big central tag (say 5 px)
spans several corners of a tiny peripheral tag and drags it onto the wrong one.

Compare the last two rows. Both begin with detections at several scales,
but only the last refines each tag at the scale where the detector found it.

| Setting | Median reprojection error | Focal error |
|---|---|---|
| single-scale | 0.126 px | 0.84% |
| multi-scale, refine at native res | 0.87 px | 1.7% |
| multi-scale, refine at detection scale | 0.105 px | 0.7% |

Refine each tag in the enlarged image before converting its corners back to native coordinates.
Choose a search window that fits the tag
([`_subpix`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/detect/detect.py#L73-L83)
clamps the window to ~¼ the tag's shortest edge).

<span id="subtlety-b-map-corners-back-with-the-pixel-centre-convention"></span>

### Map corners back using pixel centers

OpenCV measures coordinates from pixel centers. Call the native coordinate N, the resized coordinate c and the scale factor s. The half-pixel shift converts between a center and an edge before scaling.

$$
c=s(N+\tfrac12)-\tfrac12
$$

Undo both shifts to recover the original coordinate.

$$
N=\frac{c+\tfrac12}{s}-\tfrac12
$$

Dividing by the scale alone introduces a positive offset of 0.25 px at double size and about 0.33 px at triple size.

$$
\frac{c}{s}-N=\frac12\left(1-\frac1s\right)
$$

The fitted principal point can absorb a systematic shift.

| Coordinate mapping | Principal-point error |
|---|---|
| Divide by scale alone | ~0.83 px |
| Invert the pixel-center mapping | ~0.03 px |

Both principal-point coordinates shifted by about 0.8 px while the focal estimate and residuals still looked good.

The optimizer can compensate for a uniform shift in the measured pixels by moving the principal point. Check its coordinates against a reference even if the root mean square (RMS) residual is small.

<span id="5-fix-2-board-guided-recovery-opt-in-for-the-last-mile"></span>

## 5. Recover tags using the board layout

If a tag is missing, use its neighbors to predict where to look. Fit a **local homography**,
a mapping from the flat board to a small patch of the image, using nearby detections.
Enlarge the predicted patch and run the detector again.

The recovery step accepts a candidate only when its tag ID is decoded again. This helps reject incorrect candidates; it does not guarantee correct IDs or accurate corner positions:

```python
from ds_msp.calib import AprilGridTarget
target = AprilGridTarget(6, 6, 0.088, 0.3)           # TUM-VI board
dets = detect_aprilgrid(paths, scales=(1, 2, 3), target=target, recover=True)
```

For the frames in this comparison, the extra search added little after detection at three scales.
Its value depends on how many tags the first pass misses.

A separate recorded test recovered 25 tags from six initial detections. Try recovery when fewer scales leave gaps, then inspect the recovered corners before trusting the fit.

A prediction outside the cluster of detected tags extends the local mapping beyond the area that constrained it.
Near the image border, try changing the viewing direction before running the detector again.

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

The recovered horizontal focal length differed by 0.042 px from the published value of about 191 px. That reduced the relative difference from roughly 0.7% with single-scale detection to 0.02%.

## Compare detection scales and recovery { #try-it-yourself }

1. Repeat the first diagnostic on `cam1` instead of `cam0`. Compare the dropout locations.
2. Run the capstone with `scales=(1,)`, then `(1, 2, 3)`. Compare corner counts, spatial coverage, runtime, and the complete residual distribution.
3. Try `(1, 2)` and board-guided recovery separately. Inspect whether added corners are well localized before comparing calibration results.

<span id="references"></span>

## Continue reading

Return to [the calibration example](capstone_calibrating_a_real_camera.md) to fit the detected observations, then read [robust losses and evaluation](robust_losses_and_evaluation.md) to interpret residuals.

The [AprilGrid detector documentation](https://github.com/powei-lin/AprilGrid) explains its Kalibr-compatible tag-border convention. Check that convention whenever a visible board produces no decoded tags.
