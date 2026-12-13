---
description: Calibrate the two TUM-VI fisheye cameras with OpenCV, inspect both fitting passes and test when a 190° lens needs a different projection.
---

# Calibrate a wide-angle camera with OpenCV

The [TUM Visual-Inertial benchmark (TUM-VI)](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) includes photographs of a printed board taken by two fisheye cameras. The board has 36 numbered square markers. We know where each corner sits on the board and can measure where it appears in the photograph. Calibration estimates the lens parameters that connect those two measurements.

**OpenCV fisheye calibrated both TUM-VI cameras.** On the left camera, fitting all four distortion terms from the start failed. Fitting one term first and then refining all four kept every training photograph. The resulting lens predicted corners in new photographs to within about half a pixel in root mean square (RMS) error.

The two **H190** cameras in the second experiment pose a different problem. Their advertised 190° field of view extends beyond a right angle on either side. A checkerboard corner can appear in the photograph even when the ray to that corner points slightly backward. We will follow one such corner to see why the same calibration procedure stopped and how two other models handled it.

[Terminal results](#terminal) · [Two-pass code](#run-the-two-opencv-calls) · [Why it worked](#why-the-first-update-failed) · [Omnidirectional code](#fit-the-alternative-lens-in-opencv) · [H190 in 3D](#h190) · [H190 results](#h190-results)

## Fit the same photographs twice { #fit-the-lens-in-two-passes }

A lens maps a viewing direction to a pixel. As a direction tilts away from the camera’s forward axis, the pixel generally moves farther from the image center. OpenCV uses four adjustable terms to describe how that distance grows. The higher terms have the strongest effect near the edge.

**Pass 1 finds a usable lens.** Start with OpenCV’s initial focal lengths and center. Estimate both focal lengths, both center coordinates and the first distortion term. Hold the other three terms at zero. On the left camera the horizontal focal length moved from 256 to 192.16 pixels.

**Pass 2 refines that lens.** Give the second call the camera matrix and distortion coefficients returned by the first. Remove the three constraints. The solver can now adjust all four terms, the focal lengths and the center. The horizontal focal length settled at 191.17 pixels.

Both calls use the same 55 photographs and 7,304 corners. Both assume perpendicular pixel axes (zero skew), re-estimate the board position and orientation as the lens changes, and stop if a board pose becomes unstable. Only the lens parameters carry over. Each call estimates its own board poses.

### TUM-VI terminal results { #terminal }

The terminal shows four runs. Only the last two form a sequence. **Direct** estimates all four distortion coefficients immediately. **All fixed** holds all four at zero while estimating the focal lengths, center and board poses. Compare these two independent runs with **Pass 1** and **Pass 2** below.

The horizontal focal length is in pixels. The four distortion coefficients are dimensionless. Training and test errors are root mean square distances in pixels. On 54 other photographs, alternate markers locate the board and the remaining 3,548 corners measure prediction error.

~~~console
$ python two_pass.py
OpenCV 4.11.0 TUM-VI left 55 views
Direct CALIB_CHECK_COND - Ill-conditioned matrix for input array 21
All fixed  fx 191.15 px
  k1 to k4 0.000000 0.000000 0.000000 0.000000
  train 0.5996 px  test 0.5735 px  (3548 corners)
Pass 1  fx 192.16 px
  k1 to k4 -0.001589 0.000000 0.000000 0.000000
  train 0.5991 px  test 0.5728 px  (3548 corners)
Pass 2  fx 191.17 px
  k1 to k4 0.011738 -0.011410 0.004292 -0.000845
  train 0.5929 px  test 0.5679 px  (3548 corners)
~~~

**Even the all-zero control worked.** With all four corrections fixed at zero, image radius is still proportional to viewing angle. That is already a fisheye projection. The useful change was limiting how much the first fit could bend the curve. Estimating the first coefficient was optional on these photographs.

### Run the two OpenCV calls

[Download the complete runnable example](../assets/fisheye/calibration-demo.zip) and extract the files into one directory. Run the commands from that directory in a clean Python environment. The contrib package includes both calibration routines.

~~~bash
python -m pip install numpy opencv-contrib-python-headless==4.11.0.86
python two_pass.py
python compare.py
python omnidir.py
~~~

The [loader](../assets/fisheye/staged.py) reads [board coordinates and pixels](../assets/fisheye/observations.txt) and [test observations](../assets/fisheye/validation.txt). The camera matrix stores the focal lengths and image center. The distortion vector stores the four coefficients. The suffixes 1 and 2 distinguish successive estimates. In the second call, copying the first estimates preserves them for comparison.

{* docs_src/learn/opencv_fisheye_calibration/two_pass.py hl[37:40,44:47] *}

### What improved at each pass?

<details class="field-guide" markdown="1" open>
<summary>Follow corner 27 through the failed start and both successful passes</summary>

All three panels show the same crop from the 22nd left-camera photograph. The gold ring marks a measured corner. The white curve is the fitted lens boundary. In the shaded area the lens cannot recover a forward viewing direction. Select **Corner 43** for the other failure or **Corner 0** for a point all three lenses can explain.

<div data-field="fisheye-trial"></div>

</details>

**Pass 1 already recovered all 128 directions.** Corner 27 stayed at the same pixel. The fitted boundary moved. After the failed update the corner was 5.5 pixels outside that boundary. It was 14.5 pixels inside after pass 1 and 12.1 pixels inside after pass 2. These distances measure clearance along a line from the fitted image center. They do not measure prediction error.

**Pass 2 improved prediction slightly.** It put 2,685 test corners within a quarter pixel of their measured positions, up from 2,578. The RMS improvement was about 0.005 pixels. Decide whether the extra terms help on your own held-out photographs.

## Why the first update failed

Select **Corner 27** above. The same measured pixel has to pass two tests. First, the lens must be able to produce a pixel that far from the center. Second, the solver must recover a unique direction on the usable part of the curve.

### 1. How far from the center is the pixel?

Use column and row in pixels, measured from the top-left pixel center. Subtract the fitted image center and divide by the horizontal and vertical focal lengths in pixels. With zero skew, the distance in these normalized coordinates is dimensionless.

$$
r = \sqrt{\left(\frac{u-c_x}{f_x}\right)^2+
          \left(\frac{v-c_y}{f_y}\right)^2}
$$

The measured column and row are 24.539 and 87.277. After the failed update, the fitted center was at column 253.799 and row 255.379. The focal lengths were 221.892 and 222.014 pixels.

$$
r \approx \sqrt{(-1.0332)^2+(-0.7572)^2} \approx 1.28094
$$

The measured pixel stays fixed. Its normalized distance changes each time the solver updates the center or focal lengths.

### 2. Can the lens produce that distance?

Let the angle from the forward axis be measured in radians. The four coefficients control the predicted normalized radius. To recover a viewing direction, OpenCV must find an angle that satisfies the equation below.

$$
\begin{aligned}
g(\theta)&=\theta+k_1\theta^3+k_2\theta^5
          +k_3\theta^7+k_4\theta^9 \\
g(\theta)&=r,\quad 0\leq\theta\leq\pi/2
\end{aligned}
$$

The slope tells us where the radius stops increasing. The first zero of the slope marks a possible turning point.

$$
g'(\theta)=1+3k_1\theta^2+5k_2\theta^4
          +7k_3\theta^6+9k_4\theta^8
$$

After the direct update the slope changes sign at 79.66°. Even at that maximum, the predicted radius falls short of the measurement. No forward angle solves the equation for corner 27.

$$
\underbrace{1.25637}_{\text{largest radius}}
<
\underbrace{1.28094}_{\text{corner 27}}
$$

### 3. What changed when the higher terms were held at zero?

Compare the **first update** of each run before the board poses are recomputed. With only the cubic correction free, the first coefficient was −0.013671. The slope decreases with angle, so its smallest value on the forward hemisphere occurs at 90°.

$$
\min g'(\theta)=1+3(-0.013671)(\pi/2)^2\approx0.899>0
$$

The curve increases continuously from zero. Corner 27 now falls inside its range and has exactly one forward solution. OpenCV can use that direction when estimating the next board pose.

| Lens state | Required radius | Largest forward radius | Recovered angle |
|---|---:|---:|---:|
| Direct fit, update 1 | 1.28094 | 1.25637 | No solution |
| Pass 1, update 1 | 1.27932 | 1.51781 | 75.06° |
| Pass 1, converged | 1.48927 | 1.56464 | 85.63° |
| Pass 2, converged | 1.49618 | 1.55927 | 86.09° |

Pass 2 starts from a lens that already explains the corners. Its final curve still increases throughout the forward hemisphere, with a minimum slope of 0.909. The measurements explain the recovery on these photographs. The two-pass method imposes no permanent constraint that guarantees an increasing curve on another camera.

To reproduce the table, run the [radius diagnostic](../assets/fisheye/compare.py). For the first two rows it pauses immediately after one lens update by disabling pose recomputation for that diagnostic step. The actual calibration keeps pose recomputation enabled. The diagnostic checks the slope at both endpoints and at every interior stationary point.

## Why didn’t OpenCV reject the two corners?

**OpenCV 4.11’s fisheye calibration routine does not run RANSAC on the board corners.** Random sample consensus (RANSAC) fits a model to small subsets and counts how many other observations agree. OpenCV’s [board pose initializer](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/fisheye.cpp#L1369-L1425) instead passes the converted points to a [planar fit using all supplied correspondences](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/fisheye.cpp#L1269-L1320). Its conditioning check can stop a whole calibration. It never decides which corner to remove.

The [inverse projection](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/fisheye.cpp#L432-L498) returned a failure marker for both corners. The board pose initializer used those extreme coordinates in its fit.

The pose condition number measures how unevenly the observations constrain different changes in pose. It rose from 26.4 to 4.14 million, above [OpenCV’s limit of one million](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/fisheye.cpp#L1446-L1467). Python and C++ both stopped at view 21, counting from zero.

### Were those measurements wrong?

We repeated the calculation in two ways. **Freezing the lens** isolates one pose calculation. **Restarting calibration** lets the lens change again.

| Experiment | Result |
|---|---|
| Freeze the failed lens and keep all 128 corners | Pose check fails |
| Freeze it and remove two other corners, 126 and 127 | Pose check still fails |
| Freeze it and remove corners 27 and 43 | Pose returns with 1.866 px RMS |
| Restart the full fit without 27 and 43 | View 21 fails again. Corners 15, 24 and 26 now have no inverse |
| Restart with two passes and keep every corner | Both passes finish |

The failed directions depended on the trial lens. The experiment gives no reason to label the original measurements outliers. Check the lens update before discarding an image.

## Compare both cameras { #check-the-fit-on-new-photographs }

The right camera provides a cross-check. We repeated the same test with OpenCV and DS-MSP’s Kannala–Brandt lens model. Skew measures how far the two pixel axes depart from a right angle. The example above keeps skew at zero.

| Held-out RMS | Left · 3,548 corners | Right · 3,612 corners |
|---|---:|---:|
| OpenCV, fixed skew | 0.568 px | 0.486 px |
| OpenCV, estimated skew | 0.567 px | 0.483 px |
| DS-MSP Kannala–Brandt | 0.567 px | 0.485 px |

Estimating skew reduced the error by about 0.001 pixels on the left and 0.003 pixels on the right. Keep skew fixed if your downstream software assumes orthogonal pixel axes.

<details markdown="1">
<summary>Which other settings worked on the same 7,304 left-camera corners?</summary>

| OpenCV 4.11 settings | Training RMS |
|---|---:|
| All flags off | 9.1545 px |
| Recompute poses only | 0.5924 px |
| Recompute poses, check conditioning and fix skew | Stopped at view 21 |
| Same checks, start both focal lengths at 240 px | 0.5929 px |
| Same checks, start with the DS-MSP lens | 0.5929 px |
| Same checks, two OpenCV passes | 0.5929 px |

The initial focal scale was 256 px for these 512 px images. Of ten centered, zero-distortion starts, 192, 204.8, 230.4 and 240 px succeeded. The two-pass recipe avoids choosing a focal length by trial and error.

Run the [Python diagnostic](../assets/fisheye/replay.py) to inspect the first update. For the optional [C++ replay](../assets/fisheye/compare.cpp), save the source beside the observations. Use a C++17 compiler and the OpenCV 4.11 development libraries. The command below uses pkg-config to find the OpenCV headers and library directory. The Python package alone does not supply them.

~~~bash
python replay.py
c++ -std=c++17 compare.cpp $(pkg-config --cflags --libs-only-L opencv4) -lopencv_calib3d -lopencv_core -o compare
./compare observations.txt
~~~

With OpenCV 4.11 the C++ replay stops at input 21 for the direct fit. Its first pass reaches 0.5991 pixels RMS and the second reaches 0.5929 with skew fixed. The same failure and recovery in both languages point to the calibration procedure itself.

</details>

## Run OpenCV omnidirectional calibration { #fit-the-alternative-lens-in-opencv }

Use the same TUM-VI left-camera files in an environment with the OpenCV **contrib** distribution. The [omnidirectional module](https://docs.opencv.org/4.x/d3/ddc/group__ccalib.html) fits a different lens model. It estimates a camera matrix, a shift called **xi**, two radial distortion terms and two terms for asymmetric displacement. Keep all three lens outputs together. The four distortion values have different meanings from the four fisheye coefficients.

{* docs_src/learn/opencv_fisheye_calibration/omnidir.py hl[7:9] *}

~~~console
$ python omnidir.py
Used 54 of 55 views
Shift 1.1613  training RMS 0.5863 px
Omitted view indices [41]
~~~

The returned indices show which photographs contributed. The omnidirectional fit skipped one image. Its training error and the two-pass training error therefore cover different measurements.

## When to switch models

A symmetric 190° horizontal field of view reaches 95° to the right and left. Imagine turning a viewing direction to the right. At 90° it points exactly sideways. Five degrees farther and it has a small backward component.

### Why a shifted center helps { #how-the-omnidirectional-model-keeps-the-side-of-the-image }

Look down on the camera. Right is the horizontal axis and forward points up. The gold line runs from the camera to a point one unit away on a sphere. Its horizontal component tells us how far right the point lies. Its vertical component tells us how far forward it lies. The 2D section omits the downward camera axis.

**Start at 60°.** The gold marker in the photograph is a simulated projection using the actual left-camera fit. Select **90°**, then **95°**. Watch the point pass the camera’s horizontal line while it stays above the teal center. The teal bracket measures the distance forward from that shifted center.

<div data-mei='{"K":[[413.08071553061166,0.3459555995168618,254.43601149109998],[0.0,412.95475965344804,256.2800427563759],[0.0,0.0,1.0]],"D":[-0.26836822583481174,0.0702086105742377,0.0004840026043388558,0.0005157520916056139],"xi":1.1613376113318326}'></div>

**What changed?** The physical camera stayed still. The omnidirectional model uses a second, mathematical center behind it. The fitted shift is 1.1613 sphere radii. A point slightly behind the physical camera can still be in front of the mathematical center.

In this horizontal section, let the unit ray have a rightward component and a forward component. The angle is measured from forward toward the right. The two ratios below are horizontal coordinates **before** the remaining lens distortion and pixel scaling.

$$
X=\sin\theta,\qquad Z=\cos\theta
$$

$$
\begin{aligned}
x_{\rm perspective} &= \frac{X}{Z} \\
x_{\rm omni} &= \frac{X}{Z+\xi}
\end{aligned}
$$

At 90° the first division is undefined. At 95° the rightward component is positive but the forward component is negative. [OpenCV fisheye starts with the first division](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/fisheye.cpp#L123-L150), so the horizontal coordinate flips sign. The [omnidirectional projection](https://github.com/opencv/opencv_contrib/blob/4.11.0/modules/ccalib/src/omnidir.cpp#L135-L155) adds the shift first.

$$
\begin{aligned}
x_{\rm perspective} &\approx 0.9962 / (-0.0872) = -11.43 \\
x_{\rm omni} &\approx 0.9962 / (1.1613-0.0872) = 0.927
\end{aligned}
$$

**A positive coordinate does not guarantee a recorded pixel.** After distortion and scaling, the 95° example lands at column 569.5. The TUM-VI photograph ends at column 511. The marker in the margin shows where the model predicts the ray would land. No image content was captured there.


## Trace an H190 corner in 3D { #h190 }

Two H190 cameras rated at 190° photographed a 7 × 7 ChArUco board with 100 mm squares. Each marker identifies the surrounding checkerboard intersections. Only the board interiors are shown. Pixel coordinates refer to the original 1920 × 1536 images.

### Did the two-pass procedure work?

On the full recordings, **neither camera finished the first pass**. With only the first distortion coefficient free, OpenCV stopped at view 68 on camera A and view 91 on camera B. We tried again with all four coefficients fixed at zero. OpenCV got farther, stopping at views 84 and 107 respectively.

The viewer compares two separate failures, view 84 from camera A and view 107 from camera B. Treat each photograph as its own example. The two views do not form a stereo pair. **OpenCV trial** means the lens estimate after two updates inside the first call with all four distortion coefficients fixed at zero. There was no second call because the first one never returned a usable lens. **DS-MSP fit** means the completed calibration using the Kannala–Brandt model.

### Why does the grid lose a visible corner?

Select **Camera A**, **DS-MSP fit** and **Innermost**. Corner 0 lies about 59° from straight ahead. Its ray crosses the violet grid in front of the camera. Select **Outermost**. Corner 11 lies about 99° from straight ahead. You can still see it on the board, but the ray now points away from the grid.

The grid represents a step in OpenCV’s calculation. To estimate the board pose, OpenCV first converts each measured pixel into a point on a flat plane one unit ahead of the camera. The distance from the grid center depends on the angle from straight ahead. Measure distance in grid squares, with one square as wide as the distance to the plane.

| Direction | Where the ray meets the grid |
|---|---|
| 60° | 1.73 squares from the center |
| 89° | 57.29 squares from the center |
| 90° | Nowhere. The ray runs parallel to the grid. |
| 95° | Nowhere. The ray points away from the grid. |

These four angles are a simulation. Scroll past the 3D scene to **03 · What happens exactly at 90°?** in the viewer. The four angle buttons change only the 2D simulation. Then compare the two lens estimates for **camera B, corner 11**. The OpenCV trial gives 89.37°, placing the intersection 90.5 squares from the center. The DS-MSP fit gives 96.32°. Only the estimated direction changed. The measured pixel and the fitted board stayed in place.

[Open the H190 viewer full size](../assets/edge-board/viewer.html)

<iframe src="../../assets/edge-board/viewer.html" title="H190 board corners, 3D poses and plane intersections" loading="lazy" style="display:block;width:100%;height:900px;border:0"></iframe>

### How did DS-MSP use the outer corners?

**First, estimate where the board is.** DS-MSP also uses a plane for this step. It starts with a lens estimate and converts the detections into unit directions. It divides by the forward component only for valid rays whose forward component exceeds one millionth. With the initial DS-MSP lens, 17 of 19 corners in view 84 and 21 of 26 in view 107 passed this test. The grid count in the viewer depends on the lens button you select. For example, the OpenCV trial gives 18 forward rays in view 84.

**Then refine the board pose and lens together.** The printed square size fixes the distance between neighboring corners. For each proposed pose, DS-MSP places the corners in 3D and projects them through the fitted lens into the original photograph. It measures the distance in pixels between each prediction and its detection. This comparison works on both sides of 90° because the model computes the viewing angle using the sign of the forward component.

All 45 detections contributed to refinement. Inspect the magnified photograph for corner 11. The prediction missed by 4.336 pixels on camera A and 0.231 pixels on camera B. A completed calibration can still leave a large error at an individual corner. To decide which lens to use, check how well it predicts observations that were left out of the fit.

## Which model should you use for H190? { #h190-results }

On previously selected photographs, the zero-coefficient start followed by four-term refinement reached **0.363 px** on camera A and **0.351 px** on camera B. Those runs used 348 and 263 views. Restoring wider coverage changed the result.

| Full capture | Camera A | Camera B |
|---|---:|---:|
| Usable photos | 576 | 400 |
| Detected corners | 16,240 | 11,355 |
| OpenCV fisheye runs below 1 px training RMS | 0 of 24 | 0 of 26 |
| OpenCV omnidirectional views retained | 551 | 366 |
| DS-MSP Kannala–Brandt views retained | 576 | 400 |

The [50 full-input trials](../assets/edge-board/trials.csv) varied focal length, center, skew, distortion order, pose updates and conditioning checks. They included starts from central observations and the DS-MSP fit. Some calls returned a lens with large errors. These tests establish what happened on these captures, without ruling out other initializations.

### Check the same unseen corners

Comparing training errors would favor methods that dropped difficult photographs. Instead, five splits took turns holding out every fifth photo. Within each held-out photo, roughly three quarters of the corners located the board. The rest tested the lens prediction. Both methods missed the same pose on camera B. The table pools the remaining predictions from the [five splits](../assets/edge-board/scores.csv).

| Held-out RMS in pixels | A · all | B · all | A · rim | B · rim |
|---|---:|---:|---:|---:|
| Corners scored | 3,926 | 2,754 | 452 | 405 |
| OpenCV omnidirectional | 0.760 | 0.654 | 0.651 | 0.594 |
| DS-MSP Kannala–Brandt | 0.765 | 0.660 | 0.643 | 0.566 |

The rim includes observations more than 800 pixels from the image center. OpenCV omnidirectional had slightly lower overall error. DS-MSP retained every usable training view and had lower error at the rim. Each camera contributed one recording session. The small differences do not establish a general winner.

**Choose by the directions you need.** If your board stays in front of the camera, try the two-pass fisheye fit and check it on unseen photographs. If you need rays at or beyond 90°, compare the omnidirectional and native Kannala–Brandt fits on those rays. [Check the usable directions](03_projection_validity.md) on a second recording before relying on the advertised field of view.

**TUM-VI data.** [TUM VI Benchmark](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset), Schubert et al., 2018, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photograph and corner files derive from the left calibration stream. To regenerate them after [dataset setup](README.md#setup-once), run this from the source checkout.

~~~bash
python -m tools.build_fisheye_lesson datasets/tumvi/dataset-calib-cam1_512_16
~~~
