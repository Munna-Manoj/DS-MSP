---
description: Recover camera rotation and translation direction from two images, understand the scale limit, and reject incorrect matches.
---

# Estimate motion from two images

When two images contain the same scene points, their viewing directions can reveal how the camera moved. This lesson estimates the relative rotation and translation direction, then examines what changes when some point matches are wrong.

The result does not include an absolute distance in metres. A small scene nearby and a proportionally larger scene farther away can produce the same images. Keep that scale limit in mind when using the reconstructed points.

## Prepare the two-view examples { #before-you-start }

Complete [pixels and rays](01_fisheye_and_camera_models.md) and [validity masks](validity-masks.md), then [get the example files](README.md#setup-once). Run all module commands below from the repository root in that environment.

You should be comfortable reading NumPy arrays and multiplying matrices. The first examples create synthetic scene points or use bundled calibration data. Only the final real-image experiment needs the TUM-VI download.

Three terms will recur:

| Term | Meaning in this lesson |
|---|---|
| Correspondence | A pair of observations of the same scene point, one from each image |
| Relative pose | The rotation and translation that map coordinates from camera 1 to camera 2 |
| Triangulation | Estimating a scene point from its viewing directions and the relative camera pose |

## 1. Recover a known motion { #1-the-smallest-thing-that-works-rays-in-pose-out }

The example builds 40 scene points, applies a known rotation and translation, and converts each point into a unit viewing direction in each camera. The two arrays, `f1` and `f2`, have shape `(N, 3)`; corresponding rows must describe the same point.

### Run the synthetic pose example

The main call is `R, t, X = recover_pose(f1, f2)`. `R` is a rotation matrix, `t` is a unit translation direction, and `X` contains the reconstructed points. At least eight correspondences are required.

The complete program below includes the synthetic-scene setup and functions that compare the result with the known motion. You can run its module directly after the repository setup.

<details markdown="1">
<summary>Open the complete runnable program</summary>

{* docs_src/learn/two_view_geometry_on_rays/recover_pose_basic.py hl[42,43,45] *}

</details>
<div class="termy">

```console
$ python -m docs_src.learn.two_view_geometry_on_rays.recover_pose_basic
rotation error       : 0.00e+00 deg
translation-dir error: 0.00e+00 deg
```

</div>

### Interpret the recovered pose

The reported pose errors compare the estimated motion with the synthetic motion used to create the observations. With no added noise, they are close to the rounding limit of the numerical calculations. Exactly zero and a small value such as `1e-6` can both occur on different numerical-library versions.

The transform follows `X2 = R @ X1 + t`. Since `t` has unit length, the reconstructed scene uses the same arbitrary scale. It is not a measurement of the physical distance travelled by a camera.

A later step explains **cheirality**, the positive-depth check that selects a physically consistent direction for the translation.

## 2. Understand why the inputs are rays { #2-why-rays-not-pixels }

A calibrated camera converts each image pixel into a viewing direction. Working with those directions lets the same geometric relationship apply to the supported central camera models, including pinhole and fisheye models.

### The epipolar constraint

For a matched scene point, the two viewing rays and the line joining the camera centres lie in one plane. This relationship is called the **epipolar constraint**.

<figure markdown="span">
![Two viewing rays and the line joining the cameras form a plane](../assets/learn/two_view_epipolar.png)
<figcaption>The blue and red rays observe the same scene point. Their shared plane constrains the relative camera motion.</figcaption>
</figure>

The equation is:

$$
f_2^\top E\, f_1 = 0, \qquad E = [t]_\times R
$$


Here `f1` and `f2` are matched unit rays. `E`, the **essential matrix**, combines the rotation `R` and translation direction `t`; `[t]×` represents the cross product with `t`. The [two-view explanation](../explain/two_view_geometry.md) derives the equation and its rank constraint.

### A special case, not a different algorithm

For a pinhole model, an intrinsic matrix `K` relates image coordinates to directions. A fisheye model generally needs its nonlinear `unproject()` operation. Once the valid rays have been computed, the two-view estimator uses the same `(N, 3)` input convention.

## 3. Inspect the essential-matrix fit { #3-the-eight-point-estimator-on-rays }

`essential_from_rays` estimates `E` from at least eight correspondences; fewer raise `ValueError`. `epipolar_residual` then evaluates `f2ᵀ E f1` for each matched pair.

The value `f2ᵀ E f1` is an **algebraic residual**: it measures the raw equation above. It is not a pixel error or an angle. Use the angular residual introduced with RANSAC when choosing an angular matching threshold.

<details markdown="1">
<summary>Open the complete runnable program</summary>

{* docs_src/learn/two_view_geometry_on_rays/eight_point_residual.py hl[31,32] *}

</details>
<div class="termy">

```console
$ python -m docs_src.learn.two_view_geometry_on_rays.eight_point_residual
max epipolar residual: 5.69e-16
```

</div>

The tiny residual checks the equation on this synthetic, noise-free scene. The final digits can vary with floating-point arithmetic. It does not establish the accuracy of a calibration or motion estimate on real images.

The optional `normalize=True` argument changes the numerical conditioning of the fit when the rays are unevenly distributed. The real-data example uses it during re-fitting. See [the API reference](../reference/mvg.md) for the parameter and the [derivation](../explain/two_view_geometry.md) for its assumptions.

## 4. Select a physically consistent pose { #4-decompose-and-pick-the-physical-pose-the-cheirality-step }

The essential matrix gives four rotation-and-translation candidates: two rotations, each paired with either sign of the translation direction. `recover_pose` reconstructs points for the candidates and uses positive depth to select a pose.

### Four candidates, one physical pose

The positive-depth check is called **cheirality**. For wide-angle cameras, positive depth means positive distance along the observed ray, not a positive camera `z` coordinate. A valid ray can point more than 90° away from the optical axis and therefore have a negative `z` component.

Using a `z > 0` test would incorrectly reject those observations. This is related to the distinction between image coverage and projection validity in [the validity lesson](03_projection_validity.md#2-the-validity-test-is-a-half-space-not-z-0), but the checks answer different questions: whether a ray belongs to the model's domain, and whether a reconstructed point lies along the observed direction.

### Check a synthetic scene through Double Sphere

The first example created rays directly. This program adds a camera model to the calculation: project scene points into two fisheye images, unproject the valid pixels, and recover the pose from those rays.

<details markdown="1">
<summary>Open the complete runnable program</summary>

{* docs_src/learn/two_view_geometry_on_rays/double_sphere_roundtrip.py hl[40,41,43,44,46] *}

</details>
<div class="termy">

```console
$ python -m docs_src.learn.two_view_geometry_on_rays.double_sphere_roundtrip
valid pairs          : 60
rotation error       : 1.21e-06 deg
translation-dir error: 0.00e+00 deg
```

</div>

All 60 pairs are valid for this scene and model. The rotation error is about `1.2e-6°`, below the test's `1e-3°` tolerance. Camera inversion, matrix decomposition, and floating-point arithmetic contribute to the final numerical difference. This remains a consistency check on a known synthetic scene.

<figure markdown="span">
![Double Sphere round-trip error compared with the regression-test tolerance](../assets/learn/two_view_roundtrip.png){ loading=lazy }
<figcaption>The recorded rotation error is 1.21×10⁻⁶°, compared with the test tolerance of 1×10⁻³°. The comparison describes this sampled scene.</figcaption>
</figure>

If you move points outside a camera's valid domain, discard pairs for which either camera's mask is false. Check that enough valid correspondences remain before calling the estimator.

## 5. Reject incorrect matches with RANSAC { #5-make-it-robust-ransac-against-wrong-matches }

A real image matcher can pair different scene points by mistake. Fitting all such pairs as if they were correct can produce a poor pose estimate.

**RANSAC**, short for Random Sample Consensus, repeatedly estimates a candidate from a small sample, counts the matches that agree with it, and re-fits using the agreeing set. Those accepted matches are called **inliers**; rejected matches are **outliers**.

`ransac_relative_pose` uses an angular Sampson residual, expressed in radians, to score agreement. An angular threshold can be interpreted across the image, where the angle represented by one pixel varies with the lens mapping.

### Corrupt 30% of the matches

This example gives each of 120 matches a 30% chance of being replaced by a random direction. The actual corrupted count depends on the seeded draw. It compares a fit using all pairs with the RANSAC result.

<details markdown="1">
<summary>Open the complete runnable program</summary>

{* docs_src/learn/two_view_geometry_on_rays/ransac_vs_naive.py hl[47,50] *}

</details>
<div class="termy">

```console
$ python -m docs_src.learn.two_view_geometry_on_rays.ransac_vs_naive
naive  rotation error : 26.78 deg
RANSAC rotation error : 0.107 deg
RANSAC trans-dir error: 0.274 deg
inlier precision/recall: 0.989 / 1.000  (92/120)
```

</div>

### Interpret the comparison { #naive-vs-robust }

| Quantity in this example | Fit using all pairs | RANSAC |
|---|---|---|
| Rotation error | 26.78° | 0.107° |
| Translation-direction error | Not reported | 0.274° |
| Inlier precision | Not reported | 0.989 |
| Inlier recall | Not reported | 1.000 |

**Precision** is the fraction of accepted matches that are actually correct. **Recall** is the fraction of correct matches that were accepted. This run accepts 92 of 120 matches and retains all the genuinely correct ones, with one incorrect match also accepted.

The regression test requires rotation error below `0.5°`, translation-direction error below `2.0°`, precision above `0.95`, and recall above `0.9`. Those are checks on this controlled example, not accuracy promises for arbitrary images.

<figure markdown="span">
![Sorted angular residuals for the RANSAC example](../assets/learn/two_view_ransac.png){ loading=lazy }
<figcaption>The plot compares the matches' angular residuals with the example's 0.005 rad acceptance threshold. Low residual alone does not reveal whether a match is correct; the synthetic setup supplies that ground truth.</figcaption>
</figure>

When few matches are correct, RANSAC is less likely to draw a sample containing only correct pairs. Increasing `max_iters` above its default of `1000` gives it more attempts, at extra compute cost; success is still not guaranteed.

## 6. Run the real-image example { #6-on-real-data-a-tum-vi-fisheye-pair }

The companion program uses two TUM-VI `room1` frames. Complete the [TUM-VI setup](README.md#setup-once) before running it. It tracks image features between the frames, converts their pixels to calibrated rays, and calls `ransac_relative_pose`.

The tracker is Kanade–Lucas–Tomasi, abbreviated **KLT**: it follows small image patches between frames. The example reuses the tracker from [the trajectory program](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/09_monocular_vo_tumvi.py).

### Run the example

The following is recorded output from [the real-image program](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/11_two_view_pose_tumvi.py):

<div class="termy">

```console
$ python examples/11_two_view_pose_tumvi.py --start 400 --gap 4
camera: KannalaBrandtModel  fx=190.98 cx=254.93
frames 400 -> 404: 22 KLT matches
valid bearing pairs: 22 / 22

RANSAC relative pose (20 inliers / 22 = 90.9%):
  inlier Sampson residual: median 2.01e-02 rad  max 2.59e-02 rad  (~1.149 deg)
  recovered |t| direction vs mocap baseline: ~108.3 deg (coarse; camera != world frame)
```

</div>

The recorded image pair produced 22 tracked matches, of which RANSAC accepted 20. Its median angular residual was about `0.02 rad`, or `1.1°`. Do not compare that number directly with the earlier `5.69e-16` algebraic residual: they are different quantities.

The reported angle of approximately `108°` is **not a validated translation error**. The recovered translation and the motion-capture baseline are expressed in different coordinate systems. Their camera-to-body transformation and reference-point offset must be accounted for before making an accuracy comparison.

The printed camera model is Kannala–Brandt because that is the calibration supplied with TUM-VI. The estimator still receives rays, as it did for the Double Sphere example. These observations demonstrate the input workflow; they do not establish motion accuracy on this sequence.

## Vary motion, noise, and matching errors { #try-it-yourself }

Change one thing at a time and compare the output with the unchanged program:

1. Change the synthetic rotation from `0.6` to `0.05`, then add observation noise and repeat. This changes the rotation; it does not, by itself, change the translation baseline. Record what you observe rather than assuming a smaller rotation must increase error.
2. In the RANSAC example, change the corruption probability from `0.30` to `0.50`, then `0.70`. Compare the number of accepted matches, precision, recall, and pose errors.
3. Run the real-image example with `--gap 1` and `--gap 12`. Compare surviving track counts and angular residuals. These measurements alone do not identify which pose is more accurate.

## Refine the pose and continue { #refining-the-pose }

`refine_two_view` uses the initial pose as a starting point for iterative refinement. It adjusts the rotation and translation direction to reduce angular reprojection error. The optimization uses Levenberg–Marquardt; see [the API](../reference/mvg.md) for its parameters and constraints.

Continue with [stereo depth](stereo_depth.md) to estimate distances using calibrated camera relationships, or [trajectory estimation](visual_odometry.md) to connect several views. A full lesson on the optimization machinery is still [planned](../ROADMAP.md#learning-curriculum).
