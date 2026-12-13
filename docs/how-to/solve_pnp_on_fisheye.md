---
description: "Estimate camera pose from 3D points and fisheye pixels using bearing rays, validity masks, and RANSAC."
---

# Solve PnP on raw fisheye points

Match each measured corner in a fisheye photo with its known 3D position on the board. **Perspective-n-Point** (PnP) estimates the rotation and translation that take the board coordinates into the camera frame.

<details class="field-guide" markdown="1">
<summary>Recover the board pose from one calibrated image</summary>

Select a corner. Keep its measured pixel fixed and compare the deliberately shifted board, the initial pose and the refined pose. Watch how the predicted pixel moves as the board changes position and orientation.

<div data-field="pose"></div>

</details>

For your own data, prepare the camera calibration and the paired points.

- [Install DS-MSP](../learn/install.md), which includes OpenCV and NumPy as dependencies.
- Load the lens parameters for your photograph. If you need to estimate them first, follow [single-camera calibration](../CALIBRATE_GUIDE.md).
- Supply at least four usable point pairs for a flat board. If the 3D points are spread through space, use at least six pairs for the full-sphere solver. Match the row order in the two arrays. See [common failures](#common-failures) if the solver rejects the pose.

For the synthetic examples, follow [the source setup](../learn/README.md#setup-once) and run the commands from the repository root. The programs generate the camera, points and pixels without a dataset download.

## Why the camera model matters { #why-cv2solvepnp-fails-here }

For each measured pixel, the calibrated lens gives a **bearing**, a unit vector pointing along the viewing ray. The same raw pixel can mean different directions under a pinhole and a fisheye calibration.

DS-MSP first recovers those directions and removes any that the [calibrated lens rejects](../explain/projection_validity_and_fov.md). The next step depends on which way the rays point.

- If all rays point safely forward, intersect them with a plane one unit ahead of the camera. OpenCV can solve for the pose using these normalized plane coordinates.
- A sideways ray is parallel to the plane. A ray pointing behind the camera never reaches it. For these cases DS-MSP can solve directly on the directions. It uses the flat-board solver for coplanar points or a 3D solver for six or more points spread through space.

On success, the translation gives the board origin in camera coordinates, in the same units as your board points. To check the pose, transform the corners into the camera frame and project them back through the calibrated lens. Compare the predicted pixels with the original measurements.

## The clean-data entry points

Choose the camera method if you already have a calibrated Double Sphere object. Choose the wrapper if your application stores a camera matrix and distortion coefficients separately.

Both examples place 40 points in front of a virtual camera with a known pose. They project the points through the Double Sphere model and use the resulting pixels to estimate the pose. Because all rays point forward, both calls use the normalized plane.

### Object API: `cam.solve_pnp`

{* docs_src/how_to/solve_pnp_on_fisheye/solve_pnp_basic.py hl[33,34] *}

<div class="termy">

```console
$ python -m docs_src.how_to.solve_pnp_on_fisheye.solve_pnp_basic
True 40
rotation error: 0.00e+00 deg
translation error: 0.00e+00 m
```

</div>

All 40 points give usable directions. The iterative solver recovers the known pose on these noiseless inputs. The example prints rotation errors below 0.00001° and translation errors below one trillionth of a metre as zero.

With real detections you rarely know the true pose. Inspect the pixel gaps across the board, especially at the edges, before using the result.

### Functional wrapper: `ds_cv.solvePnP`

Pass the Double Sphere camera matrix and the two shape parameters to the wrapper. It converts the input to the same representation used by the camera method.

{* docs_src/how_to/solve_pnp_on_fisheye/solve_pnp_cv_wrapper.py hl[31,32] *}

<div class="termy">

```console
$ python -m docs_src.how_to.solve_pnp_on_fisheye.solve_pnp_cv_wrapper
True (3, 1) (3, 1)
rotation error: 0.00e+00 deg
translation error: 0.00e+00 m
```

</div>

The pose errors match the first example because the wrapper calls the same solver.

### Return-shape differences

The two entry points differ only in the shape of what comes back:

- `cam.solve_pnp` returns squeezed `(3,)` `rvec`/`tvec`.
- `ds_cv.solvePnP` returns `(3, 1)` column vectors, matching `cv2.solvePnP`'s native shape.
- Both return `(False, ...)` if fewer than 4 usable points remain after unprojection.

## Choose the robust estimator for mismatched points

If one pixel is paired with the wrong board corner, a fit that trusts every pair can move the whole board to reduce that error. Set a pixel tolerance for correctly paired points. The robust solver limits the influence of larger discrepancies and returns a mask identifying the pairs it accepted.

Where to find it:

- Import it from `ds_msp` or `ds_msp.ops`. This form works with every modern camera-model object.
- The legacy `DoubleSphereCamera` also provides `cam.solve_pnp_robust(...)` as a wrapper.

The default robust solver uses graduated non-convexity with truncated least squares (GNC-TLS). It starts with all valid directions and progressively limits the cost of large errors. Random sample consensus (RANSAC) instead tests poses generated from small subsets.

| API | Use it when | Robust mechanism |
| :-- | :-- | :-- |
| `solve_pnp_robust(cam, ...)` | default for noisy or mismatched correspondences | deterministic all-data GNC-TLS with locally calibrated `noise_bound_px` |
| `solve_pnp_ransac(cam, ...)` | an integration explicitly requires classic RANSAC behavior | seeded random minimal samples with locally calibrated `thresh_px` |

Both estimators work directly on the complete bearing sphere, given four (coplanar) or six (non-coplanar) bearings.

- GNC-TLS uses a deterministic sequence of fits. Numerical results can still vary across platforms.
- Only the compatibility RANSAC API keeps a forward-only, normalized-plane fallback for an undersized non-coplanar bearing set.

Optional refinement uses the accepted pairs to improve the pose. The solver then checks the candidate against the entire observation set.

- Count how many valid pairs lie within the pixel tolerance.
- Keep the new pose only if that count stays the same or increases and the total cost with large errors capped does not rise.
- The rationale is in [ADR-0021](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0021-bearing-gnc-tls-pnp.md).

### Optional: interpret the bearing loss

Imagine placing two points one unit from the camera, one along the measured ray and one along the predicted ray. The straight line joining those points is a chord. Its length measures disagreement between directions.

Squaring the chord length gives a cost that depends only on angular separation. For an isotropic von Mises–Fisher distribution, a directional noise model with the same spread in all tangent directions, this cost is proportional to the negative log likelihood up to an additive constant at fixed concentration.

The same angle can span different numbers of pixels at the center and edge of a fisheye image. DS-MSP uses the local derivative of the projection to scale the chord error in pixel units. Since the scale depends on position and direction, the fixed isotropic interpretation no longer applies.

GNC-TLS caps the cost of a large error after this scaling. A robust fit can still converge to a local minimum.

## Contrast: pinhole PnP on the same points

Repeat the 40-point experiment with the original fisheye pixels, the same camera matrix and zero pinhole distortion. The following call deliberately skips the conversion from pixels to calibrated directions.

{* docs_src/how_to/solve_pnp_on_fisheye/pinhole_contrast.py hl[29,31] *}

<div class="termy">

```console
$ python -m docs_src.how_to.solve_pnp_on_fisheye.pinhole_contrast
cv2 rotation error: 0.57 deg
cv2 translation error: 1.37 m
```

</div>

The 0.57° rotation error and 1.37 m translation error measure the consequence of using the wrong viewing directions in this example. OpenCV also performed the successful forward solve above, after DS-MSP supplied the correct plane coordinates.

## Common failures

Start with these common symptoms:

| Symptom | Cause | Fix |
| :-- | :-- | :-- |
| Pose is degrees off, no error raised | Used `cv2.solvePnP` with pinhole `K` on raw fisheye pixels | Switch to `cam.solve_pnp` / `ds_cv.solvePnP` |
| `solve_pnp` returns `(False, None, None)` | Too few usable points or an unsuccessful pose estimate | Inspect the validity mask and the point layout. Add corners across the image. |
| Recovered pose flips or is unstable | Degenerate/near-degenerate point layout, incorrect 3D↔2D ordering, or too many outliers | Verify correspondence ordering; use `solve_pnp_robust`; add spatially diverse points |

For a flat board, use at least four valid pairs. For a target with points at different depths, the robust solver needs six. With fewer than six non-coplanar points, the standard and RANSAC paths can fall back to a plane solve if four forward pairs remain. That fallback excludes peripheral directions that do not intersect the plane.

The [pose implementation](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/ops/pose.py) shows the selection between the direct bearing solution for 3D points (ADR-0018) and the planar board solution (ADR-0019).

<span id="related"></span>

## Continue with ray geometry

If you have matches between two photos but no known 3D points, use [two-view geometry on rays](../learn/08_two_view_geometry_on_rays.md) to estimate relative pose. For the limits of each viewing direction, see [projection validity and field of view](../explain/projection_validity_and_fov.md).

---

*Source:*
[`ds_msp/ops/pose.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/ops/pose.py) ·
[`DoubleSphereCamera.solve_pnp`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/model.py) ·
[`DoubleSphereCamera.solve_pnp_robust`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/model.py) ·
[`ds_msp.cv.solvePnP`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/cv.py)
