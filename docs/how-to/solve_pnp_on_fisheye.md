---
description: "Estimate camera pose from 3D points and fisheye pixels using bearing rays, validity masks, and RANSAC."
---

# Solve PnP on raw fisheye points

Recover camera pose from known 3D points and matching fisheye pixels. Use this guide when a calibrated wide-angle camera must be included in a pose-estimation pipeline.

PnP (Perspective-n-Point) means solving for camera pose from n known 3D points and their 2D projections. A naive pinhole PnP only considers points with `z > 0`, so it has no concept of the wider region a fisheye sees.

For *why* the fisheye model's real validity boundary is an angular domain rather than
`z > 0`, and how much further it reaches, see
[Projection validity and FOV](../explain/projection_validity_and_fov.md).

What you need:

- `ds_msp` installed, plus `opencv-python` and `numpy` (both come with it).
- A calibrated camera, here a Double Sphere model with known intrinsics. To calibrate first, start with [single-camera calibration](../CALIBRATE_GUIDE.md).
- At least **4 model-valid correspondences** for a coplanar target, or 6 for a non-coplanar full-sphere solve (see [Common failures](#common-failures)).


For the Python example modules on this page, follow [the source-repository setup](../learn/README.md#setup-once) and run `python -m docs_src...` from the repository root. Bundled-example programs do not require the optional TUM-VI download.

## Why `cv2.solvePnP` fails here

`cv2.solvePnP` assumes a pinhole projection: a 3D point maps to a pixel through one focal length and an optional polynomial distortion. A fisheye lens does not project that way.

Past about 90° the pinhole math has no valid pixel at all. Feed raw fisheye pixels to `cv2.solvePnP` and it silently fits the wrong model, returning a pose that is degrees off.

`ds_msp` solves the right problem in three steps:

1. **Unproject** each pixel to a 3D unit bearing ray (a direction the lens sees) with the
   calibrated camera model.
2. **Keep** every ray the model marks `valid`. A negative ray `z` is not discarded for lying past 90° off-axis.
3. **Select by geometry.** Forward-only observations use the normalized-plane solve. With peripheral rays, non-coplanar targets use a bearing DLT (ADR-0018) and coplanar boards a bearing homography (ADR-0019).

You get a `(success, rvec, tvec)` triple. Inspect the success flag and residuals; calibration error, mismatches, and degenerate point layouts can still prevent a reliable pose.

## The clean-data entry points

Two equivalent calls do the same non-robust solve. Pick the object API when you already hold a camera, or the functional wrapper to replace an existing `cv2.solvePnP` call site.

Both examples build the same synthetic scene: a known pose, and 40 world points projected through a Double Sphere model into fisheye pixels, then recovered.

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

All 40 points are model-valid, and the recovered pose matches ground truth to
the float64 round-off floor.

`cv2.SOLVEPNP_ITERATIVE` is an iterative Levenberg-Marquardt refine, not a closed-form solve. Here the data is noiseless and the model exactly invertible, so it converges to machine round-off.

Details of the printed zeros:

- The example normalizes display-only noise below `1e-05°` and `1e-12 m` to zero.
- Any larger error stays visible and fails its mirrored test.
- On real detections, measure the reprojection error and spatial coverage. This noiseless run does not establish noise robustness or guarantee subpixel accuracy.

### Functional wrapper: `ds_cv.solvePnP`

`ds_cv.solvePnP` takes `K` and `D` instead of a camera object, so it drops into an existing
`cv2.solvePnP` call site with minimal changes:

{* docs_src/how_to/solve_pnp_on_fisheye/solve_pnp_cv_wrapper.py hl[31,32] *}

<div class="termy">

```console
$ python -m docs_src.how_to.solve_pnp_on_fisheye.solve_pnp_cv_wrapper
True (3, 1) (3, 1)
rotation error: 0.00e+00 deg
translation error: 0.00e+00 m
```

</div>

Same scene, same solve, identical error — the wrapper is a thin shim over `cam.solve_pnp`,
not a different algorithm.

### Return-shape differences

The two entry points differ only in the shape of what comes back:

- `cam.solve_pnp` returns squeezed `(3,)` `rvec`/`tvec`.
- `ds_cv.solvePnP` returns `(3, 1)` column vectors, matching `cv2.solvePnP`'s native shape.
- Both return `(False, ...)` if fewer than 4 usable points remain after unprojection.

## Choose the robust estimator for mismatched points

Use `solve_pnp_robust(cam, ...)` when detections can contain gross mismatches. It runs GNC-TLS (Graduated Non-Convexity with a Truncated-Least-Squares loss) on every model-valid unit bearing, then returns a hard inlier mask. GNC-TLS is a deterministic robust solve driven by an explicit inlier-noise bound.

Where to find it:

- Import it from `ds_msp` or `ds_msp.ops`. This form works with every modern camera-model object.
- The legacy `DoubleSphereCamera` also provides `cam.solve_pnp_robust(...)` as a wrapper.

The robust choices have deliberately different contracts:

| API | Use it when | Robust mechanism |
| :-- | :-- | :-- |
| `solve_pnp_robust(cam, ...)` | default for noisy or mismatched correspondences | deterministic all-data GNC-TLS with locally calibrated `noise_bound_px` |
| `solve_pnp_ransac(cam, ...)` | an integration explicitly requires classic RANSAC behavior | seeded random minimal samples with locally calibrated `thresh_px` |

Both estimators work directly on the complete bearing sphere, given four (coplanar) or six (non-coplanar) bearings.

- GNC-TLS does not sample minimal sets, so it does not depend on random minimal-set sampling. Numerical results can still vary across platforms.
- Only the compatibility RANSAC API keeps a forward-only, normalized-plane fallback for an undersized non-coplanar bearing set.

With `refine=True`, each bearing path polishes only its hard consensus:

- The candidate is rescored over all valid bearings.
- It is accepted only if support does not fall and the truncated local-pixel bearing score does not increase.
- The rationale is in [ADR-0021](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0021-bearing-gnc-tls-pnp.md).

### Optional: interpret the bearing loss

A **bearing** is a unit viewing direction. A chordal residual measures the straight-line distance between two such directions on the unit sphere.

The unweighted base residual is the squared chordal distance between observed and predicted unit rays. With one fixed concentration, that is an affine rescaling of the negative log likelihood under an isotropic von Mises–Fisher distribution on the sphere.

The public pixel-bound path whitens each chord with a ray-varying anisotropic metric derived from `CameraModel.project_jacobian`. That makes the threshold truthful in local pixel units, but it is no longer one fixed-concentration isotropic vMF likelihood.

GNC-TLS supplies the gross-outlier model by truncating and graduating this whitened inlier cost. None of these interpretations makes the nonlinear pose solve globally certifiable.

## Contrast: pinhole PnP on the same points

Hand the *same* fisheye pixels to `cv2.solvePnP` with the camera's pinhole `K`. It fits the wrong model:

{* docs_src/how_to/solve_pnp_on_fisheye/pinhole_contrast.py hl[29,31] *}

<div class="termy">

```console
$ python -m docs_src.how_to.solve_pnp_on_fisheye.pinhole_contrast
cv2 rotation error: 0.57 deg
cv2 translation error: 1.37 m
```

</div>

That is a `0.57°` rotation and `1.37 m` translation error from the *same* data. The gap is the fisheye distortion that `cv2.solvePnP` cannot model.

## Common failures

Start with these common symptoms:

| Symptom | Cause | Fix |
| :-- | :-- | :-- |
| Pose is degrees off, no error raised | Used `cv2.solvePnP` with pinhole `K` on raw fisheye pixels | Switch to `cam.solve_pnp` / `ds_cv.solvePnP` |
| `solve_pnp` returns `(False, None, None)` | Too few model-valid points: fewer than 4 for a coplanar target, or fewer than 6 for a non-coplanar full-sphere solve | Add valid correspondences and inspect `model.unproject(...)[1]` |
| Recovered pose flips or is unstable | Degenerate/near-degenerate point layout, incorrect 3D↔2D ordering, or too many outliers | Verify correspondence ordering; use `solve_pnp_robust`; add spatially diverse points |

The solver drops any pixel that unprojects to an invalid ray before it solves.

This how-to's synthetic scene keeps every point in the forward hemisphere (`z > 0`), so it uses the classic normalized-plane solve. When valid correspondences extend past 90°, `solve_pnp` keeps them:

- A **non-coplanar** target uses the bearing DLT from ADR-0018.
- A **coplanar** board uses the bearing homography from ADR-0019.

On failure:

- `solve_pnp_robust` returns failure below its minimum usable set (4 coplanar, 6 non-coplanar).
- The clean and compatibility APIs may use their legacy normalized-plane solve when at least four forward correspondences remain. Otherwise they also return failure.

<span id="related"></span>

## Continue with ray geometry

- **Two views instead of one:** [Two-view geometry on rays](../learn/08_two_view_geometry_on_rays.md) recovers the *relative* pose between two fisheye cameras from matched points, with no known 3D.
- **The geometry behind the filter:** [Projection validity and FOV](../explain/projection_validity_and_fov.md) covers the real validity boundary (an angular domain, not `z > 0`).

---

*Source:*
[`ds_msp/ops/pose.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/ops/pose.py) ·
[`DoubleSphereCamera.solve_pnp`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/model.py) ·
[`DoubleSphereCamera.solve_pnp_robust`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/model.py) ·
[`ds_msp.cv.solvePnP`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/cv.py)
