---
description: Compute a sphere-sweep depth map from calibrated camera views and understand range, pose direction, and matching limitations.
---

# Estimate depth with sphere sweep

Compare calibrated camera views at candidate distances to estimate depth along each viewing ray. Use this lesson after [stereo calibration](stereo_extrinsics_calibration.md) if you need a depth calculation that works directly on fisheye images.

## Prepare calibrated views

[Install DS-MSP](install.md). The complete program below renders two views of a synthetic textured plane, so it needs no photos or dataset. Save it as `stereo_depth.py` and run it with Python 3.10 or later.

For real images, you need a calibrated model for each view and the transform from the reference camera to every source camera. DS-MSP expects `X_source = R @ X_reference + t`. The translation and candidate depths must use the same length unit.

## Sweep candidate distances

For each reference pixel, sphere sweep tests points at several distances along the pixel's unit ray. It projects each point into the source images and compares intensities. The chosen distance is the candidate with the lowest photometric cost.

{* docs_src/learn/stereo_depth/tutorial_py310.py hl[20:23] *}

Run `python stereo_depth.py`. Expected output:

```text
cost volume: (120, 120, 64)
point cloud has XYZ columns: True
central median range error below 5%: True
```

The last check evaluates only the central 50 × 50 window of this synthetic scene. It does not imply 5% accuracy across the full image or on real photos. The example retains the cost volume so you can inspect ambiguous matches rather than trusting the chosen distance alone.

## Read the three returned arrays

The depth map stores distance along a unit ray, sometimes called range. For an off-axis pixel, that distance differs from its forward `Z` coordinate. `sweep_to_points()` multiplies the ray by the selected distance to recover a reference-frame 3D point.

| Result | Shape | Meaning |
|---|---|---|
| `depth` | `(H, W)` | Selected candidate distance along each ray |
| `cost` | `(H, W, K)` | Photometric error for each of `K` depth candidates |
| `valid` | `(H, W)` | At least one hypothesis had enough usable source views |

A `True` validity entry does not mean the depth is accurate or uniquely determined. The returned mask describes usable source-view hypotheses; combine it with the reference camera’s unprojection mask before converting to points. The example uses `valid & ray_valid` for this reason. Inspect matching quality separately.

## Recognize ambiguous depth estimates

The current implementation uses per-pixel absolute intensity differences. It does not aggregate a spatial patch or enforce a smooth surface. Repeated texture, flat regions, occlusion, and exposure differences can therefore create incorrect minima. Zero baseline provides no depth information even when the output is finite.

Use candidate depths appropriate to your scene and evaluate against known geometry before relying on the result. The full cost volume uses memory proportional to `H × W × K`; start with smaller images and fewer candidates when exploring a dataset.

## Connect depth to your own rig

Replace the synthetic views with synchronized images and the transforms from [a validated rig](../rig/tutorial/07-validate.md). Check the pose direction and resolution before interpreting a depth map. The [stereo API reference](../reference/stereo.md) documents source tuples, inverse-depth sampling, and rectification alternatives.

As an exercise, reduce the candidate count from 64 to 16 while keeping the scene fixed. Compare the central error to see the effect of coarser depth sampling.
