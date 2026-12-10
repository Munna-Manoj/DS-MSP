---
description: Estimate a monocular trajectory from tracked pixel correspondences and evaluate aligned position error on a synthetic example.
---

# Estimate a trajectory from tracked points

Turn matching point tracks across several images into a camera trajectory. This lesson introduces DS-MSP's visual-odometry API for readers who already understand [relative motion from two views](08_two_view_geometry_on_rays.md).

## Prepare the point tracks

[Install DS-MSP](install.md) and use Python 3.10 or later. The example creates its own scene and observations; no dataset or feature detector is needed. Save the complete program below as `trajectory.py`.

`estimate_trajectory()` takes one dictionary per frame. Each dictionary maps a landmark ID to its `(u, v)` pixel. Reuse an ID only for observations of the same scene point. Consecutive frames need at least eight common points for the default estimator.

## Run a known four-frame trajectory

The example projects 80 synthetic scene points into four camera positions with equal translation increments. The landmark IDs provide exact correspondences, isolating the pose calculation from feature-tracking errors.

{* docs_src/learn/visual_odometry/tutorial_py310.py hl[17,18] *}

Run `python trajectory.py`. Expected output:

```text
camera poses: (4, 4, 4)
aligned ATE below 1e-6: True
```

`trajectory.poses` contains one camera-to-world matrix per frame, with the first camera defining the world frame. `trajectory.centers` extracts the world-frame camera positions. These output poses have the opposite direction from the world-to-camera matrices expected by the [reconstruction exporters](../how-to/export_reconstruction.md).

## Interpret the position error

Absolute trajectory error (ATE) compares estimated and reference camera centers. The example calls `ate_rmse(..., align=True)`, which aligns the trajectories before comparison, including scale by default. The result measures agreement after that alignment, not recovery of a physical distance scale.

The `True` output is a synthetic consistency check for these exact tracks and equal motion increments. It does not establish performance with image noise, occlusions, or a changing real trajectory. Use [the VO reference](../reference/vo.md) for relative pose error and alignment options.

## Supply real tracks carefully

The current API consumes correspondences; it does not detect or track image features for you. Provide a calibrated model, correctly associated tracks, and usable pixels before calling it. The implementation unprojects observations internally, so filter invalid observations when preparing your track dictionaries.

Monocular two-view translation has unknown absolute scale. DS-MSP fixes the first pair’s translation scale to 1, then uses previously triangulated landmarks shared with later pairs to propagate that scale. It takes the median ratio between established landmark distances and the new unit-scale triangulation.

Scale propagation needs overlapping, correctly matched landmarks. If no usable known landmarks connect a pair to the existing map, its scale falls back to 1; the new step may then have the wrong length relative to earlier steps. Even with overlap, noisy geometry can cause drift. The trajectory remains subject to a global scale ambiguity and does not include loop-closure optimization.

## Connect trajectory estimation to loop closure

Try adding small pixel perturbations to the generated observations and compare the aligned error with the noise-free run. Keep the same random seed so the comparison changes only the observation noise.

Continue to [verify loop closures](loop_closure_on_fisheye.md) to understand how candidate revisits are checked. Use the [multi-view reference](../reference/mvg.md) when you need the lower-level relative-pose and triangulation functions.
