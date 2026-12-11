---
description: "Look up model-independent undistortion and pose-estimation services built on the DS-MSP CameraModel interface."
---

<span id="ds_mspops"></span>

# Image correction and pose operations

Correct image coordinates, reproject images, or estimate camera pose with `ds_msp.ops`. These operations accept the common camera-model interface.

Use `Undistorter` for a pinhole output, a chart such as `Equirectangular` for a spherical view, or `solve_pnp_robust` when pose correspondences may contain mistakes. Start with [image correction](../how-to/undistort_images.md), [reprojection charts](../learn/spherical_and_cylindrical_reprojection.md), or [pose estimation](../how-to/solve_pnp_on_fisheye.md).

::: ds_msp.ops
