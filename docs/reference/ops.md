---
description: "Look up model-independent undistortion and pose-estimation services built on the DS-MSP CameraModel interface."
---

# `ds_msp.ops`

Model-agnostic services built on top of any `CameraModel`:

- Undistortion: `Undistorter`.
- Pose estimation: `solve_pnp`, the recommended deterministic `solve_pnp_robust`, and the compatibility `solve_pnp_ransac`.

See
[Undistort images](../how-to/undistort_images.md) and
[Solve PnP on a fisheye](../how-to/solve_pnp_on_fisheye.md) for task recipes.

::: ds_msp.ops
