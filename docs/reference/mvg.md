---
description: "Look up bearing-vector essential matrices, relative pose, RANSAC estimation, and triangulation functions."
---

<span id="ds_mspmvg"></span>

# Multi-view geometry API

Estimate relative camera motion and 3D points from matched viewing directions with `ds_msp.mvg`. Inputs are bearing vectors from calibrated pixels, not raw fisheye pixel coordinates.

The [two-view lesson](../learn/08_two_view_geometry_on_rays.md) supplies a complete example. Relative translation has unknown scale unless another measurement fixes it. RANSAC selects a consistent subset of matches; triangulation estimates where their viewing rays meet.

::: ds_msp.mvg
