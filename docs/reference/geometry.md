---
description: "Look up shared pose, rotation, resection, averaging, and covisibility-graph geometry functions."
---

<span id="ds_mspgeometry"></span>

# Rotation, pose, and correspondence geometry

Estimate a camera pose from matching 3D points and image measurements, combine several pose estimates or find cameras that share observations.

Use [perspective-n-point (PnP) estimation](../how-to/solve_pnp_on_fisheye.md) when the lens calibration is known. **Resection** fits a projection matrix to pairs of known 3D points and their measured image positions. For several cameras, a covisibility graph links cameras that observed the same target.

::: ds_msp.geometry
