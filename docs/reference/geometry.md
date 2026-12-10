---
description: "Look up shared pose, rotation, resection, averaging, and covisibility-graph geometry functions."
---

<span id="ds_mspgeometry"></span>

# Rotation, pose, and correspondence geometry

Use `ds_msp.geometry` for pose fitting, transform averaging, and camera-connection graphs. These are lower-level building blocks shared by the calibration services.

For application code, start with [pose estimation](../how-to/solve_pnp_on_fisheye.md). PnP recovers pose from matched 3D and 2D points; resection also estimates a camera projection matrix. A covisibility graph connects cameras that observe the same target.

::: ds_msp.geometry
