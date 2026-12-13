---
description: "Look up model-independent undistortion and pose-estimation services built on the DS-MSP CameraModel interface."
---

<span id="ds_mspops"></span>

# Image correction and pose operations

Use the calibrated camera to change how an image represents viewing directions, or estimate pose from known 3D points and their measured pixels.

<details class="field-guide" markdown="1">
<summary>Which pixel represents the same ray in two images?</summary>

Switch between cylinder and sphere. For the shared scale used here, the selected column stays fixed while the vertical coordinate changes away from the horizon.

<div data-field="cylinder"></div>

</details>

A **chart** assigns image coordinates to viewing directions. Choose the output surface or the pose operation that matches your input.

| Goal | Interface | Worked example |
|---|---|---|
| Produce a pinhole image | `Undistorter` | [Image correction](../how-to/undistort_images.md) |
| Map directions to a spherical panorama | `Equirectangular` | [Reprojection charts](../learn/spherical_and_cylindrical_reprojection.md) |
| Estimate pose when some point matches may be wrong | `solve_pnp_robust` | [Pose estimation](../how-to/solve_pnp_on_fisheye.md) |

::: ds_msp.ops
