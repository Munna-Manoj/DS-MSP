---
description: "Look up sphere-sweep stereo, inverse-depth sampling, point recovery, and rectification interfaces."
---

<span id="ds_mspstereo"></span>

# Stereo-depth API

Supply a reference image and one or more calibrated views of the same scene. For each pixel, a sphere sweep tests distances along its viewing ray and selects the distance with the lowest mean absolute intensity difference.

<details class="field-guide" markdown="1">
<summary>Read a depth hypothesis alongside its cost</summary>

Change the trial distance. Watch where the candidate point lands in the right image and how the intensity difference changes. Repeated patterns can give several distances equally low costs.

<div data-field="sweep"></div>

[Pair, calibration and data credit](../learn/stereo_depth.md#test-a-real-stereo-pair)

</details>

Each camera transform must map points from the reference frame into the corresponding source frame. Express candidate distances and camera translations in the same unit. The output is distance along the ray, which differs from forward depth away from the optical axis.

The validity mask marks **pixels** with at least one supported distance. Also exclude invalid reference rays and inspect the cost curve for ambiguous matches. See [stereo depth](../learn/stereo_depth.md) for a complete example.

## Estimate dense depth

Provide a reference image, calibrated source views, and candidate distances. Inspect the cost and validity arrays alongside the selected depth.

::: ds_msp.stereo.sphere_sweep.sphere_sweep
    options:
      heading_level: 3

## Sampling, points, and rectification

Create inverse-depth candidates, recover 3D points from range estimates, or build a rectified view for image matching.

::: ds_msp.stereo
    options:
      heading_level: 3
