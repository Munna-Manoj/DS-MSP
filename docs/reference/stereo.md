---
description: "Look up sphere-sweep stereo, inverse-depth sampling, point recovery, and rectification interfaces."
---

<span id="ds_mspstereo"></span>

# Stereo-depth API

Estimate scene distance from calibrated camera images using `ds_msp.stereo`. The sphere sweep tests distances along each reference viewing ray and compares the corresponding source-image intensities.

Follow [stereo depth](../learn/stereo_depth.md) for a complete example. Supply camera transforms and depth candidates in consistent length units. The returned validity mask identifies usable hypotheses; it does not certify depth accuracy in occluded or textureless regions.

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
