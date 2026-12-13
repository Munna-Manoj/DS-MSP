---
description: "Look up the five DS-MSP camera classes and their projection, inverse, parameter, and Jacobian interfaces."
---

# `ds_msp.models`

Choose a camera model that covers the viewing directions your application needs. [Compare models](../explain/choosing_a_camera_model.md) on the same measured pixels using the shared [camera interface](core.md).

<details class="field-guide" markdown="1">
<summary>Inspect the effect of one Double Sphere parameter</summary>

Hold the viewing directions fixed. Change the axial shift, then the blend weight. Compare the pixel shifts at the centre and edge of the board for each dimensionless change.

<div data-field="lens"></div>

</details>

## Double Sphere

The focal scales set the image scale in pixels. The principal point is where the optical axis lands in the image. Double Sphere also uses an axial shift and a blend weight. The [worked derivation](../learn/02_double_sphere_model.md) explains their roles.

::: ds_msp.models.DoubleSphereModel
    options:
      heading_level: 3

## Extended Unified Camera Model (EUCM)

EUCM uses two shape parameters. Check which directions produce valid pixels as well as how closely those pixels match the measurements.

::: ds_msp.models.EUCMModel
    options:
      heading_level: 3

## Kannala-Brandt (KB)

Kannala–Brandt uses four polynomial distortion coefficients in addition to focal scales and the principal point. Its inverse uses numerical root finding within the supported branch.

::: ds_msp.models.KannalaBrandtModel
    options:
      heading_level: 3

## Radial-Tangential (RadTan / OpenCV pinhole)

RadTan combines perspective projection with radial and tangential distortion. It requires forward-facing rays and does not represent a full-sphere fisheye mapping.

::: ds_msp.models.RadTanModel
    options:
      heading_level: 3

## Unified Camera Model (UCM)

UCM uses a single shape parameter alongside the focal scales and principal point. Check the fit across the field of view you plan to use.

::: ds_msp.models.UCMModel
    options:
      heading_level: 3
