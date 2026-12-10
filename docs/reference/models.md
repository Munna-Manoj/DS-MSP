---
description: "Look up the five DS-MSP camera classes and their projection, inverse, parameter, and Jacobian interfaces."
---

# `ds_msp.models`

The five camera models, each implementing the [`CameraModel`](core.md) contract. Pick by FOV
and required accuracy — see [Choosing a camera model](../explain/choosing_a_camera_model.md).

## Double Sphere

The Double Sphere model uses focal scales, a principal point, and the shape parameters `xi` and `alpha`. See the [worked derivation](../learn/02_double_sphere_model.md) before implementing its equations.

::: ds_msp.models.DoubleSphereModel
    options:
      heading_level: 3

## Extended Unified Camera Model (EUCM)

EUCM uses `alpha` and `beta` to describe its projection shape. Inspect its valid angular domain as well as the fitted residual.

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

UCM uses one shape parameter, `alpha`, with focal scales and the principal point. Compare its fit over your intended field before choosing it for a lens.

::: ds_msp.models.UCMModel
    options:
      heading_level: 3
