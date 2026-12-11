---
description: "Look up DS-MSP’s OpenCV-compatible camera operations and their model-specific projection and pose behavior."
---

<span id="ds_mspcv"></span>

# OpenCV-style Double Sphere functions

Use `ds_msp.cv` when adapting an OpenCV-style workflow to a Double Sphere camera. The call shapes resemble `cv2.fisheye`, but `D` contains Double Sphere parameters `[xi, alpha]`.

The Double Sphere distortion parameters are not interchangeable with OpenCV’s four fisheye distortion coefficients. Some compatibility arguments are ignored, as documented below, and these wrappers do not return validity masks. For multiple models and explicit masks, use [the camera classes](models.md) and [image operations](ops.md).

::: ds_msp.cv
