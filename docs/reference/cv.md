---
description: "Look up DS-MSP’s OpenCV-compatible camera operations and their model-specific projection and pose behavior."
---

<span id="ds_mspcv"></span>

# OpenCV-style Double Sphere functions

Supply a Double Sphere camera matrix and two shape parameters. The axial shift comes first, followed by the blend weight.

The OpenCV fisheye interface expects four different coefficients. Its distortion vector is incompatible with the Double Sphere functions.

<details class="field-guide" markdown="1">
<summary>What does a new camera matrix change?</summary>

Slide balance and inspect the focal length and output coordinates. Keep the new matrix with the remapped image when handing the result to another library.

<div data-field="plane"></div>

</details>

Check each function’s entry for compatibility arguments it ignores. For explicit validity masks or other lens models, use [the camera classes](models.md) and [image operations](ops.md).

::: ds_msp.cv
