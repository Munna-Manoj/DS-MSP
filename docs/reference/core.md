---
description: "Look up the CameraModel protocol, core types, and coordinate conventions shared by DS-MSP modules."
---

<span id="ds_mspcore"></span>

# Camera interface and array conventions

Project a point expressed in camera coordinates to find its pixel. Unproject a pixel to recover a unit vector pointing from the camera toward the scene. The pixel alone leaves distance along the ray unknown.

<details class="field-guide" markdown="1">
<summary>Can a pixel distinguish two distances?</summary>

Move a point along the same viewing direction. Its pixel stays fixed. When processing several points, use the returned validity mask to keep each usable pixel paired with the point that produced it.

<div data-field="sphere"></div>

</details>

Start with [projecting three points](../learn/first-steps.md) and [mask handling](../learn/validity-masks.md). A Jacobian records how pixel coordinates change with a point or model parameter. The tables below specify the array shapes.

::: ds_msp.core.contracts
