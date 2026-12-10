---
description: "Look up the CameraModel protocol, core types, and coordinate conventions shared by DS-MSP modules."
---

<span id="ds_mspcore"></span>

# Camera interface and array conventions

Use `CameraModel` to write code that accepts any supported camera class. A model maps camera-frame points to image pixels and pixels to unit viewing directions; both `project` and `unproject` return validity masks.

Start with [projecting three points](../learn/first-steps.md) and [mask handling](../learn/validity-masks.md). A Jacobian records how pixel coordinates change with a point or model parameter. The tables below specify the array shapes.

::: ds_msp.core.contracts
