---
description: "Look up TI LDC displacement-mesh generation, binary mesh handling, and export validation interfaces."
---

<span id="ds_mspldc"></span>

# TI lens-correction mesh API

Build a displacement mesh for the lens distortion correction (LDC) hardware on TI Jacinto devices. Each mesh node specifies an offset from an output location to a sampling location in the camera image.

<details class="field-guide" markdown="1">
<summary>Check a mesh entry before encoding it</summary>

The four white nodes surround the selected output pixel. Compare the interpolated source position with the position predicted by the lens model. A difference here exists even before fixed-point encoding.

<div data-field="mesh"></div>

</details>

Use the binary mesh writer documented below. A NumPy array dump has a different layout. Check for overflow, folded cells and sampling error before loading the hardware. The [LDC export guide](../how-to/export_ldc_mesh.md) covers board setup and verification.

::: ds_msp.ldc
