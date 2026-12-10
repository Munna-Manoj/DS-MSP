---
description: "Look up TI LDC displacement-mesh generation, binary mesh handling, and export validation interfaces."
---

<span id="ds_mspldc"></span>

# TI lens-correction mesh API

Generate and check a displacement mesh for TI Jacinto lens distortion correction hardware with `ds_msp.ldc`. The mesh stores where each output image location samples the camera image.

Follow [the LDC export guide](../how-to/export_ldc_mesh.md) for a complete example and board setup. Use `write_ldc_mesh` to write the device’s binary layout; a NumPy array dump has a different layout. Inspect overflow, folded cells, and sampled approximation error before loading the board.

::: ds_msp.ldc
