---
description: "Look up calibration and pose readers and writers for Kalibr, MC-Calib, COLMAP, and nerfstudio."
---

<span id="ds_mspio"></span>

# Camera files and pose exchange

Read or write calibrated lenses and camera poses with `ds_msp.io`. Select a format supported by the application receiving your result.

Start with [Kalibr files](../how-to/read_write_kalibr.md) or [COLMAP and nerfstudio export](../how-to/export_reconstruction.md). Format support differs by model; conversion may be needed. Check image dimensions, camera IDs, and transform direction when loading another tool’s data.

::: ds_msp.io
