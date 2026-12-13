---
description: "Look up calibration and pose readers and writers for Kalibr, MC-Calib, COLMAP, and nerfstudio."
---

<span id="ds_mspio"></span>

# Camera files and pose exchange

Choose the format the receiving application can read, then check whether it supports the calibrated camera model. Some formats require [model conversion](../how-to/convert_between_models.md).

After loading a file, verify the image dimensions and camera IDs. Check which coordinate system each pose maps **from** and **to**. See [Kalibr files](../how-to/read_write_kalibr.md) or [COLMAP and nerfstudio export](../how-to/export_reconstruction.md) for worked examples.

::: ds_msp.io
