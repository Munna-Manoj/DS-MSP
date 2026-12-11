---
description: "Look up observation containers, correspondences, and dataset abstractions used by calibration and rig services."
---

<span id="ds_mspdata"></span>

# Calibration observations and datasets

Store matched board points, detected pixels, and visibility masks with `ds_msp.data`. These records connect detection results to single-camera and rig calibration.

An observation describes one camera at one frame. Keep point rows and pixel rows aligned; a visibility mask selects usable correspondences. See [calibration in Python](../how-to/calibrate_any_model.md) for the parallel-list input route.

::: ds_msp.data
