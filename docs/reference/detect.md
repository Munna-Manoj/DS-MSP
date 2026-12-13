---
description: "Look up board-detection adapters for checkerboards, ChArUco, and AprilGrid calibration observations."
---

<span id="ds_mspdetect"></span>

# Board-detection API

Choose the detector that matches the printed target. It pairs each detected pixel with a known 3D point in the board’s coordinate frame.

<details class="field-guide" markdown="1">
<summary>Check tag IDs before building correspondences</summary>

Select an outlined tag. The same ID should locate the same physical square in the second camera when visible. Missing detections must stay missing when the arrays are paired.

<div data-field="detect"></div>

</details>

Count interior corners for a checkerboard and squares for a ChArUco board. ChArUco identifies chessboard corners using numbered markers. AprilGrid uses a grid of numbered AprilTags.

For image preparation, see [calibration in Python](../how-to/calibrate_any_model.md). For tags near the edge of a fisheye image, see [AprilGrid detection](../learn/robust_aprilgrid_detection.md).

::: ds_msp.detect
