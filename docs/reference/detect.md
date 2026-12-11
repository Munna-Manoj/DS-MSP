---
description: "Look up board-detection adapters for checkerboards, ChArUco, and AprilGrid calibration observations."
---

<span id="ds_mspdetect"></span>

# Board-detection API

Turn board images into matched 3D board coordinates and 2D image pixels using `ds_msp.detect`. Choose the adapter for your printed target, then pass its observations to calibration.

ChArUco combines chessboard corners with numbered markers; AprilGrid uses numbered AprilTags. Checkerboard dimensions count interior corners, while ChArUco dimensions count squares. For image preparation, see [calibration in Python](../how-to/calibrate_any_model.md); for difficult edges, see [AprilGrid detection](../learn/robust_aprilgrid_detection.md).

::: ds_msp.detect
