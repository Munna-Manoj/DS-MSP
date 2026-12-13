---
description: "Look up camera calibration services, target definitions, observation handling, and calibration result interfaces."
---

# Camera calibration API

Match known points on a calibration board to their measured image pixels. The solver estimates the lens parameters and a board pose for each view, giving the board’s position and orientation relative to the camera.

<details class="field-guide" markdown="1">
<summary>Which variables are fitted in this example?</summary>

The demonstration keeps the lens and board dimensions fixed. Each loss function changes how the solver weighs large errors when estimating the pose. Compare the deliberately displaced corner with the median error of the remaining corners.

<div data-field="loss"></div>

</details>

See [calibration in Python](../how-to/calibrate_any_model.md) for a short program or [the camera calibration lesson](../learn/capstone_calibrating_a_real_camera.md) for a worked example.

::: ds_msp.calib

## Pixel covariances

Use a covariance matrix to describe uncertainty in the two measured pixel coordinates of each corner. For a view with N corners, supply one matrix per corner.

- Shape `(N, 2, 2)`, in squared pixels.
- Each matrix must be finite, symmetric and positive definite.
- `calibrate(..., pixel_covariances=[...])` accepts one array (or `None`) per view.
- `calibrate_camera` forwards covariances supplied by its board adapter.
- `None` retains unit weights.
- Detectors do not currently estimate calibrated measurement covariances automatically.

The solver uses the supplied covariance to transform each pixel error and its derivatives together. After this step, called **whitening**, the robust loss and noise bounds operate in units of measurement uncertainty. The reported reprojection errors remain in pixels.

Pixel covariance is rejected for angular rig residuals until its propagation into bearing space is implemented.

## Checkerboard adapter

When only part of a checkerboard is visible, the sector-based detector uses the following metadata to establish where corner numbering starts.

- An oversized unmarked grid has a view-local origin, suitable for independent single-camera poses.
- A marked grid uses the type-4 metadata corner as its origin.
- Shared multi-camera correspondence identity must not be inferred from an unmarked partial grid.

An oversized board can produce more corners than the requested grid size. Use the correspondence interface to obtain matching board coordinates.

| Operation | Interface |
|---|---|
| Detect image corners | `detect_corners` |
| Pair image corners with board points | `detect_correspondences` |

Observation containers reject nonfinite measurements and invalid covariance matrices. ChArUco
also rejects collinear, repeated-ID and out-of-image detections.

A passing training fit describes how closely the model predicts the observed pixels. Check distances or poses against independent measurements before claiming physical accuracy.
