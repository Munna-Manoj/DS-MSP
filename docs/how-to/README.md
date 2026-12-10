---
description: Choose a practical DS-MSP guide for calibration, conversion, image processing, pose estimation, or exporting a calibrated camera.
---

# Complete a task

Choose a guide based on the result you need. Each guide names the required inputs and shows how to inspect the output; start with [the book](../learn/book.md) if you are still learning the camera concepts.

## Fit or convert a camera

Use board observations to estimate a calibration, or start from an existing calibrated model.

| Your starting point | Guide |
|---|---|
| Board observations and a model to fit | [Calibrate any model](calibrate_any_model.md) |
| A calibrated camera model | [Convert between camera models](convert_between_models.md) |
| A saved `.dsl` lens file | [Convert from lensinfo](convert_with_lensinfo.md) |
| Photos and a browser workflow | [Calibrate in Studio](../studio-tutorial/index.md) |

## Work with images and poses

These tasks use a calibrated camera. Check image resolution and coordinate conventions before reusing its parameters.

| You want to… | Guide |
|---|---|
| Produce a pinhole view of a fisheye image | [Undistort an image](undistort_images.md) |
| Estimate camera pose from 3D points and image observations | [Solve PnP on a fisheye](solve_pnp_on_fisheye.md) |

## Exchange or export a calibration

Choose the output format your destination expects. The export guides explain model compatibility and any additional runtime requirements.

| Destination | Guide |
|---|---|
| Kalibr camera files | [Read and write Kalibr YAML](read_write_kalibr.md) |
| COLMAP or nerfstudio | [Export cameras and poses](export_reconstruction.md) |
| TI lens-distortion hardware | [Export an LDC mesh](export_ldc_mesh.md) |
| Isaac Sim cameras | [Export a lens LUT](export_isaac_sim_lut.md) |

## Find the detail behind a step

For assumptions and derivations, read [the geometry explanations](../explain/README.md). For exact arguments and returned arrays, open [the Python reference](../reference/index.md).
