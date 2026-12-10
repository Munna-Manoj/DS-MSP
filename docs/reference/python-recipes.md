---
description: "Find Python recipes for using DS-MSP camera models, image operations, calibration, conversion, and pose estimation."
---

# Python recipes and verified numbers

Find a runnable Python recipe for your camera task and inspect the recorded measurements behind selected examples. Start with [the first Python program](../learn/first-steps.md) if you are new to the camera interface.

## Choose a Python workflow { #recipes }

| You want to | Read |
|---|---|
| Project and unproject 3D points with any of the five models | [Multi-model guide](../MULTI_MODEL.md) |
| Rectify a fisheye image to a pinhole image and get the new `K` | [Undistort images](../how-to/undistort_images.md) |
| Estimate a pose from 2D and 3D points, or from two views | [Solve PnP on a fisheye](../how-to/solve_pnp_on_fisheye.md), [Two-view geometry](../explain/two_view_geometry.md) |
| Calibrate any camera from scratch | [Calibrate any model](../how-to/calibrate_any_model.md), [Calibrate a single camera](../CALIBRATE_GUIDE.md) |
| Convert one model to another without images | [Convert between models](../how-to/convert_between_models.md), [Convert from a lensinfo file](../how-to/convert_with_lensinfo.md) |
| Calibrate a multi-camera rig | [Rig tutorial](../rig/tutorial/index.md) |
| Run stereo depth on raw fisheye with a sphere sweep | [`ds_msp.stereo`](stereo.md) |
| Export a TI LDC mesh | [Export an LDC mesh](../how-to/export_ldc_mesh.md) |
| Export an Isaac Sim camera LUT | [Export an Isaac Sim LUT](../how-to/export_isaac_sim_lut.md) |
| Pick a model | [Choosing a camera model](../explain/choosing_a_camera_model.md) |

## Rule of thumb for the model

Compare candidate models on the same observations and inspect errors across the image. Field of view alone does not determine the best model.

- Double Sphere offers closed-form unprojection for wide-angle lenses.
- Kannala–Brandt is another candidate when a spherical model gives a poor fit or unstable parameters.
- Check held-out observations and parameter uncertainty as well as median reprojection error. The [model-choice guide](../explain/choosing_a_camera_model.md) explains the trade-offs.

DS+ and OCam are no longer shipped, because both leave rig extrinsics undetermined. The decision and the evidence are in [ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md).

<span id="verified-numbers"></span>

## Recorded example measurements

The recorded measurements describe the repository’s example data and test conditions. They are not accuracy promises for another lens or capture; the README’s CI badge reports test status separately.

- Inverse projection, all undistort modes: mean error below 0.00003 px.
- 3D reconstruction of checkerboard corners: 0.835 mm mean. The recovered square is 20.00 cm (target 20.00).
- PnP and reprojection RMS on real test images: 0.43 px and 0.85 px.
- KB and RadTan against OpenCV: agree to about 1e-13.
- The bundled DS calibration, both test views, converges to fx 733.9, fy 733.0, cx 951.7, cy 517.9, xi 0.230, alpha 0.817 at 0.57 px RMS. The reference intrinsics for this bundled data are fx 711.6 and xi 0.183.

A single-view or two-view planar fit does not fully pin the DS focal, xi and alpha gauge (see [are two models the same camera?](../explain/are_two_models_the_same_camera.md)).

Judge the fit above by reprojection RMS, not by how closely the raw parameters match the reference.

To reproduce the repository checks, use [a source checkout](../learn/README.md#setup-once) with the test dependencies in `requirements-dev.txt` installed (`pip install -r requirements-dev.txt`). The optional shell script needs Bash; run all commands from the repository root:

- `pytest`
- `bash verify_all.sh`
- `python benchmarks/benchmark.py`

## Rig accuracy evidence

A rig report separates the training reprojection fit from truth-referenced accuracy. With independent ground truth and a deployment profile, it evaluates all camera pairs on:

- Rotation.
- Camera-center vector and direction.
- Median (p50), 95th-percentile (p95), and maximum displacement over sampled points in the declared 3D region of interest (ROI).

The older Blender tables report 0.16%, which measured baseline length only and is not full pose accuracy. A full-pose rerun of Scenario 1 shows why. The since-removed DS+ model from scratch had:

- 0.0084% baseline-length error.
- 2.41° rotation error.
- 425 mm p95 displacement over a 1 to 10 m ROI.

See the [Blender evaluation](../RIG_BLENDER_EVALUATION.md).

Every persisted rig run also writes `calibration_manifest.json`. It ties the result to:

- The exact code and configuration.
- Source-file and effective-input hashes.
- The numerical environment and output hashes.

The [run manifest reference](../rig/reference/output-files.md#run-manifest-and-replay) shows how to verify inputs or replay a run without overwriting the original.

A rig can mix the five supported models, such as `kb` fisheye and `radtan` pinhole cameras. Recovering the camera positions still requires informative, correctly associated observations.
