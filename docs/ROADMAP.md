---
description: See what you can use in DS-MSP today and what remains planned for calibration, learning, motion estimation, and sensor fusion.
---

# Available now and planned

DS-MSP already provides camera calibration, Python camera models, and examples for working with several views. This page separates those usable tools from unfinished lessons and future capabilities. Planned work has no committed release date.

## What you can use today { #shipped-foundation }

Choose the path that fits your goal:

| Your goal | Available material |
|---|---|
| Calibrate cameras and use the result | [Browser and terminal workflows](how-to/README.md), including review, validation, conversion, and export |
| Integrate camera tools into software | [Python examples and API reference](reference/index.md) for camera models, image operations, calibration, geometry, and file formats |
| Learn the methods | [The concept course](learn/book.md), from pixels and viewing directions to calibration, two-view motion, depth, and trajectories |

The motion examples are building blocks. DS-MSP can estimate a trajectory from supplied point tracks, but it does not provide a complete visual-inertial SLAM system: a system that combines cameras and inertial sensors to estimate motion while building a map. The [place-recognition example](learn/loop_closure_on_fisheye.md) demonstrates how to find and check a possible revisit; it is not a production loop-closure service.

## Lessons still to write { #learning-curriculum }

The book includes stereo-depth and trajectory examples. The following teaching work is unfinished; the linked references describe what exists today.

### How camera parameters change a projected pixel

Explain projection derivatives, also called **Jacobians**, as the link between a small parameter change and a pixel's movement. Derive the calculation and compare analytic, numerical, and automatic-differentiation checks. The current [camera-model reference](reference/models.md) lists the implemented interfaces.

### How calibration improves its initial estimate

Develop a connected lesson on the optimization used to fit camera parameters: Levenberg–Marquardt, rotation and pose updates, robust losses, and sparse bundle adjustment. The [calibration capstone](learn/capstone_calibrating_a_real_camera.md) currently teaches how to run and interpret a fit; the [API reference](reference/calib.md) documents its inputs and options.

### How model conversion works, with more dataset comparisons

Add the derivation behind [model conversion](how-to/convert_between_models.md), which fits one camera model to another. Extend the recorded TUM-VI calibration comparison to EuRoC. That EuRoC experiment is planned, not a result of the current capstone.

### How to choose an image representation

Teach cubemap and tangent-image views, and explain spherical epipolar rectification: arranging image coordinates to simplify matching between views. The existing [reprojection lesson](learn/spherical_and_cylindrical_reprojection.md) covers sphere, cylinder, and pinhole coordinates. The [stereo reference](reference/stereo.md) lists the available rectification interfaces.

## Planned capabilities

The following items require implementation or complete worked workflows. They are not additional installation options available today.

### Estimate motion over longer sequences { #tier-2-monocular-visual-odometry-vo }

Connect the existing motion tools into a fuller sequence-processing workflow. This needs keyframe selection, which chooses useful views to retain, and local sliding-window bundle adjustment, which refines recent camera poses and scene points together.

Add a replaceable loop-closure service to detect revisited places. Retrieval should allow an external vocabulary backend. The current [loop-closure example](learn/loop_closure_on_fisheye.md) provides a starting point for learning and verification.

### Combine a camera with an inertial sensor { #tier-3-visual-inertial-odometry-vio }

An inertial measurement unit (**IMU**) supplies acceleration and angular-motion measurements. Using those measurements together with camera observations requires three pieces, none yet implemented as a DS-MSP inertial pipeline:

1. **Camera–IMU calibration:** estimate the relative sensor position, orientation, and time offset, then compare with a published calibration.
2. **IMU preintegration:** combine inertial measurements between estimation steps while tracking bias and uncertainty; check the calculation against numerical integration.
3. **Joint trajectory estimation:** combine visual and inertial observations over a moving window of time and evaluate the result against a known trajectory.

Recovering metric scale and reducing drift are goals to validate. They are not current performance guarantees.

### Complete reconstruction workflows { #tier-4-integration-with-external-3d-reconstruction }

Build complete examples that take exported cameras into external Structure-from-Motion, multi-view stereo, or Gaussian-splatting tools. The aim is to show the full path from calibrated cameras to a reconstruction and explain how to evaluate the result.

[COLMAP and nerfstudio export](how-to/export_reconstruction.md) already exists. Running and evaluating the downstream reconstruction examples remains planned. Exporters for openMVG and OpenMVS are also planned. Those engines and their heavier dependencies should remain outside the camera-model core.

## Performance and inference plans { #later-capability-geometry-systems }

Two extensions remain planned: C++ kernels with Python bindings and a Ceres/Eigen calibration example; and examples that use external learned-feature or monocular-depth inference tools.

Both need implementation and evaluation before becoming supported workflows. Listing them here does not establish a delivery order.

## Deferred research

The five-point minimal relative-pose solver remains deferred. So do multi-chart depth fusion and dense reconstruction from equirectangular optical flow. These research directions are not required for the current calibration workflows, and heavier external estimators should remain outside the core library.

A possible `recon` extra has been discussed for reconstruction dependencies. It does not currently exist: `pip install ds-msp[recon]` is not a supported setup step.

## What a completed item needs { #design-rules-so-the-two-goals-stay-aligned }

A feature needs a documented interface, relevant tests, an example whose output can be interpreted, and a place in the appropriate reader path. Numerical checks must state what they measure; a small residual alone does not establish physical accuracy.

Learning demonstrations should use free public datasets below 10 GB and run on a laptop. State download, compute, and hardware requirements before the first command. Where a published reference exists, report the comparison and its limits alongside the result.

To use DS-MSP now, choose [a calibration workflow](how-to/README.md), [a Python example](reference/index.md), or [a concept lesson](learn/book.md).
