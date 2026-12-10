---
description: See what DS-MSP offers today, which lessons and capabilities are planned, and which research directions remain deferred.
---

# Roadmap

See what DS-MSP supports today, which lessons are still to write, and where the library is heading. Planned items have no committed release dates.

## What you can use today { #shipped-foundation }

Start with the guide that matches your task. Each linked page explains its inputs, output, and limits.

| You want to… | Start here |
|---|---|
| Understand camera models and validity masks | [Pixels, rays, and camera models](learn/01_fisheye_and_camera_models.md) |
| Calibrate one camera or a rig | [Studio walkthroughs](studio-tutorial/index.md) or the [terminal tutorial](rig/tutorial/index.md) |
| Recover motion or depth from calibrated views | [Two-view geometry](learn/08_two_view_geometry_on_rays.md), [stereo depth](learn/stereo_depth.md), or [visual odometry](learn/visual_odometry.md) |
| Change image representation or camera model | [Spherical and cylindrical images](learn/spherical_and_cylindrical_reprojection.md) or [model conversion](how-to/convert_between_models.md) |
| Use a calibration in another system | [COLMAP and nerfstudio](how-to/export_reconstruction.md), [TI LDC](how-to/export_ldc_mesh.md), or [Isaac Sim](how-to/export_isaac_sim_lut.md) |

The motion APIs are building blocks. A trajectory from supplied point tracks is available; a complete visual-inertial SLAM system is not. The [loop-closure lesson](learn/loop_closure_on_fisheye.md) demonstrates retrieval and geometric verification, rather than a production loop-closure service.

## Lessons still to write { #learning-curriculum }

The book now includes stereo-depth and trajectory examples. The remaining teaching work is to explain the optimization underneath those workflows and extend the recorded experiments.

### Derive and check Jacobians

Connect projection derivatives to calibration updates, then compare analytic derivatives with numerical checks and automatic differentiation. The [camera-model reference](reference/models.md) exposes the existing Jacobian interfaces.

### Explain the calibration solver

Develop Levenberg–Marquardt, rotation and pose updates, robust losses, and sparse bundle adjustment as a connected lesson. The current [calibration capstone](learn/capstone_calibrating_a_real_camera.md) teaches the workflow; the [calibration reference](reference/calib.md) documents the fitting interfaces.

### Explain conversion and reproduce more datasets

Add the derivation behind [camera-model conversion](how-to/convert_between_models.md), and extend the TUM-VI calibration comparison to EuRoC. The proposed EuRoC comparison is additional work, not a result reported by the existing capstone.

### Teach the remaining image charts

Explain cubemap and tangent-image views, spherical epipolar rectification, and how to choose between them. The [reprojection lesson](learn/spherical_and_cylindrical_reprojection.md) already covers sphere, cylinder, and pinhole coordinates; the [stereo reference](reference/stereo.md) includes rectification interfaces.

## Planned capabilities

These items describe library work beyond the current learning examples. They are not installation options or completed workflows.

### Longer visual-odometry sequences { #tier-2-monocular-visual-odometry-vo }

Add keyframe selection, local sliding-window bundle adjustment, and a pluggable loop-closure service. The goal is to connect the existing geometry and trajectory tools into a more complete sequence-processing workflow.

Retrieval should remain replaceable, with an external vocabulary backend where appropriate. The existing [loop-closure example](learn/loop_closure_on_fisheye.md) supplies a learning and verification starting point.

### Camera and IMU together { #tier-3-visual-inertial-odometry-vio }

Visual-inertial odometry needs three dependent pieces. None is implemented as a DS-MSP inertial pipeline yet.

1. **Camera–IMU calibration:** estimate the sensor transform and time offset, then compare with a published calibration.
2. **IMU preintegration:** accumulate inertial measurements with bias and uncertainty information, checked against numerical integration.
3. **Joint trajectory estimation:** combine visual and inertial observations in a sliding window and evaluate against ground-truth trajectories.

Metric scale and improved drift behavior are goals to validate, not current performance guarantees.

### Complete reconstruction examples { #tier-4-integration-with-external-3d-reconstruction }

Use the existing exporters in complete external Structure-from-Motion, multi-view stereo, or Gaussian-splatting examples. Exporting a camera file is already supported; running and evaluating those external reconstruction workflows is still planned.

openMVG and OpenMVS exporters are also planned. Reconstruction engines and their heavier dependencies should remain outside the camera-model core.

## Performance and inference plans { #later-capability-geometry-systems }

Two further extensions remain planned:

- C++ kernels with Python bindings and a Ceres/Eigen calibration example.
- Demonstrations using external learned-feature or monocular-depth inference tools.

These need implementation and evaluation before they become supported workflows. Their presence here does not establish a delivery order relative to the capabilities above.

## Deferred research

The five-point minimal relative-pose solver remains deferred. Multi-chart depth fusion and dense reconstruction from equirectangular optical flow are also deferred, with heavier external estimators kept outside the core library.

A possible `recon` extra has been discussed for the heavier reconstruction dependencies. It does not currently exist, so `pip install ds-msp[recon]` is not a supported setup step.

## What a completed item needs { #design-rules-so-the-two-goals-stay-aligned }

A feature needs a documented interface, relevant tests, an example with interpretable output, and a place in the learning or task guides. Numerical checks must state what they measure; a small residual alone does not establish physical accuracy.

Learning demos should use free public datasets below 10 GB and run on a laptop. State download, compute, and hardware requirements before the first command. When a published reference is available, report the comparison and its limits alongside the result.

Continue with [the book](learn/book.md) to learn what is available, or [find a guide](learn/features.md) for the task you want to complete now.
