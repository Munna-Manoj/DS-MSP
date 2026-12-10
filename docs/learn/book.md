---
description: Read DS-MSP as a practical book, from pixels and rays through calibration, multi-view geometry, depth, trajectories, and deployment.
---

# Learn the concepts

Learn how a camera turns the 3D world into pixels, then use that geometry to calibrate cameras and work across views. This book is for developers, researchers, and robotics practitioners who want to understand the methods, their assumptions, and where they can be reused.

If you need a usable camera calibration first, follow [Calibrate cameras](../how-to/README.md). The course is a separate path; Studio does not require you to complete it.

The worked programs use Python and NumPy. Later lessons introduce vectors, matrices, and optimization; follow the linked explanations when those concepts are new.

Start with [installation](install.md), [your first projection](first-steps.md), and [validity masks](validity-masks.md). You do not need camera hardware or a dataset for those lessons. Each part below names what you should know before continuing and what you will be able to do afterward.

## Part 1: Pixels, rays, and camera models

Learn to distinguish image coordinates, viewing directions, and depth. The first lesson is self-contained. The next two use small fixtures included in the [source checkout](README.md#setup-once), without a dataset download.

1. [Understand a fisheye camera](01_fisheye_and_camera_models.md): turn pixels into rays and explain image rectification.
2. [Follow Double Sphere](02_double_sphere_model.md): connect the API to the forward and inverse calculations.
3. [Check projection validity](03_projection_validity.md): separate a model's angular domain from actual image coverage.

After this part, you should be able to read a camera's parameters, use masks correctly, and explain why unprojection does not recover depth. Use the [camera-model reference](../reference/models.md) when you need exact constructor parameters.

## Part 2: Fit a camera to observations

Calibration fits a model to measured image points. Continue here after Part 1, and complete the optional [TUM-VI download](README.md#setup-once) for the real-image experiments. You can also work directly with [your own camera photos](../CALIBRATE_GUIDE.md).

1. [Calibrate a real fisheye](capstone_calibrating_a_real_camera.md): detect a board, fit intrinsics, and compare a reference.
2. [Recover AprilGrid corners](robust_aprilgrid_detection.md): investigate missing observations near the image edge.
3. [Choose a loss and evaluate the fit](robust_losses_and_evaluation.md): understand outliers and residual statistics.
4. [Choose a camera model](../explain/choosing_a_camera_model.md): evaluate fit, coverage, and parameter stability.

After this part, you should distinguish a small training residual from evidence that a calibration generalizes. [Model equivalence](../explain/are_two_models_the_same_camera.md) explains why comparing raw focal values across model families can mislead.

## Part 3: Connect cameras and image representations

Use calibrated cameras to relate observations in different coordinate systems. You should understand intrinsics and validity masks before starting. The stereo example needs synchronized TUM-VI images; the image-chart example uses bundled fixtures.

1. [Recover stereo extrinsics](stereo_extrinsics_calibration.md): estimate the transform between two cameras observing one board.
2. [Calibrate a full rig](../rig/tutorial/index.md): follow the terminal workflow from data to a decision and second-capture validation.
3. [Diagnose lens coverage and board poses](rig_intrinsics_and_pose_recovery.md): investigate separate sources of calibration error.
4. [Reproject onto a sphere or cylinder](spherical_and_cylindrical_reprojection.md): change image coordinates while retaining viewing directions.

After this part, you should be able to state which way a transform maps points and choose an image representation for your task. Keep the [pose-convention reference](../rig/reference/pose-convention.md) nearby when exchanging results with another system.

## Part 4: Recover motion and depth

Build on calibrated rays and transforms to connect observations of a scene. The first examples in this part generate synthetic data, letting you inspect known results before dealing with tracking or image-matching failures.

1. [Recover motion from two views](08_two_view_geometry_on_rays.md): estimate relative pose and reject incorrect matches.
2. [Estimate stereo depth](stereo_depth.md): compare views over candidate distances and inspect ambiguous matches.
3. [Estimate a trajectory](visual_odometry.md): consume point tracks and evaluate aligned position error.
4. [Verify loop closure](loop_closure_on_fisheye.md): check candidate revisits using appearance and geometry.

The motion and depth APIs are geometry building blocks. The trajectory lesson explains its scale limits, and the stereo lesson explains why a valid depth hypothesis is not necessarily an accurate one. Read the [two-view derivation](../explain/two_view_geometry.md) for the essential-matrix equations.

## Part 5: Use a calibrated lens elsewhere

Choose the output your application needs. These task guides start from an existing calibration and explain required inputs, coordinate conventions, and how to inspect the exported result.

- [Convert camera models](../how-to/convert_between_models.md) or [convert a saved lensinfo](../how-to/convert_with_lensinfo.md).
- [Read and write Kalibr](../how-to/read_write_kalibr.md), or [export cameras to COLMAP and nerfstudio](../how-to/export_reconstruction.md).
- [Export TI LDC meshes](../how-to/export_ldc_mesh.md) or [Isaac Sim lens LUTs](../how-to/export_isaac_sim_lut.md).

For a browser workflow, use the [Studio walkthroughs](../studio-tutorial/index.md). For a topic outside this sequence, the [feature guide](features.md) connects each major capability to its task page and reference.

## What this course does not yet teach

The current chapters cover camera geometry and visual estimation. A complete course in optimization and camera–IMU sensor fusion is still unfinished. The [roadmap](../ROADMAP.md#learning-curriculum) identifies missing optimization lessons and the [inertial-work plan](../ROADMAP.md#tier-3-visual-inertial-odometry-vio) distinguishes future sensor-fusion work from current DS-MSP capabilities.
