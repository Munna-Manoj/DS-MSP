---
description: Read DS-MSP as a practical book, from pixels and rays through calibration, multi-view geometry, depth, trajectories, and deployment.
---

# Learn the concepts

How far away is the corner of a printed board in a photograph? Trace the pixel to a viewing direction, then recover distance using the board’s known dimensions or a second camera with known spacing.

<details class="field-guide" markdown="1">
<summary>Begin with one observation</summary>

Select a corner and move the point along its gold ray. The same pixel can represent many distances. Look for the extra measurement that fixes the distance in the single-camera and stereo lessons.

<div data-field="sphere"></div>

</details>

If you need a usable camera calibration first, follow [Calibrate cameras](../how-to/README.md). You can use Studio without completing these lessons.

The worked programs use Python and NumPy. Follow the linked explanations as you encounter vectors, matrices and optimization.

Open [the interactive photo](01_fisheye_and_camera_models.md#what-happens-to-a-real-photo) to start in the browser. To reproduce the calculations in Python, begin with [installation](install.md), [your first projection](first-steps.md), and [validity masks](validity-masks.md). You do not need camera hardware or a dataset for those lessons. Each part below names what you should know before continuing and what you will be able to do afterward.

## Part 1: Pixels, rays, and camera models

Learn to distinguish image coordinates, viewing directions, and depth. The first lesson is self-contained. The next two use small fixtures included in the [source checkout](README.md#setup-once), without a dataset download.

1. [Trace a fisheye pixel](01_fisheye_and_camera_models.md) from a photograph to a 3D ray. Then [build a virtual camera](01_fisheye_and_camera_models.md#return-a-prediction-to-the-physical-camera) and return a metric prediction to the source frame.
2. [Follow Double Sphere](02_double_sphere_model.md): connect the API to the forward and inverse calculations.
3. [Check projection validity](03_projection_validity.md): separate a model's angular domain from actual image coverage.

After this part, you should be able to read a camera's parameters, use masks correctly, and explain why unprojection does not recover depth. Use the [camera-model reference](../reference/models.md) when you need exact constructor parameters.

## Part 2: Fit a camera to observations

Calibration fits a model to measured image points. Continue here after Part 1, and complete the optional [TUM-VI download](README.md#setup-once) for the real-image experiments. You can also work directly with [your own camera photos](../CALIBRATE_GUIDE.md).

1. [Calibrate a real fisheye](capstone_calibrating_a_real_camera.md): detect a board, fit intrinsics, and compare a reference.
2. [Calibrate a wide-angle camera with OpenCV](opencv_fisheye_calibration.md) and validate the fit on new photographs.
3. [Recover AprilGrid corners](robust_aprilgrid_detection.md): investigate missing observations near the image edge.
4. [Choose a loss and evaluate the fit](robust_losses_and_evaluation.md): understand outliers and residual statistics.
5. [Choose a camera model](../explain/choosing_a_camera_model.md): evaluate fit, coverage, and parameter stability.

After this part, you should distinguish a small training residual from evidence that a calibration generalizes. [Model equivalence](../explain/are_two_models_the_same_camera.md) explains why comparing raw focal values across model families can mislead.

## Part 3: Connect cameras and image representations

Use calibrated cameras to relate observations in different coordinate systems. You should understand intrinsics and validity masks before starting. The stereo example needs synchronized TUM-VI images; the image-chart example uses bundled fixtures.

1. [Recover stereo extrinsics](stereo_extrinsics_calibration.md): estimate the transform between two cameras observing one board.
2. [Calibrate a full rig](../rig/tutorial/index.md): follow the terminal workflow from data to a decision and second-capture validation.
3. [Diagnose lens coverage and board poses](rig_intrinsics_and_pose_recovery.md): investigate separate sources of calibration error.
4. [Reproject onto a sphere or cylinder](spherical_and_cylindrical_reprojection.md): change image coordinates while retaining viewing directions.

After this part, you should be able to state which way a transform maps points and choose an image representation for your task. Keep the [pose-convention reference](../rig/reference/pose-convention.md) nearby when exchanging results with another system.

## Part 4: Recover motion and depth

Build on calibrated rays and transforms to connect observations of a scene. Inspect the real image examples, then use the synthetic Python checks to separate errors in the geometry from tracking or matching failures.

1. [Recover motion from two views](08_two_view_geometry_on_rays.md): estimate relative pose and reject incorrect matches.
2. [Estimate stereo depth](stereo_depth.md): compare views over candidate distances and inspect ambiguous matches.
3. [Estimate a trajectory](visual_odometry.md): follow points across frames and compare the estimated path with a reference after alignment.
4. [Verify loop closure](loop_closure_on_fisheye.md): check candidate revisits using appearance and geometry.

Check which distances you can trust. A trajectory from one moving camera needs a scale reference. Even with a known stereo baseline, similar-looking patches can lead to the wrong depth. Read the [two-view derivation](../explain/two_view_geometry.md) for the essential-matrix equations.

## Part 5: Use a calibrated lens elsewhere

Choose the output your application needs. These task guides start from an existing calibration and explain required inputs, coordinate conventions, and how to inspect the exported result.

- [Convert camera models](../how-to/convert_between_models.md) or [convert a saved lensinfo](../how-to/convert_with_lensinfo.md).
- [Read and write Kalibr](../how-to/read_write_kalibr.md), or [export cameras to COLMAP and nerfstudio](../how-to/export_reconstruction.md).
- [Export TI LDC meshes](../how-to/export_ldc_mesh.md) or [Isaac Sim lens LUTs](../how-to/export_isaac_sim_lut.md).

For a browser workflow, use the [Studio walkthroughs](../studio-tutorial/index.md). For a topic outside this sequence, the [feature guide](features.md) connects each major capability to its task page and reference.

## What this course does not yet teach

The current chapters cover camera geometry and visual estimation. A complete course in optimization and camera–IMU sensor fusion is still unfinished. The [roadmap](../ROADMAP.md#learning-curriculum) identifies missing optimization lessons and the [inertial-work plan](../ROADMAP.md#tier-3-visual-inertial-odometry-vio) distinguishes future sensor-fusion work from current DS-MSP capabilities.
