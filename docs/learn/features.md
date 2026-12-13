---
description: Find learning material, task guides, and API references for DS-MSP camera models, calibration, image geometry, conversion, and export.
---

# Find your task

Choose a task based on what you have. Start with calibration if you have board photos, use Python if you need to process measurements, or follow the lessons to understand the geometry.

<details class="field-guide" markdown="1">
<summary>Do you need to change a lens or a view?</summary>

Switch the right camera from the original image to a crop. Check which part of the scene remains visible in both cameras. The crop changes the usable overlap even when the physical camera calibration stays fixed.

<div data-field="overlap"></div>

[Pair, calibration and data credit](stereo_depth.md#test-a-real-stereo-pair)

</details>

- [Calibrate cameras](../how-to/README.md): prepare images, fit the cameras, inspect the result, and export it.
- [Build with Python](../reference/index.md): run examples and combine DS-MSP functions in your software.
- [Learn the concepts](book.md): follow the geometry and understand the assumptions behind each method.

For a specific capability, use the task link for instructions or the reference link for interface details. When a lesson is available, the first link explains the method.

For a continuous reading path, follow [the DS-MSP book](book.md). For a first successful Python call, start with [installation](install.md) and [projecting three points](first-steps.md). The reference links describe exact parameters and returned values.

## Camera models and calibration

Find interfaces for lens models, observations, board detection, and camera relationships.

### Camera contract and array conventions

Start with [First steps](first-steps.md). Task: [Work with valid pixels](validity-masks.md). Reference: [`ds_msp.core`](../reference/core.md).

### Five camera models and Jacobians

Start with [Follow the Double Sphere model](02_double_sphere_model.md). Task: [Is this camera model right for *my* lens and task?](../explain/choosing_a_camera_model.md). Reference: [`ds_msp.models`](../reference/models.md).

### Legacy DoubleSphereCamera interface

Start with [Check projection validity](03_projection_validity.md). Task: [Many camera models, one API](../MULTI_MODEL.md). Reference: [Python recipes and verified numbers](../reference/python-recipes.md).

### Board detection and camera calibration

Start with [Calibrate a real fisheye camera](capstone_calibrating_a_real_camera.md). Task: [Calibrate a single camera](../CALIBRATE_GUIDE.md). Reference: [`ds_msp.calib`](../reference/calib.md).

### Calibration observations and datasets

Start with [Calibrate a real fisheye camera](capstone_calibrating_a_real_camera.md). Task: [Calibrate a camera](../how-to/calibrate_any_model.md). Reference: [`ds_msp.data`](../reference/data.md).

### Geometry and board poses

Start with [Recover the transform between two cameras](stereo_extrinsics_calibration.md). Task: [Solve PnP on raw fisheye points](../how-to/solve_pnp_on_fisheye.md). Reference: [`ds_msp.geometry`](../reference/geometry.md).

### Rig calibration and validation

Start with [Rig calibration tutorial](../rig/tutorial/index.md). Task: [7. Validate](../rig/tutorial/07-validate.md). Reference: [CLI: `ds-msp-calibrate-rig`](../rig/reference/cli.md).

### Rig decisions and uncertainty

Start with [5. Read the report](../rig/tutorial/05-read-report.md). Task: [6. Weak links](../rig/tutorial/06-weak-links.md). Reference: [Decision and reasons](../rig/reference/decision.md).

### Studio and live capture

Start with [Studio and command-line guides](../studio-tutorial/index.md). Task: [Calibrate one camera live](../studio-tutorial/01-live.md). Reference: [Studio reference](../studio-tutorial/reference.md).

## Conversion, geometry, and image operations

Use an existing calibration to transform images, exchange files, or estimate scene geometry.

### Camera model conversion

Start with [Follow the Double Sphere model](02_double_sphere_model.md). Task: [Convert a calibration between camera models](../how-to/convert_between_models.md). Reference: [`ds_msp.adapt`](../reference/adapt.md).

### Lensinfo and lens pictures

Start with [Write the lens picture](../studio-tutorial/07-lens-picture.md). Task: [Convert to any model from a calibration's lensinfo](../how-to/convert_with_lensinfo.md). Reference: [`ds_msp.io`](../reference/io.md).

### Kalibr and MC-Calib interchange

Start with [8. Export](../rig/tutorial/08-export.md). Task: [Read and write Kalibr camchain YAML](../how-to/read_write_kalibr.md). Reference: [`ds_msp.io`](../reference/io.md).

### COLMAP and nerfstudio export

Task: [Export cameras to COLMAP or nerfstudio](../how-to/export_reconstruction.md). Reference: [`ds_msp.io`](../reference/io.md).

### Image undistortion and fisheye PnP

Start with [Understand a fisheye camera](01_fisheye_and_camera_models.md). Task: [Undistort a fisheye image](../how-to/undistort_images.md). Reference: [`ds_msp.ops`](../reference/ops.md).

### OpenCV-compatible operations

Start with [First steps](first-steps.md). Task: [Many camera models, one API](../MULTI_MODEL.md). Reference: [`ds_msp.cv`](../reference/cv.md).

### Two-view geometry and triangulation

Task: [Recover motion from two views](08_two_view_geometry_on_rays.md). Reference: [`ds_msp.mvg`](../reference/mvg.md).

### Stereo depth and rectification

Task: [Estimate depth with sphere sweep](stereo_depth.md). Reference: [`ds_msp.stereo`](../reference/stereo.md).

### Visual odometry and trajectory metrics

Task: [Estimate a trajectory from tracked points](visual_odometry.md). Reference: [`ds_msp.vo`](../reference/vo.md).

### Loop-closure geometry

Start with [Verify a loop closure on fisheye images](loop_closure_on_fisheye.md). Task: [Recover motion from two views](08_two_view_geometry_on_rays.md). Reference: [`ds_msp.mvg`](../reference/mvg.md).

## Hardware and simulation export

Prepare calibrated lens mappings for supported hardware and simulation formats.

### TI LDC mesh export

Start with [8. Export](../rig/tutorial/08-export.md). Task: [Export a TI Jacinto LDC displacement mesh](../how-to/export_ldc_mesh.md). Reference: [`ds_msp.ldc`](../reference/ldc.md).

### Isaac Sim lens LUT export

Start with [8. Export](../rig/tutorial/08-export.md). Task: [Export a calibrated camera to Isaac Sim](../how-to/export_isaac_sim_lut.md). Reference: [Isaac Sim LUT export](../reference/isaac_sim.md).

## Check compatibility and interpret results

Read [compatibility](../COMPATIBILITY.md) before comparing runs across dependency versions. For rig results, keep the [decision codes](../rig/reference/decision.md), [output files](../rig/reference/output-files.md), and [pose conventions](../rig/reference/pose-convention.md) together: a good residual alone does not establish independent physical accuracy.

The [roadmap](../ROADMAP.md) identifies planned work. Experimental geometry examples state their limitations on their own pages, including trajectory scale and ambiguous stereo matches.

## Extend or integrate DS-MSP

For custom camera implementations, use the [camera contract](../reference/core.md) and [model-testing helpers](../reference/testing.md). For programmatic integrations, consult the [shared export service](../reference/exports.md) and the optional [runtime memory helper](../reference/runtime.md). These references serve extension authors; ordinary calibration workflows use the task guides above.
