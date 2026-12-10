---
description: Find learning material, task guides, and API references for DS-MSP camera models, calibration, image geometry, conversion, and export.
---

# Find your task

Choose a path based on what you need to finish. You can calibrate in Studio without completing the Python or geometry lessons.

- [Calibrate cameras](../how-to/README.md): prepare images, fit the cameras, inspect the result, and export it.
- [Build with Python](../reference/index.md): run examples and combine DS-MSP functions in your software.
- [Learn the concepts](book.md): follow the geometry and understand the assumptions behind each method.

The detailed map below is for readers looking for a specific capability. “Learn” explains the method, “Do the task” gives a procedure, and “Reference” describes the interface.

For a continuous reading path, follow [the DS-MSP book](book.md). For a first successful Python call, start with [installation](install.md) and [projecting three points](first-steps.md). The reference links describe exact parameters and returned values.

## Camera models and calibration

| Capability | Learn | Do the task | Reference |
|---|---|---|---|
| Camera contract and array conventions | [First steps](first-steps.md) | [Work with valid pixels](validity-masks.md) | [`ds_msp.core`](../reference/core.md) |
| Five camera models and Jacobians | [Follow the Double Sphere model](02_double_sphere_model.md) | [Is this camera model right for *my* lens and task?](../explain/choosing_a_camera_model.md) | [`ds_msp.models`](../reference/models.md) |
| Legacy DoubleSphereCamera interface | [Check projection validity](03_projection_validity.md) | [Many camera models, one API](../MULTI_MODEL.md) | [Python recipes and verified numbers](../reference/python-recipes.md) |
| Board detection and camera calibration | [Calibrate a real fisheye camera](capstone_calibrating_a_real_camera.md) | [Calibrate a single camera](../CALIBRATE_GUIDE.md) | [`ds_msp.calib`](../reference/calib.md) |
| Calibration observations and datasets | [Calibrate a real fisheye camera](capstone_calibrating_a_real_camera.md) | [Calibrate a camera](../how-to/calibrate_any_model.md) | [`ds_msp.data`](../reference/data.md) |
| Geometry and board poses | [Recover the transform between two cameras](stereo_extrinsics_calibration.md) | [Solve PnP on raw fisheye points](../how-to/solve_pnp_on_fisheye.md) | [`ds_msp.geometry`](../reference/geometry.md) |
| Rig calibration and validation | [Rig calibration tutorial](../rig/tutorial/index.md) | [7. Validate](../rig/tutorial/07-validate.md) | [CLI: `ds-msp-calibrate-rig`](../rig/reference/cli.md) |
| Rig decisions and uncertainty | [5. Read the report](../rig/tutorial/05-read-report.md) | [6. Weak links](../rig/tutorial/06-weak-links.md) | [Decision and reasons](../rig/reference/decision.md) |
| Studio and live capture | [Studio and command-line guides](../studio-tutorial/index.md) | [Calibrate one camera live](../studio-tutorial/01-live.md) | [Studio reference](../studio-tutorial/reference.md) |

## Conversion, geometry, and image operations

| Capability | Learn | Do the task | Reference |
|---|---|---|---|
| Camera model conversion | [Follow the Double Sphere model](02_double_sphere_model.md) | [Convert a calibration between camera models](../how-to/convert_between_models.md) | [`ds_msp.adapt`](../reference/adapt.md) |
| Lensinfo and lens pictures | [Write the lens picture](../studio-tutorial/07-lens-picture.md) | [Convert to any model from a calibration's lensinfo](../how-to/convert_with_lensinfo.md) | [`ds_msp.io`](../reference/io.md) |
| Kalibr and MC-Calib interchange | [8. Export](../rig/tutorial/08-export.md) | [Read and write Kalibr camchain YAML](../how-to/read_write_kalibr.md) | [`ds_msp.io`](../reference/io.md) |
| COLMAP and nerfstudio export | [Export cameras to COLMAP or nerfstudio](../how-to/export_reconstruction.md) | [Export cameras to COLMAP or nerfstudio](../how-to/export_reconstruction.md) | [`ds_msp.io`](../reference/io.md) |
| Image undistortion and fisheye PnP | [Understand a fisheye camera](01_fisheye_and_camera_models.md) | [Undistort a fisheye image](../how-to/undistort_images.md) | [`ds_msp.ops`](../reference/ops.md) |
| OpenCV-compatible operations | [First steps](first-steps.md) | [Many camera models, one API](../MULTI_MODEL.md) | [`ds_msp.cv`](../reference/cv.md) |
| Two-view geometry and triangulation | [Recover motion from two views](08_two_view_geometry_on_rays.md) | [Recover motion from two views](08_two_view_geometry_on_rays.md) | [`ds_msp.mvg`](../reference/mvg.md) |
| Stereo depth and rectification | [Estimate depth with sphere sweep](stereo_depth.md) | [Estimate depth with sphere sweep](stereo_depth.md) | [`ds_msp.stereo`](../reference/stereo.md) |
| Visual odometry and trajectory metrics | [Estimate a trajectory from tracked points](visual_odometry.md) | [Estimate a trajectory from tracked points](visual_odometry.md) | [`ds_msp.vo`](../reference/vo.md) |
| Loop-closure geometry | [Verify a loop closure on fisheye images](loop_closure_on_fisheye.md) | [Recover motion from two views](08_two_view_geometry_on_rays.md) | [`ds_msp.mvg`](../reference/mvg.md) |

## Hardware and simulation export

| Capability | Learn | Do the task | Reference |
|---|---|---|---|
| TI LDC mesh export | [8. Export](../rig/tutorial/08-export.md) | [Export a TI Jacinto LDC displacement mesh](../how-to/export_ldc_mesh.md) | [`ds_msp.ldc`](../reference/ldc.md) |
| Isaac Sim lens LUT export | [8. Export](../rig/tutorial/08-export.md) | [Export a calibrated camera to Isaac Sim](../how-to/export_isaac_sim_lut.md) | [Isaac Sim LUT export](../reference/isaac_sim.md) |

## Check compatibility and interpret results

Read [compatibility](../COMPATIBILITY.md) before comparing runs across dependency versions. For rig results, keep the [decision codes](../rig/reference/decision.md), [output files](../rig/reference/output-files.md), and [pose conventions](../rig/reference/pose-convention.md) together: a good residual alone does not establish independent physical accuracy.

The [roadmap](../ROADMAP.md) identifies planned work. Experimental geometry examples state their limitations on their own pages, including trajectory scale and ambiguous stereo matches.

## Extend or integrate DS-MSP

For custom camera implementations, use the [camera contract](../reference/core.md) and [model-testing helpers](../reference/testing.md). For programmatic integrations, consult the [shared export service](../reference/exports.md) and the optional [runtime memory helper](../reference/runtime.md). These references serve extension authors; ordinary calibration workflows use the task guides above.
