---
description: Build camera workflows with DS-MSP Python examples, integration guides, and references for models, calibration, geometry, and export.
---

# Build with Python

Use DS-MSP as a camera library or combine its calibration, image, geometry, and export functions in your own application. Start with a runnable example, then use the module reference for exact parameters and return values.

## Run a first example

[Install DS-MSP](../learn/install.md), then [project three points into an image](../learn/first-steps.md). Learn to [handle validity masks](../learn/validity-masks.md) before passing projected pixels or viewing directions into another calculation.

You can begin with synthetic data. A physical camera and a downloaded dataset are not required for these first programs.

## Build a complete workflow

Choose an example based on the input you already have and the result your application needs.

| Your application needs to… | Start with |
|---|---|
| Fit a camera from board observations | [Single-camera fitting](../how-to/calibrate_any_model.md) |
| Load, convert, and save a calibrated lens | [Model conversion](../how-to/convert_between_models.md) and [file formats](io.md) |
| Correct an image using a calibration | [Image undistortion](../how-to/undistort_images.md) |
| Estimate pose from known 3D points | [Pose estimation](../how-to/solve_pnp_on_fisheye.md) |
| Recover motion or depth from views | [Two-view motion](../learn/08_two_view_geometry_on_rays.md), [stereo depth](../learn/stereo_depth.md), and [trajectory estimation](../learn/visual_odometry.md) |
| Export to another application | [Reconstruction export](../how-to/export_reconstruction.md) or the [shared export service](exports.md) |

The [Python recipes](python-recipes.md) collect additional entry points. [Models and conversion examples](../MULTI_MODEL.md) show how the common camera interface lets a workflow use different model classes.

## Look up an interface

The following module pages describe signatures, parameters, returned arrays, and constraints. Their API sections come from source docstrings. For the mathematical reasoning, follow [Learn the concepts](../learn/book.md).

## Represent a camera

Start with the camera contract, then select a model or an operation on its pixels and rays.

| Module | Look here for |
|---|---|
| [Core](core.md) | CameraModel protocol and array conventions |
| [Models](models.md) | Double Sphere, UCM, EUCM, Kannala–Brandt, and RadTan |
| [Image operations](ops.md) | Undistortion, reprojection, and pose estimation |
| [OpenCV-compatible interfaces](cv.md) | Familiar `cv2` and `cv2.fisheye` call signatures |

## Fit and compare calibrations

The calibration interfaces connect observations to camera parameters and rig poses.

| Module | Look here for |
|---|---|
| [Detection](detect.md) | Checkerboard, ChArUco, and AprilGrid observations |
| [Calibration](calib.md) | Targets and single-camera fitting |
| [Rig calibration](rig.md) | Multi-camera calibration and validation |
| [Model conversion](adapt.md) | Fitting a different model to an existing camera |
| [Data](data.md) | Dataset and observation utilities |

## Work across views

Use calibrated rays and camera transforms to estimate scene geometry or motion.

| Module | Look here for |
|---|---|
| [Geometry](geometry.md) | Shared rotation and pose primitives |
| [Multi-view geometry](mvg.md) | Relative pose, robust estimation, and triangulation |
| [Stereo](stereo.md) | Sphere-sweep depth and spherical rectification |
| [Visual odometry](vo.md) | Trajectories from supplied point tracks and trajectory metrics |

## Exchange results and integrate

Choose a format-specific interface, or use the shared export service in an application.

| Module | Look here for |
|---|---|
| [I/O](io.md) | Kalibr, MC-Calib, lensinfo, COLMAP, and nerfstudio formats |
| [TI LDC](ldc.md) | Lens-distortion mesh export |
| [Isaac Sim](isaac_sim.md) | Camera lens-LUT export |
| [Export service](exports.md) | Shared application-facing export interfaces |

## Extend the library

Use [model-testing helpers](testing.md) when implementing a camera model. The optional [runtime memory helper](runtime.md) documents its platform-specific behavior.

For a worked example connected to an interface, use [the feature guide](../learn/features.md).
