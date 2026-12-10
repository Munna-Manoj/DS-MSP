---
description: Find DS-MSP Python interfaces by task, with module references for camera models, calibration, geometry, file formats, and extensions.
---

# Python reference

Look up signatures, parameters, and return values in the module pages below. The API sections are generated from source docstrings; use a [task guide](../how-to/README.md) when you need a complete procedure.

## Represent a camera

Start with the camera contract, then select a model or an operation on its pixels and rays.

| Module | Look here for |
|---|---|
| [Core](core.md) | CameraModel protocol and array conventions |
| [Models](models.md) | Double Sphere, UCM, EUCM, Kannala–Brandt, and RadTan |
| [Image operations](ops.md) | Undistortion, reprojection, and pose estimation |
| [OpenCV-compatible interfaces](cv.md) | Familiar `cv2` and `cv2.fisheye` call signatures |

## Fit and compare calibrations

These interfaces connect observations to camera parameters and rig poses.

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
