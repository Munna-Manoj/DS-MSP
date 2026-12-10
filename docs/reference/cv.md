---
description: "Move camera parameters, points, poses, image maps, and fisheye calibration results between DS-MSP and OpenCV."
---

<span id="ds_mspcv"></span>
<span id="opencv-style-double-sphere-functions"></span>

# Work with OpenCV

Use `ds_msp.cv` to keep OpenCV-shaped arrays and function calls while choosing a DS-MSP camera model. Pass `model=your_camera` for projection, point correction, image maps, and pose estimation; use explicit parameter exchange when a native OpenCV function needs a supported lens.

## Choose the operation for your data

The model-aware functions accept the common [camera interface](models.md), including custom implementations. Their Python signatures are explicit, so editors can show the required arguments without a decorator or changes to `cv2`.

| Your task | Interface | What crosses the boundary |
|---|---|---|
| Project 3D points or estimate a board pose | `projectPoints`, `solvePnP`, with `model=` | NumPy points and object-to-camera poses |
| Correct detected pixels | `undistortPoints`, with `model=` | Normalized pinhole coordinates or pixels through `P` |
| Correct an image with OpenCV | `initUndistortRectifyMap`, then `cv2.remap` | Separate, packed, or fixed-point image maps |
| Import native camera parameters | `fromOpenCV(K, D, family=...)` | KB fisheye or RadTan perspective parameters |
| Export native camera parameters | `toOpenCV(camera)` | A typed `OpenCVParameters(K, D, family)` record |
| Initialize native fisheye calibration from board detections | `calibrateFisheye` | DS-MSP-estimated intrinsics, then a native OpenCV solve |

Image operations preserve channel order. A BGR image remains BGR; an RGB image remains RGB. Coordinates and translations retain the units you supply. Check the [coordinate conventions](../rig/reference/pose-convention.md) before combining poses from different systems.

## Exchange parameters, points, and maps

Install DS-MSP using [the Python setup instructions](../learn/README.md#setup-once). The complete example below generates its own image and points. To run it as a module, use a source checkout and work from the repository root; no camera capture or dataset download is needed.

Run `python -m docs_src.guides.multi_model.opencv_interop` from that checkout.

{* docs_src/guides/multi_model/opencv_interop.py *}

Expected output:

```text
projection agreement: True
corrected image: (64, 96)
native family: fisheye
```

The example imports KB parameters because native `cv2.fisheye` uses that family. The calls with `model=` also accept Double Sphere, UCM, EUCM, RadTan, and custom camera objects. A remap array can be passed directly to OpenCV even when the source model has no native OpenCV distortion vector.

## Keep the distortion family with the coefficients

`fromOpenCV` requires `family="fisheye"` or `family="pinhole"`. Four numbers alone cannot distinguish fisheye coefficients from perspective radial-and-tangential coefficients. The import checks the matrix and coefficient layout instead of guessing a family.

`toOpenCV` exports exact built-in KB or RadTan parameters. Its named fields support `parameters.K`, `parameters.D`, and `parameters.family`; tuple unpacking is also supported. Each array is a copy. The supported native layouts are four fisheye coefficients and zero, four, or five perspective coefficients. Rational, thin-prism, and tilted-sensor extensions are rejected.

Double Sphere, UCM, and EUCM parameters do not become native OpenCV coefficients by changing their array shape. Use model-aware operations, or [fit a model conversion](../how-to/convert_between_models.md) and inspect its error and fitted angular region before exporting the approximation.

## Start native fisheye calibration from board observations

`calibrateFisheye` estimates KB intrinsics from object/image correspondence lists and image size, then supplies the estimate to native `cv2.fisheye.calibrate`. The result is a `FisheyeCalibration` dataclass with `rms`, `K`, `D`, `rvecs`, `tvecs`, and `seed` diagnostics. Its `as_opencv()` method returns independent mutable copies in OpenCV's usual five-value layout.

For your own capture, follow the detection and correspondence-building steps in [Calibrate a camera in Python](../how-to/calibrate_any_model.md). Those steps produce the per-view `X_world`, `keypoints`, and `visibility` arrays. Apply each visibility mask to both point arrays before passing them to this helper, which has no mask argument. Keep the board's length unit consistent and supply at least three views with six or more matching, non-collinear planar board points each. Several tilted views across the image provide more useful constraints than repeated centered views.

The synthetic example below demonstrates the complete call without using the generating lens parameters as an initializer. Run `python -m docs_src.guides.multi_model.opencv_calibration` from the repository root.

{* docs_src/guides/multi_model/opencv_calibration.py *}

Expected output:

```text
seed converged: True
fitted views: 12
RMS below 0.3 px: True
overlay shape: (30, 1, 2)
```

The helper requires a converged, complete seed and checks the native projection and inverse domains. OpenCV's intrinsic-guess, fixed-skew, extrinsic-recomputation, and condition-check flags remain enabled. `max_iterations` and `epsilon` control the native refinement. The shared DS-MSP seed stage already fits a camera; this is additional work before the native solve, not a cheap pose-only replacement.

## Handle a failed calibration explicitly

`FisheyeCalibrationError` identifies the failing `stage` and, when available, `seed_status`. An incomplete or unconverged seed, unsupported geometry, a native solver failure, or inconsistent native output stops the operation. The helper does not disable condition checking to manufacture a result.

Inspect the returned RMS, seed diagnostics, image coverage, and independent validation data before using a calibration. A finite result or low training residual establishes neither physical accuracy nor coverage outside the observed region. Native OpenCV still estimates its own poses; its [fisheye calibration interface](https://docs.opencv.org/4.13.0/db/d58/group__calib3d__fisheye.html) does not accept the DS-MSP poses as initial estimates.

## Understand array and geometry limits

Point arrays may use `(N,D)`, `(N,1,D)`, or `(1,N,D)` layouts, where `D` is two or three. Pixel outputs use `(N,1,2)`, and estimated rotation/translation vectors use `(3,1)`. Rotation is a Rodrigues vector in radians. The transform is `X_camera = R @ X_object + t`. For a `3×4` rectification projection matrix, the fourth column is ignored, matching the native ray-mapping convention.

With an explicit model, invalid pixel results become NaN and invalid remap locations become `(-1,-1)`. `undistortPoints` returns a pinhole plane: it rejects rays at or behind that plane. For full-sphere bearings and validity masks, call `camera.unproject` directly. A 2D pixel determines a ray, not depth or a unique 3D position.

Native OpenCV's fisheye geometry has a narrower usable domain than a general full-sphere camera contract. The calibration handoff rejects observations outside that domain; it does not repair native behind-camera projection or inverse clipping. Model-aware geometry remains available through DS-MSP's [image and pose operations](ops.md).

## Maintain an existing Double Sphere call

Positional `K, D` calls retain their historical Double Sphere meaning: `D=[xi, alpha]`. Choose either that legacy form or `model=`, never both. Existing legacy handling of optional arguments remains documented in each function; new model-aware calls reject unsupported skew, output buffers, or warm-start options explicitly.

These wrappers are not a complete replacement for every OpenCV overload. They do not produce an OpenCV-layout projection Jacobian. `estimateNewCameraMatrixForUndistortRectify` retains a focal-length heuristic rather than OpenCV's field-of-view optimizer; inspect the crop or supply your own `P`. Compatibility tests cover OpenCV 4.13 and 5.0; see the [dependency compatibility notes](../COMPATIBILITY.md).

## Projection, point, and image API

The functions below document supported shapes, options, and legacy behavior. Keep their invalid-row rules with the arrays when passing results downstream.

::: ds_msp.cv
    options:
      members:
        - OpenCVParameters
        - fromOpenCV
        - toOpenCV
        - projectPoints
        - undistortPoints
        - distortPoints
        - initUndistortRectifyMap
        - undistortImage
        - estimateNewCameraMatrixForUndistortRectify
        - solvePnP

## Native calibration handoff API

The following types and function are also available from `ds_msp.cv`. Typed results keep the seed diagnostics accessible alongside native calibration arrays.

::: ds_msp.opencv_calibration
