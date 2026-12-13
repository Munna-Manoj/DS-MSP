---
description: "Find Python recipes for using DS-MSP camera models, image operations, calibration, conversion, and pose estimation."
---

# Python recipes and verified numbers

Choose a Python example by task, then check the reported measurements against the conditions of that example. If you have never projected a point, start with [the first Python program](../learn/first-steps.md).

<details class="field-guide" markdown="1">
<summary>How does a cropped image preserve a 3D point?</summary>

A point has both a distance along the optical axis and a distance from the camera centre. Try both depth conventions for the same corner. Mixing them during the return to the original camera changes the recovered scale.

<div data-field="crop"></div>

</details>

## Choose a Python workflow { #recipes }

| You want to | Read |
|---|---|
| Project 3D points and unproject pixels with any of the five models | [Multi-model guide](../MULTI_MODEL.md) |
| Produce a pinhole image and its camera matrix | [Undistort images](../how-to/undistort_images.md) |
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

DS-MSP retired DS+ and OCam because some of their lens parameters can mimic camera rotation. For example, OCam can absorb a change in camera roll into the mapping from image coordinates to pixels. Two different camera orientations can then explain the same measurements. The decision and the evidence are in [ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md).

<span id="verified-numbers"></span>

## Check a result against its input { #recorded-example-measurements }

In the [two-pass calibration example](../learn/opencv_fisheye_calibration.md#terminal), compare the left TUM-VI camera on the same 3,548 test corners. The root mean square error falls from 0.5728 pixels after the first pass to 0.5679 pixels after the second. Reuse the supplied observations to reproduce those numbers. A different camera or set of photographs calls for a new comparison.

<details markdown="1">
<summary>Check the bundled Double Sphere camera and the OpenCV projection benchmark</summary>

The [bundled checkerboard data](https://github.com/Munna-Manoj/DS-MSP/blob/main/test_config.json) contains measured corners from two images. Each square is 20 cm wide. The following checks use NumPy 1.26.4 and OpenCV 5.0.0.

| Check | Recorded result | What to compare |
|---|---|---|
| [Inverse projection](https://github.com/Munna-Manoj/DS-MSP/blob/main/tests/verify_k_inverse.py) in three undistortion modes | Mean error below 0.00003 px in each mode | Original pixel and pixel recovered after the coordinate round trip |
| [Board reconstruction](https://github.com/Munna-Manoj/DS-MSP/blob/main/tests/verify_3d_reconstruction.py) in the first image | Mean position error 0.835 mm, mean square width 20.00 cm | Intersections of rays with the fitted board plane and known corner positions |
| [Board pose with reference lens parameters](https://github.com/Munna-Manoj/DS-MSP/blob/main/tests/verify_calibration.py) | Root mean square error of 0.43 px on the first image and 0.85 px on the second | Measured pixels and pixels predicted by the fitted pose |
| [Double Sphere calibration](https://github.com/Munna-Manoj/DS-MSP/blob/main/tests/verify_calibration.py) using both images | Root mean square error of 0.57 px | Measured pixels and predictions after fitting the lens and poses together |

The fitted lens parameters differ from the reference even with a subpixel error.

| Parameter | Fitted | Reference |
|---|---:|---:|
| Horizontal focal scale (px) | 733.9 | 711.6 |
| Vertical focal scale (px) | 733.0 | 711.2 |
| Principal point column (px) | 951.7 | 949.2 |
| Principal point row (px) | 517.9 | 518.8 |
| Axial shift | 0.2295 | 0.1832 |
| Blend weight | 0.8165 | 0.8086 |

With only one or two views of a flat board, changes in the Double Sphere shape parameters can offset a change in focal length. Compare predicted pixels with observed corners before interpreting differences in the individual parameters. See [Are two models the same camera?](../explain/are_two_models_the_same_camera.md).

A separate [numerical benchmark](https://github.com/Munna-Manoj/DS-MSP/blob/main/benchmarks/benchmark.py) projects the same points with DS-MSP and OpenCV using identical lens parameters. These maximum pixel differences measure agreement between implementations on the sampled points.

| Model | Maximum difference in pixels |
|---|---:|
| Kannala–Brandt | 2.56 × 10⁻¹³ |
| RadTan | 1.28 × 10⁻¹³ |

Run the checks from [a source checkout](../learn/README.md#setup-once). The Bash script runs the image checks, and the benchmark compares projection results.

~~~bash
python -m pip install -r requirements-dev.txt
pytest
bash verify_all.sh
python benchmarks/benchmark.py
~~~

</details>

## Rig accuracy evidence

For a rig, the distance between camera centres is only one part of the result. With independent ground truth and an application accuracy profile, the report evaluates each required camera pair on the following quantities.

- Rotation.
- Camera-center vector and direction.
- Median (p50), 95th-percentile (p95), and maximum displacement over sampled points in the declared 3D region of interest (ROI).

The older Blender tables report a 0.16% error in the distance between camera centres. That distance can be accurate even when a camera points in the wrong direction. In Scenario 1, fitting the since-removed DS+ model from scratch gave the following results.

- 0.0084% baseline-length error.
- 2.41° rotation error.
- 425 mm p95 displacement over a 1 to 10 m ROI.

See the [Blender evaluation](../RIG_BLENDER_EVALUATION.md).

For a completed calibration, the [run manifest](../rig/reference/output-files.md#run-manifest-and-replay) records what produced the result.

- The exact code and configuration.
- Source-file and effective-input hashes.
- The numerical environment and output hashes.

Keep the manifest with the output files to verify inputs or replay a run in a new folder.

A rig can mix the five supported models, such as `kb` fisheye and `radtan` pinhole cameras. Recovering the camera positions still requires informative, correctly associated observations.
