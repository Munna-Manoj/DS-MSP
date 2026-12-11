---
description: Understand fisheye camera models, turn pixels into rays in Python, and use a published calibration to straighten a real image.
---

# Understand a fisheye camera

A camera model connects a point in an image to a direction in 3D. Start here if you want to understand what DS-MSP's `project()` and `unproject()` functions do before using them on your own camera.

<figure markdown="span">
![The same fisheye frame before and after conversion to a pinhole view](../assets/undistort_demo.gif)
<figcaption>Left: the original fisheye frame. Right: a pinhole view made from it. Straightening the image changes how much of the scene fits in the output.</figcaption>
</figure>

You will turn three pixels into viewing directions, check that they map back to the same pixels, and then see how that operation produces the image above. The first example needs no photos or dataset.

## Prepare for the pixel-to-ray example { #before-you-start }

Install Python 3.10 or later and [install DS-MSP](install.md). Basic Python and NumPy arrays are enough for the first example. You can copy the program into a file and run it from any directory.

The [real-image example](#try-a-real-fisheye-image) later in this page needs a repository checkout and the TUM-VI dataset. Its setup is separate so you can learn the API before downloading data.

## Turn pixels into viewing directions

A pixel gives you a direction from the camera, not the distance to an object. DS-MSP represents that direction as a unit-length vector called a bearing ray. The camera frame uses `+X` to the right, `+Y` down and `+Z` forward.

| Operation | Input | Output |
|---|---|---|
| `unproject()` | Image pixels, shape `(N, 2)` | Unit rays, shape `(N, 3)`, and a validity mask |
| `project()` | Camera-frame points or directions, shape `(N, 3)` | Image pixels, shape `(N, 2)`, and a validity mask |

Save this complete program as `camera_rays.py`. The example creates an ideal equidistant fisheye; these parameters are for learning, not a calibration for your camera.

{* docs_src/learn/fisheye_and_camera_models/tutorial_py310.py hl[10:13] *}

Run the program:

```bash
python camera_rays.py
```

Expected output:

```text
valid pixels: [True, True, True]
unit rays: [[0.0, 0.0, 1.0], [0.479, 0.0, 0.878], [0.0, 0.479, 0.878]]
round-trip below 1e-9 px: True
```

The center pixel `(320, 240)` points straight forward: `[0, 0, 1]`. Moving 100 pixels right gives the ray a positive `X` component. Moving 100 pixels down gives it a positive `Y` component. Unprojection does not recover object depth.

## Check what the round trip tells you

The program unprojects each pixel and projects the resulting ray back into the image. A small difference checks that the two operations agree for those pixels. The program measures error only where both validity masks are `True`.

Passing this check does not show that the model matches a physical lens. Even incorrect calibration parameters can round-trip consistently. To assess calibration quality, compare predicted pixels with independent observations; the [camera calibration lesson](capstone_calibrating_a_real_camera.md) shows that distinction.

Small floating-point differences are normal. The example checks a tolerance of `1e-9` pixels rather than requiring the last printed digit to be identical on every computer. See [validity masks](validity-masks.md) before using results outside the model's valid domain.

## Read the camera's parameters

The example uses a Kannala–Brandt model, abbreviated KB. Its focal scales and principal point locate pixels; its four distortion coefficients control how angle from the optical axis maps to image radius. Here, the coefficients default to zero, giving an ideal equidistant fisheye.

| Parameters | Meaning | Units |
|---|---|---|
| `fx`, `fy` | Horizontal and vertical focal scales | Pixels |
| `cx`, `cy` | Principal point, where the optical axis meets the image | Pixels |
| `k1` to `k4` | Coefficients of the angle polynomial | Dimensionless |

A real calibration supplies these values. DS-MSP can [load them from Kalibr YAML](../how-to/read_write_kalibr.md). Kalibr's `pinhole` camera model with `equidistant` distortion maps to DS-MSP's KB model. Keep the model type with the numbers: coefficients from one model cannot be pasted into another.

## Understand the straightened image

An ideal pinhole maps a point to a pixel by dividing its horizontal and vertical coordinates by its forward coordinate, `Z`. Rays near 90° from the optical axis have `Z` near zero, so their projected coordinates grow without bound.

A fisheye model uses a different mapping to represent wide viewing angles. Rectification chooses a virtual pinhole camera and, for each output pixel, finds the corresponding ray and source fisheye pixel. The output samples the original image at that location.

The `balance` setting in DS-MSP controls the virtual pinhole's crop:

| Setting | What to expect |
|---|---|
| `balance=0.0` | A wider view, potentially with black borders |
| `balance=1.0` | A tighter view, reducing unmapped borders |

A single finite pinhole image cannot retain rays at or beyond 90° from its own optical axis. Use [spherical or cylindrical reprojection](spherical_and_cylindrical_reprojection.md) when a pinhole crop discards directions you need.

## Try a real fisheye image

The repository includes a complete example that loads TUM-VI's published calibration, checks a 1,600-pixel grid and rectifies one image. Follow [the repository and dataset setup](README.md#setup-once), then run this command from the repository root:

```bash
python examples/01_realdata_fisheye_tumvi.py
```

Look for `loaded published TUM-VI cam0 calibration` and the printed round-trip error. The script writes two files:

| File | What to inspect |
|---|---|
| `results/learn/01_fisheye_raw.png` | Curved scene lines in the original frame |
| `results/learn/01_fisheye_rectified.png` | The same scene sampled into a pinhole view |

If the script reports `TUM-VI room1 not found`, complete the dataset download before retrying. If Python cannot find the example file, change into the DS-MSP repository directory.

## Change one pixel, then continue

Change `[420., 240.]` in `camera_rays.py` to `[220., 240.]`. Predict which ray component changes sign, then run it again. The horizontal component should become negative while the round-trip check remains `True`.

Continue with [the Double Sphere model](02_double_sphere_model.md) to follow the geometry behind another camera model. For practical image processing, go directly to [undistort an image](../how-to/undistort_images.md).
