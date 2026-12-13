---
description: "Rectify a calibrated fisheye image into a pinhole view and choose a crop using DS-MSP’s balance setting."
---

# Undistort a fisheye image

Choose **Pinhole plane** and move **Balance** to straighten the fisheye photograph. Watch the board near the edge as you trade a wider view with empty corners for a tighter crop.

<div data-optics="ray" hidden></div>
<div data-board-lab="plane"></div>

Each output pixel specifies a viewing direction. The remapper finds the pixel in the original photograph that sees the same direction and copies its color.

Move **Simulated range**. The pink point moves along the ray, but the source pixel stays fixed. The virtual pinhole and the fisheye share a camera center, so the mapping works without knowing the point’s distance. Moving the center would change the viewing direction by an amount that depends on depth.

For the derivation and a square crop aimed at an object, see [return a prediction to the physical camera](../learn/01_fisheye_and_camera_models.md#return-a-prediction-to-the-physical-camera).

## Prepare the example

Use a [source checkout](../learn/README.md#setup-once) with DS-MSP, OpenCV and NumPy installed. Run the examples from the repository root. They use the bundled first photo with rounded calibration parameters. For your own capture, use its matching [calibration](../CALIBRATE_GUIDE.md) and resolution.

## Undistort an image in three calls

Build the camera, choose the output intrinsics and then sample the source. The [OpenCV-style interface](../reference/cv.md) uses the two Double Sphere coefficients in order, axial shift followed by blend weight. OpenCV fisheye distortion coefficients describe a different model.

{* docs_src/how_to/undistort_images/estimate_and_undistort.py hl[20,21,28,29] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.undistort_images.estimate_and_undistort
D = [0.183, 0.809]
(1080, 1920, 3)
284.56
```

</div>

The program writes the straightened JPEG in the system temporary directory. The widest setting uses a focal length of 284.56 pixels. Pass the same output matrix to the remapper and to downstream code that interprets the resulting pixels.

## Or use the object API

The object method chooses a balance of 0.5 by default. To change it, supply a precomputed matrix. The example also shows the exception raised when balance is passed directly to the image method.

{* docs_src/how_to/undistort_images/object_api.py hl[21,27,32:34] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.undistort_images.object_api
(1080, 1920, 3)
426.84
TypeError: DoubleSphereCamera.undistort_image() got an unexpected keyword argument 'balance'
569.12
```

</div>

The example deliberately tries an unsupported argument. The final line shows the corrected call with a new camera matrix and a focal length of 569.12 pixels.

## Choose the balance { #control-the-fov-vs-border-trade-off-with-balance }

A lower setting keeps more of the room. A higher setting zooms in. Use the table to choose a starting point for this capture.

| `balance` | New focal `fx_new` | Black-border fraction | What you get |
| :-- | :-- | :-- | :-- |
| `0.0` | `284.56 px` | `0.075` | Widest field of view: the most scene, with black corners |
| `0.5` | `426.84 px` | `0.001` | Compromise (object-API default) |
| `1.0` | `569.12 px` | `0.000` | Tightest crop — no borders, least scene |

<span id="measure-the-trade-off-yourself"></span>

### Measure the trade-off on the bundled image

The script counts pixels where all three channels are zero. A black object also contributes to this count. Use the geometric sampling mask when you need to distinguish real black content from missing coverage.

{* docs_src/how_to/undistort_images/balance_tradeoff.py hl[27:34] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.undistort_images.balance_tradeoff
balance=0.0  fx_new=284.56 px  black_fraction=0.075
balance=0.5  fx_new=426.84 px  black_fraction=0.001
balance=1.0  fx_new=569.12 px  black_fraction=0.000
fx_new(1.0) / fx_new(0.0) = 2.00
midpoint(0.0, 1.0) = 426.84  (balance=0.5 gives 426.84)
```

</div>

On this sample the focal length doubles across the slider. Empty borders shrink as the view narrows. The amount of missing coverage depends on the source lens and image dimensions.

## Troubleshooting: my undistorted image has black borders

An empty border means a requested direction lacks a source sample. Verify the input dimensions and calibration first. Raise balance to narrow the field of view. If you need more of the source, lower it and retain a mask for unsupported samples.

An unreadable file fails earlier. If the image loader returns no image, check the working directory and input path.

~~~text
AttributeError: 'NoneType' object has no attribute 'shape'
~~~

## Compare output views and coverage { #try-it-yourself }

Set balance to 0.3 in the viewer. Predict the focal length by moving 30 percent of the way between the two endpoints. Verify your answer in the readout, then try the same setting in the Python example.

<span id="related"></span>

## Continue with other camera models and projection limits

Read about [projection limits](../explain/projection_validity_and_fov.md), compare the [camera interface](../reference/core.md) with the [OpenCV-style functions](../reference/cv.md), or use the [general image operations](../reference/ops.md) for other camera models.
