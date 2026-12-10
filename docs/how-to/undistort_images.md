---
description: "Rectify a calibrated fisheye image into a pinhole view and choose a crop using DS-MSP’s balance setting."
---

# Undistort a fisheye image

Create a perspective image from a calibrated Double Sphere fisheye frame in Python. The `balance` setting chooses how much scene to keep and how much empty border to crop.

A pinhole view is a perspective image whose valid rays lie in a forward-facing half-space. It cannot contain a full view wider than 180 degrees; see [projection validity and field of view](../explain/projection_validity_and_fov.md) for the limits.

What you need:

- `ds_msp` installed, plus `opencv-python` and `numpy` (both come with it).
- A calibrated camera, here a Double Sphere model with known intrinsics. To calibrate first, follow [camera calibration](../CALIBRATE_GUIDE.md).
- The snippets read `assets/test_image.jpg`, which ships in the repo. Run them from the repo root, or point the path at your own fisheye frame.


For the Python example modules on this page, follow [the source-repository setup](../learn/README.md#setup-once) and run `python -m docs_src...` from the repository root. Bundled-example programs do not require the optional TUM-VI download.

## Undistort an image in three calls

Build the camera, ask for a new pinhole intrinsic matrix, then remap. `ds_msp.cv` mirrors the
[`cv2.fisheye`](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html) function
calling style. These functions use Double Sphere parameters `D = [xi, alpha]`; do not substitute an OpenCV fisheye coefficient vector. For another DS-MSP camera model, use [the general image operations](../reference/ops.md).

{* docs_src/how_to/undistort_images/estimate_and_undistort.py hl[20,21,28,29] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.undistort_images.estimate_and_undistort
D = [0.183, 0.809]
(1080, 1920, 3)
284.56
```

</div>

The program writes `undistorted.jpg` in the system temporary directory. With an accurate calibration, the perspective mapping straightens scene lines that curved under the fisheye projection.

The new focal length (`284.56 px`) is shorter than the original (`711.57 px`) because `balance=0.0` zooms out to keep the widest possible view.

`estimateNewCameraMatrixForUndistortRectify` returns a single matrix `K_new` with `fx_new == fy_new`, so the chosen output focal scale is the same on both image axes. Pass that exact `K_new` to `undistortImage` via `Knew=` so the map and the matrix agree.

## Or use the object API

If you already have a `DoubleSphereCamera`, `undistort_image` does the same job in one call and hands back the matrix it chose. Called with `K_new=None`, it builds a balanced matrix at `balance=0.5`.

`undistort_image` takes no `balance` argument, and passing one raises `TypeError`. To pick a different balance, build the matrix with `estimateNewCameraMatrixForUndistortRectify(..., balance=...)` and pass it as `K_new=`:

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

The two APIs are equivalent:

- The OpenCV-style functions use familiar names but require the Double Sphere coefficient convention above.
- The object method is the shorter path when you already hold the camera.

## Control the FOV-vs-border trade-off with `balance`

`balance` slides between two extremes of the same image:

- **Lower** `balance` keeps more of the scene, at the cost of black corners.
- **Higher** `balance` crops in until the borders are gone.

| `balance` | New focal `fx_new` | Black-border fraction | What you get |
| :-- | :-- | :-- | :-- |
| `0.0` | `284.56 px` | `0.075` | Widest field of view: the most scene, with black corners |
| `0.5` | `426.84 px` | `0.001` | Compromise (object-API default) |
| `1.0` | `569.12 px` | `0.000` | Tightest crop — no borders, least scene |

<span id="measure-the-trade-off-yourself"></span>

### Measure the trade-off on the bundled image

The example’s `black_fraction` counts pixels whose three color channels are all zero. It is a useful border proxy on this sample, but a genuinely black object also counts; it is not a geometric validity mask. Run the example to compare this proxy across the three crops:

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

For this bundled camera, going from `balance=0.0` to `balance=1.0`:

- The black-border fraction drops from `0.075` to `0.000`.
- The focal length exactly doubles, from `284.56 px` to `569.12 px`.
- `balance=0.5` gives `426.84 px`, exactly the midpoint. `balance` interpolates the focal linearly, so you can predict any intermediate value.

For this example, removing empty borders narrows the view. Check your own image and calibration rather than assuming the same focal ratio or black-pixel fraction.

## Troubleshooting: my undistorted image has black borders

Black borders can occur where the output view asks for rays outside the source image. First check that the calibration and image dimensions match, then tune `balance`:

- Raise it toward `1.0` to crop the empty corners away.
- Lower it toward `0.0` to keep more scene.

For the geometric limits of the output view, see
[Projection validity and FOV](../explain/projection_validity_and_fov.md).

Check that `cv2.imread` returned an image before passing it to `undistortImage`. The following error in this example means the image could not be read:

```text
AttributeError: 'NoneType' object has no attribute 'shape'
```

The image path did not resolve. Run from the repo root so `assets/test_image.jpg` is found.

## Compare output views and coverage { #try-it-yourself }

Set `balance=0.3` in `estimateNewCameraMatrixForUndistortRectify`. Before you run it, predict:

- Will the black-border fraction be closer to `0.075` or to `0.000`?
- Will `fx_new` land between `284.56` and `569.12`?

Then pass the resulting `K_new` through `undistortImage(img, cam.K, cam.D, Knew=K_new)`, as in the setup snippet, and check your guess with `black_fraction(...)` on that result.

<span id="related"></span>

## Continue with other camera models and projection limits

- **Why this works:** [Projection validity and FOV](../explain/projection_validity_and_fov.md) explains why a > 180° FOV can't fit a pinhole and black borders are geometric, not a defect.
- **Functions used here:** [`ds_msp/cv.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/cv.py) (`estimateNewCameraMatrixForUndistortRectify`, `undistortImage`).
- **Object API:** [`ds_msp/model.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/model.py) (`DoubleSphereCamera.undistort_image`, `compute_K_new`).
- **Any `CameraModel`:** the `Undistorter` class in [`ds_msp/ops/undistort.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/ops/undistort.py) generalizes the algorithm to the newer contract-based models in `ds_msp.models`.
