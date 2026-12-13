---
description: "Use a common camera interface across DS-MSP models for projection, conversion, image rectification, and pose estimation."
---

# Many camera models, one API

Use the same projection and image-processing interface with five camera models. This guide connects model conversion, image correction, and pose estimation for Python applications.

<details class="field-guide" markdown="1">
<summary>Which errors grow toward the edge?</summary>

Change the focal length and watch how the error grows toward the edge. Then move the image center. Which change shifts even the points near the middle? Check the largest error as well as the median before choosing a replacement lens model.

<div data-field="lens"></div>

</details>

![The same camera in five models: distance from the centre against angle, and the distance in px between each converted model and the source](assets/guide/models-same-camera.webp){ .shot }

Install DS-MSP before running the Python examples. They use the bundled Double Sphere sample, a 1920 × 1080 camera with a field of view of about 222°. The right panel shows how far each converted model places a pixel from its position in the original model.

~~~bash
python -m pip install ds-msp
~~~

To convert a lens in the browser instead, follow the [Studio convert guide](studio-tutorial/08-convert.md).

## Step 1: Convert a lens from the terminal

`ds-msp convert` fits another model from a calibration’s `lensinfo.dsl`, without the original images. If you already have the file, run only the conversion command and replace its path.

To reproduce the calibration command first, prepare the photos and `calib_config.yml` from [single-camera setup](CALIBRATE_GUIDE.md), with `save_path: results`. The optional `/dev/null` redirection uses a Unix shell; omit it on other shells.

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet > /dev/null
$ ds-msp convert --lensinfo results/lensinfo.dsl --to radtan --output radtan.json
kb -> radtan  (2592x1800, 58 views, 1950 corners, 0.37 s)
fit: 0.904 px RMS, median 0.725, 95% under 1.473 px; up to 64.6 deg off axis
  field of view      all: 1.034 px RMS over 1954 corners
  field of view  130 deg: 0.904 px RMS over 1950 corners
note: radtan is fitted only up to 64.6 deg off axis; this lens has data up to 66.9 deg. Of 1954 corners, 4 lie outside the 130 deg field of view it was fitted over, to keep the fit within 1 px. Do not use the model beyond that field of view.
params: 1005.86, 1005.66, 1275.51, 878.191, -0.140761, 0.0129441, 1.79126e-06, -2.81741e-06, -9.50253e-05
wrote radtan.json
```

</div>

Read the fit error, retained corner count, and fitted field of view together. The target approximates the source over those samples; it does not establish accuracy outside that region.

Other targets: `ds`, `eucm`, `ucm`, `kb`. See [Convert from a calibration lensinfo](how-to/convert_with_lensinfo.md) for the options.

## Step 2: Convert in Python

`convert(source, target_class, width=..., height=...)` fits `target_class` to reproduce `source`'s geometry. Any model in the library is a valid source or target.

The bundled DS sample converted to each model, fit error over the sampled pixels:

| Target | RMS (px) | Median (px) | Max (px) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| EUCM | 0.044 | 0.033 | 0.341 | two shape parameters, like DS |
| KB | 0.0027 | 0.0018 | 0.035 | OpenCV-ready |
| UCM | 1.071 | 0.369 | 7.207 | one shape parameter (`alpha`) against DS's two |
| RadTan, fitted to a 90 degree FOV | 0.036 | 0.033 | 0.129 | a perspective model maps only rays with `z > 0`, so the fit is restricted to that region and says so |

These recorded rows use `convert(DoubleSphereModel.sample(), cls, width=1920, height=1080)`, with `max_fov_deg=90` for RadTan. Different sample regions or fitting settings can change the comparison.

The pipeline mirrors Fisheye-Calib-Adapter:

1. Sample a pixel grid across the image.
2. Unproject each pixel with the **source** model to a bearing ray.
3. Linear-seed the **target** model's distortion (intrinsics inherited from the source).
4. Refine with Levenberg-Marquardt, using the target's **analytic** parameter Jacobian, minimizing pixel reprojection error.

The full API, every report field and the recipes are in [Convert between models](how-to/convert_between_models.md). Pass `max_fov_deg=...` to restrict the fit and the report to the region a narrow target can represent, see [Restrict the FOV for narrow targets](how-to/convert_between_models.md#restrict-the-fov-for-narrow-targets).

## Step 3: Run the same code on any model

The operations below accept the common `CameraModel` interface. Their examples use the bundled sample as `cam`; load your calibration or unpack `cam, report = convert(source, target_class, width=..., height=...)` to use a converted model.

To run `python -m docs_src...`, follow [source-repository setup](learn/README.md#setup-once) and work from its root. The bundled examples need no optional dataset download.

### Project and unproject

{* docs_src/guides/multi_model/project_unproject.py hl[17,22] *}

<div class="termy">

```console
$ python -m docs_src.guides.multi_model.project_unproject
[[979.227, 518.81], [1028.735, 479.051]]
[True, True]
[[0.049938, 0.0, 0.998752], [0.131876, -0.065938, 0.989071]]
[1.0, 1.0]
```

</div>

`valid` flags points the model cannot represent, such as points behind a narrow lens or outside a fisheye's field of view. Always mask by it. Every valid unprojected ray is unit-norm, which the last line confirms. Mathematical validity does not imply that a pixel lies inside your image; check its bounds separately.

### Undistort an image to a pinhole view

{* docs_src/guides/multi_model/undistort_image.py hl[17:19] *}

<div class="termy">

```console
$ python -m docs_src.guides.multi_model.undistort_image
(1080, 1920, 3)
426.84
```

</div>

`balance` slides from `0.0` (widest view, black borders) to `1.0` (tightest crop, no borders). See [Undistort images](how-to/undistort_images.md) for the trade-off, measured.

### Undistort and distort points

{* docs_src/guides/multi_model/undistort_distort_points.py hl[21,26] *}

<div class="termy">

```console
$ python -m docs_src.guides.multi_model.undistort_distort_points
[[715.819, 509.335], [923.194, 376.167]]
[True, True]
[[640.0, 480.0], [900.0, 300.0]]
round-trip max error: 2.89e-10 px
```

</div>

Use `undistort_points` to move detections into a pinhole frame for classic algorithms. Use `distort_points` to draw pinhole-space results back onto the fisheye image. Both round-trip to **2.89e-10 px** here.

### Pose estimation (PnP)

{* docs_src/guides/multi_model/solve_pnp_cookbook.py hl[20] *}

<div class="termy">

```console
$ python -m docs_src.guides.multi_model.solve_pnp_cookbook
ok=True
rvec=[-0.4809, -0.1675, -0.127]
tvec=[-0.2892, -0.0329, 0.4515]
```

</div>

`solve_pnp` works for any fisheye or omni model: it unprojects to bearing rays and solves PnP on the normalized plane when every ray is forward, or directly on the full sphere when peripheral rays are present.

The full-sphere path handles two target types:

- Non-coplanar targets: bearing DLT (ADR-0018).
- Coplanar boards: bearing homography (ADR-0019).

See [Solve PnP on a fisheye](how-to/solve_pnp_on_fisheye.md) for why a plain `cv2.solvePnP` gets this wrong on raw fisheye pixels.

<details markdown="1">
<summary>Noisy or mismatched data: robust PnP</summary>

Use `solve_pnp_robust` when some 3D–2D matches may be wrong. It estimates pose and returns an inlier mask identifying the matches it retained. Its GNC-TLS procedure gradually strengthens an outlier-rejecting loss; the camera’s projection derivatives convert the noise limit into a local pixel metric.

`solve_pnp_ransac` remains the compatibility path for classic random minimal-set consensus; its optional final polish on bearing-capable inputs is guarded against losing support or worsening the full-data truncated local-pixel score. Its legacy undersized fallback remains forward-only and normalized-plane.

</details>

### Direct OpenCV interop

`cam.K` and `cam.distortion` plug straight into OpenCV once you convert to KB or RadTan, whose distortion convention is exactly OpenCV's:

{* docs_src/guides/multi_model/opencv_interop.py hl[19,23,33,34] *}

<div class="termy">

```console
$ python -m docs_src.guides.multi_model.opencv_interop
(1080, 1920, 3)
[[610.42, 480.34], [719.18, 469.51], [598.87, 589.38], [716.85, 580.9]]
```

</div>

The projected points land within a couple of pixels of the original detections, so the round trip through `convert`, `solve_pnp` and `cv2.projectPoints` is self-consistent. The original detections were:

- `[610, 480]`
- `[720, 470]`
- `[600, 590]`
- `[715, 580]`

### Save to Kalibr YAML

Any model, calibrated directly or converted, writes to a standard Kalibr camchain with `ds_msp.io.save_kalibr(cam, path, width, height)`. See [Read/write Kalibr YAML](how-to/read_write_kalibr.md) for the field orderings per model and a verified round trip.

## Step 4: Calibrate any model

`ds_msp.calib.calibrate` bundle-adjusts **any** model using its analytic Jacobian. It is the backend of the `ds-msp-calibrate` command, which takes checkerboard, ChArUco or AprilGrid photos from a config.

Follow [Calibrate a single camera](CALIBRATE_GUIDE.md) for the command. To call the backend yourself with per-image board points, detected pixels and visibility masks, see [Calibrate any model](how-to/calibrate_any_model.md).

## Multi-model API reference

Compare model parameters and shared operations here after running the examples above.

### Supported models

All models implement the same `CameraModel` contract. Each ships pure math (`*_math.py`) plus a thin value-object class.

The contract covers:

- `project`
- `unproject`
- `project_jacobian`
- serialization

| Model | Class | Params | Notes |
| :--- | :--- | :--- | :--- |
| Double Sphere | `DoubleSphereModel` | `fx, fy, cx, cy, xi, alpha` | wide FOV, closed-form unprojection |
| UCM | `UCMModel` | `fx, fy, cx, cy, alpha` | unified (single sphere) = DS with xi = 0 |
| EUCM | `EUCMModel` | `fx, fy, cx, cy, alpha, beta` | enhanced UCM |
| Kannala-Brandt | `KannalaBrandtModel` | `fx, fy, cx, cy, k1..k4` | **= OpenCV `cv2.fisheye`** |
| RadTan / pinhole | `RadTanModel` | `fx, fy, cx, cy, k1, k2, p1, p2, k3` | **= OpenCV `cv2.projectPoints`** (needs `z > 0`) |
| (test stand-in) | `ds_msp.testing.FakeModel` | `fx, fy, cx, cy` | perfect pinhole, no fisheye math |

KB project matches `cv2.fisheye` and RadTan matches `cv2.projectPoints` to about 1e-13. Every model's analytic Jacobian is gradient-checked against finite differences.

DS+ and OCam were removed: their extra terms reproduce a camera rotation, so a rig could not determine its extrinsics ([ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)). The [EUCM+ vs DS+ vs Kannala-Brandt case study](explain/case_study_eucmplus_dsplus_kb.md) is kept as history.

### How each model's 2D-3D geometry works

**Project** maps a 3D camera-frame point to a pixel. **Unproject** maps a pixel back to a unit bearing ray. The models differ in the distortion they apply along the way:

- **Double Sphere** projects through two offset unit spheres (`xi` is the inter-sphere shift, `alpha` the blend). It handles more than 180 degrees with a closed-form unprojection.
- **UCM** is a single sphere (DS with `xi=0`); one `alpha` controls curvature.
- **EUCM** is UCM with a `beta` that stretches the radial term.
- **Kannala-Brandt** is equidistant: it distorts the angle `theta` from the axis by an odd polynomial `theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9`. This is OpenCV's `cv2.fisheye`.
- **RadTan** is the classic pinhole: perspective divide, then Brown radial (`k1, k2, k3`) and tangential (`p1, p2`) distortion. It needs `z > 0`.

### Kalibr YAML interop

`ds_msp.io` reads and writes the Kalibr `camchain` format with the source-verified per-model field orderings, for five model families (DS, EUCM, KB, RadTan, UCM). [Read/write Kalibr YAML](how-to/read_write_kalibr.md) has the field-ordering table, a save/load recipe with numerical round-trip checks, and how to read stereo extrinsics from a multi-camera camchain.

<span id="architecture-and-design-guarantees"></span>

### Architecture and contract checks

The library is layered so each piece is tested on its own. Every arrow is an allowed dependency direction; the reverse is forbidden and enforced in CI by import-linter.

<details markdown="1">
<summary>Layer diagram and the guarantees CI enforces</summary>

```mermaid
graph TD
    subgraph services["services: work on ANY model via the contract"]
        ops["ops/<br/>undistort, pose"]
        adapt["adapt/<br/>convert, evaluate, sampling"]
        calib["calib/<br/>bundle, detect, targets"]
        io["io/<br/>kalibr"]
    end
    subgraph models["models: value object + pure math"]
        mclass["DoubleSphere · UCM · EUCM<br/>KB · RadTan"]
        mmath["*_math.py<br/>(pure NumPy)"]
    end
    subgraph core["core: dependency-free foundation"]
        contracts["contracts.py<br/>CameraModel Protocol"]
        pinhole["pinhole.py"]
    end

    ops --> contracts
    adapt --> contracts
    calib --> contracts
    io --> contracts
    mclass --> mmath
    mclass -. implements .-> contracts
    mmath --> numpy["NumPy only"]
```

- **`core` imports nothing internal.** Everything else rests on it.
- **Services depend on the contract, not on concrete models, and not on each other.**
- **Each `*_math.py` is pure NumPy**, usable with no camera object at all.

Enforced by CI (pure-pytest gates):

- `core` is dependency-free; every `*_math` module is pure NumPy and self-contained.
- Services depend on the contract: `convert`, `Undistorter` and `solve_pnp` are tested against `FakeModel` with no fisheye model present.
- Every model passes the same 14-check contract suite (shapes, dtypes, round trip, unit-norm rays, analytic-Jacobian gradient check, serialization).
- No autodiff: all Jacobians are hand-derived and gradient-checked.

</details>

### Credits

The model-conversion capability is inspired by, and modeled on, prior open-source work. Full attributions are in the main `README.md` "Credits" section; the most direct sources:

- **Fisheye-Calib-Adapter** — Sangjun Lee, *"Fisheye-Calib-Adapter: An Easy Tool for Fisheye Camera Model Conversion"*, arXiv:2407.12405 (2024), [github.com/eowjd0512/fisheye-calib-adapter](https://github.com/eowjd0512/fisheye-calib-adapter). The sample, unproject, linear-seed, refine pipeline and the set of supported models follow this work (re-implemented in Python with analytic Jacobians).
- **The Double Sphere Camera Model** — Usenko, V., Demmel, N., Cremers, D., 3DV 2018, arXiv:1807.08957; reference implementation [basalt-headers](https://gitlab.com/VladyslavUsenko/basalt-headers).
- **Kalibr** — Furgale et al., [github.com/ethz-asl/kalibr](https://github.com/ethz-asl/kalibr) (DS and EUCM models contributed by Usenko, V.); YAML camchain format.
- **OpenCV** `fisheye` (Kannala-Brandt) and `calib3d` (radial-tangential) models.
- **EUCM** — Khomutenko, B., Garcia, G., Martinet, P. (2016).
- **Kannala-Brandt** — Kannala, J., Brandt, S. (2006).
