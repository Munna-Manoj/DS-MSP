---
description: "Load camera calibration from Kalibr YAML and write supported DS-MSP models back to Kalibr format."
---

# Read and write Kalibr camchain YAML

Kalibr stores calibration in a YAML file called a **camchain**. Load an existing camera from that file or write a fitted DS-MSP camera for use in Kalibr.

Each section of the file describes one camera. Starting with the second camera, a matrix also maps 3D points from the previous camera’s coordinates into the current camera’s coordinates.

[Install DS-MSP](../learn/install.md) to use your own file. For the examples, follow [the source setup](../learn/README.md#setup-once) and work from the repository root. The [writing example](#write-a-model-to-kalibr-yaml) and [round-trip check](#confirm-the-round-trip) need no external data.

To reproduce the reading examples, download the TUM-VI sample first.

```bash
bash scripts/download_datasets.sh tumvi
```

## Read a camchain in one call

Select the first camera. The loader uses both the projection and distortion fields to choose a DS-MSP model.

```python
from ds_msp.io.kalibr import load_kalibr

path = "datasets/tumvi/dataset-room1_512_16/dso/camchain.yaml"
model = load_kalibr(path, cam="cam0")

print(type(model).__name__)   # -> KannalaBrandtModel
print(model.name)             # -> 'kb'
```

This excerpt needs the TUM-VI file at the stated path. Substitute your own camchain path to load a different calibration. [`examples/09_monocular_vo_tumvi.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/09_monocular_vo_tumvi.py#L110)
makes the same call against real footage.

The TUM-VI camchain declares `camera_model: pinhole` with `distortion_model: equidistant`, Kalibr's name for the Kannala-Brandt fisheye model. So `load_kalibr` returns a `KannalaBrandtModel`: the file picks the class, not you.

`cam="cam0"` selects which camera in the chain to load:

- A stereo camchain has `cam0`, `cam1`, and so on. Pass `cam="cam1"` for the second camera.
- If the requested name is absent, the loader falls back to the alphabetically first `cam*` key. Check the file’s camera names before loading a multi-camera setup so this fallback does not select the wrong lens.

## Get the resolution too

`load_kalibr` returns only the model. When you also need the sensor size — and you
do, to write the file back out — call `load_kalibr_with_resolution`. It returns
`(model, (width, height))`:

```python
from ds_msp.io.kalibr import load_kalibr_with_resolution

path = "datasets/tumvi/dataset-room1_512_16/dso/camchain.yaml"
model, (width, height) = load_kalibr_with_resolution(path, cam="cam0")

print((width, height))                 # -> (512, 512)
print(round(model.K[0, 0], 4))         # fx -> 190.9785
print(round(model.K[1, 1], 4))         # fy -> 190.9733
print(round(model.K[0, 2], 4))         # cx -> 254.9317
print(model.distortion.round(6).tolist())
# -> [0.003482, 0.000715, -0.002053, 0.000203]   (k1, k2, k3, k4)
```

The resolution example uses the same TUM-VI file. See
[`examples/02_double_sphere_tumvi.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/02_double_sphere_tumvi.py#L57)
for the runnable call.

What the printed values are:

- `model.K` is the 3×3 intrinsic matrix.
- `model.distortion` is the `(4,)` Kannala-Brandt coefficient vector `[k1, k2, k3, k4]`, the four `distortion_coeffs` from the YAML in order.

## Which models the Kalibr I/O supports

DS-MSP maps five model families to and from the Kalibr camchain format:

- **On read**, the `camera_model` / `distortion_model` pair in the YAML decides the DS-MSP class.
- **On save**, the model's type decides the fields written.

This table gives the mapping for each family:

| DS-MSP model | Kalibr `camera_model` | `distortion_model` | `intrinsics` order | `distortion_coeffs` |
| :--- | :--- | :--- | :--- | :--- |
| `DoubleSphereModel` | `ds` | `none` | `[xi, alpha, fx, fy, cx, cy]` | `[]` |
| `EUCMModel` | `eucm` | `none` | `[alpha, beta, fx, fy, cx, cy]` | `[]` |
| `KannalaBrandtModel` | `pinhole` | `equidistant` | `[fx, fy, cx, cy]` | `[k1, k2, k3, k4]` |
| `RadTanModel` | `pinhole` | `radtan` | `[fx, fy, cx, cy]` | `[k1, k2, p1, p2]` |
| `UCMModel` | `omni` | `none` | `[xi_mei, fx, fy, cx, cy]` | `[]` |

<span id="two-mappings-need-care"></span>

### Check UCM parameters and RadTan export limits

- **UCM `xi`**: Kalibr's `omni` model stores the Mei mirror parameter `xi_mei = alpha / (1 - alpha)`, not DS-MSP's unified `alpha`. The I/O converts both ways automatically.
- **RadTan `k3`**: Kalibr's `radtan` has only four coefficients (`k1, k2, p1, p2`). A non-zero `k3` is **dropped on export with a warning**, so keep `k3 = 0` for an exact round-trip.

Two edge cases on read:

- A plain `pinhole` with `distortion_model: none` loads as a `RadTanModel` with zero distortion.
- An `omni` model carrying distortion raises `NotImplementedError`, because the combination is not representable.

<span id="one-recipe-five-families"></span>

### Use the same load and save calls for each family

This page shows two families end to end, a Kannala-Brandt read and a Double Sphere write. They stand for all five:

- `load_kalibr` reads whatever class the file declares.
- `save_kalibr` emits whatever class you hand it.

To write an EUCM, UCM, or RadTan file, pass that model to the same `save_kalibr` call below.

Earlier releases also wrote two DS-MSP-only formats, `ds_plus` and `ocam`. Those models were removed ([ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)); reading such a stanza now raises an error that says so.

## Write a model to Kalibr YAML

`save_kalibr(model, path, width, height, cam="cam0")` writes one model as a single-camera camchain. It reads the model's type and emits the matching `camera_model` / `distortion_model` / `intrinsics` fields from the table above:

{* docs_src/how_to/read_write_kalibr/write_kalibr_yaml.py hl[19:20] *}

<div class="termy">

```console
$ python -m docs_src.how_to.read_write_kalibr.write_kalibr_yaml
cam0:
  camera_model: ds
  intrinsics: [0.183, 0.809, 711.57, 711.24, 949.18, 518.81]
  distortion_model: none
  distortion_coeffs: []
  resolution: [1920, 1080]
```

</div>

The `intrinsics` list has two parts:

- `xi, alpha` (`0.183, 0.809`), the Double Sphere ordering Kalibr expects.
- `fx, fy, cx, cy` (`711.57, 711.24, 949.18, 518.81`).

`save_kalibr` placed every field in the right slot, so you never format the YAML by hand.

## Confirm the round-trip

For parameters representable in Kalibr, save and reload the file before using it downstream. This example checks the model class and parameter difference:

{* docs_src/how_to/read_write_kalibr/roundtrip_kalibr_yaml.py hl[20:21] *}

<div class="termy">

```console
$ python -m docs_src.how_to.read_write_kalibr.roundtrip_kalibr_yaml
True
True
0.0
```

</div>

The reloaded model is the same class with identical `params`: max difference **0.0** here, exact to machine precision.

- EUCM, KB, UCM, and RadTan with `k3 = 0` have supported round trips. Use a numerical tolerance when comparing parameters, especially across UCM’s parameter conversion.
- RadTan with `k3 ≠ 0` loses only `k3`.
- `model.params` is each model's flat parameter vector (Double Sphere: `[fx, fy, cx, cy, xi, alpha]`). Comparing `params` is the quickest way to assert two models are equal.

<details class="field-guide" markdown="1">
<summary>Which way does the camera transform run?</summary>

Choose an image pair. The same board corner has different coordinates in the two cameras. Transform the left camera’s estimate into the right camera frame before comparing it with the right camera’s estimate.

<div data-field="extrinsics"></div>

</details>

## Read stereo extrinsics

The **extrinsics** describe the position and orientation of one camera relative to another. Read the second camera’s 4 × 4 matrix to transform points from camera 0 to camera 1.

```python
import numpy as np
from ds_msp.io.kalibr import load_kalibr_extrinsics

path = "datasets/tumvi/dataset-room1_512_16/dso/camchain.yaml"
T_cam1_cam0 = load_kalibr_extrinsics(path, cam="cam1")   # 4x4, cam0 -> cam1
print(T_cam1_cam0.shape)                                 # -> (4, 4)
print(round(float(np.linalg.norm(T_cam1_cam0[:3, 3])), 5))  # baseline -> 0.10109 m
```

This transform example also uses the TUM-VI camchain. See
[`examples/06_stereo_extrinsics_tumvi.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/06_stereo_extrinsics_tumvi.py#L83)
for the runnable call.

The translation column gives the location of camera 0’s center in camera 1’s coordinates. Its length is the **baseline**, the distance between the two cameras. For this TUM-VI pair the baseline is 0.10109 m, about 10 cm.

Only `cam1` and later cameras carry `T_cn_cnm1`. `cam0` is the chain origin, so this call raises an error:

```python
load_kalibr_extrinsics(path, cam="cam0")
# -> KeyError: "'cam0' has no T_cn_cnm1 in ..."
```

Pass `cam="cam1"` or higher to read a transform. For `cam0` the relative pose is the identity by definition.

<span id="real-world-usage"></span>

## Use the loaded camera in a motion example

[`examples/09_monocular_vo_tumvi.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/09_monocular_vo_tumvi.py)
loads the same TUM-VI camchain with `load_kalibr` to drive monocular visual
odometry on real data — the recipe above is exactly the front end of that pipeline.

## Confirm it works for a second camera

A multi-camera camchain has one block per camera. Change `cam="cam0"` to `cam="cam1"` in the [read recipe](#get-the-resolution-too) and reload from the
same TUM-VI camchain — same `KannalaBrandtModel` class, different `fx`/distortion
(it's the other physical lens): `fx` rounds to **190.4424**.

<span id="related"></span>

## Continue with conversion or calibration

- **Convert the loaded model to another model** before exporting — e.g. read a Kalibr
  KB file and write back a Double Sphere or OpenCV-ready model:
  [Convert a calibration between camera models](convert_between_models.md).
- **Calibrate from scratch, then export** to Kalibr for the rest of your toolchain:
  [Calibrate any camera model](calibrate_any_model.md).

---

Source: [`ds_msp/io/kalibr.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/io/kalibr.py).
