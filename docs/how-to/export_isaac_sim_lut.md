---
description: "Export a calibrated camera to an Isaac Sim lens lookup table and inspect its settings and generated files."
---

# Export a calibrated camera to Isaac Sim

Use your calibration to make an Isaac Sim camera render the same viewing directions as the real lens. DS-MSP stores the mapping between pixels and directions in two lookup table (LUT) textures.

<details class="field-guide" markdown="1">
<summary>What should a simulator do with unsupported directions?</summary>

Inspect a corner for which the lens has no usable sample. Export the mask to see which pixels need special handling. This example illustrates missing coverage separately from the Isaac Sim rendering test.

<div data-field="mask"></div>

</details>

![The Isaac Sim preview in Studio: the test room as the LUT camera renders it](../assets/studio/guide/export/09-preview-lut.webp){ .shot }

The preview shows a test room rendered through the exported lens. To check the placement of a specific point, compare its rendered position with the prediction from the calibration as described in step 5.

Start with a saved camera or its parameters.

- A calibrated camera: a calibration result, a camchain, or typed lens values. DS, UCM, EUCM, KB and RadTan are supported.
- [Install DS-MSP](../learn/install.md). Steps 1 through 3 run without Isaac Sim. Install Isaac Sim for steps 4 and 5.

The recorded command output uses a sample calibration of 58 photos (2592 x 1800, Kannala-Brandt). To click through the same export, follow the [Studio export guide](../studio-tutorial/06-export-ldc-lut.md).

Choose **one** of the first three steps. With an [existing calibration file](#step-2-generate-from-an-existing-result), use step 2. With [explicit model parameters](#step-3-generate-from-typed-lens-values), use step 3. For step 1, prepare the photos and configuration from [single-camera calibration](../CALIBRATE_GUIDE.md). All three routes continue at step 4.

## Step 1: Generate the LUT while calibrating

Add the optional block to `calib_config.yml`:

```yaml
isaac_lut:
  enabled: true
  output_dir: isaac_lut
  texture_width: 0     # 0 means the calibrated image width
  texture_height: 0    # 0 means the calibrated image height
  overwrite: false
```

Then run the normal calibration command:

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet
=== charuco / kb: 58 images, 2592x1800 ===

board: charuco   model: kb   images: 58/58 detected
     n    mean  median     p95     max     rms
----------------------------------------------
  1954   0.371   0.287   0.946   3.735   0.506

training-fit verdict: PASS  median 0.287px, p95 0.946px <= 1.00/3.00px
Physical accuracy: NOT_EVALUATED (requires independent metric validation).

wrote results/camchain.yaml
wrote results/intrinsics.json
wrote results/lensinfo.dsl (657 B)
wrote results/lens.png
wrote Isaac LUT manifest results/isaac_lut/kb_2592x1800_1f973521c7ca_isaac_lut.json
```

</div>

For a one-off run, use flags instead. The optional `tail` command below needs a Unix shell; omit `| tail -1` to see all output. This run passes `--lut-texture-size 648 450`, a quarter of the 2592 x 1800 image in each dimension, so the textures are small.

The manifest records `nominal_resolution` 2592 x 1800 and `texture_resolution` 648 x 450.

<div class="termy">

```console
$ ds-msp-calibrate ./images --board charuco --rows 6 --cols 6 --square-size 0.1 --model kb --save-dir ./results --isaac-lut --lut-texture-size 648 450 --quiet | tail -1
wrote Isaac LUT manifest results/isaac_lut/kb_2592x1800_49a2687ea17a_isaac_lut.json
```

</div>

`--lut-texture-size WIDTH HEIGHT` is for a quick lower-resolution test. For final rendering, use a LUT at least as large as the render product; a smaller texture adds interpolation error.

## Step 2: Generate from an existing result

The exporter accepts these inputs:

- Kalibr and DS-MSP camchains.
- MC-Calib `calibrated_cameras_data.yml`.
- COLMAP `cameras.txt`.
- nerfstudio `transforms.json`.
- Model JSON or YAML.
- A previous DS-MSP LUT manifest.

List the cameras a file holds, then export one:

<div class="termy">

```console
$ ds-msp lut --path ./res/calibrated_cameras_data.yml --list-cameras
camera_0: radtan 1824x1376
camera_1: radtan 1824x1376
camera_2: radtan 1824x1376
camera_3: radtan 1824x1376
camera_4: radtan 1824x1376
$ ds-msp lut --path ./res/calibrated_cameras_data.yml --camera camera_3 --output-dir ./isaac_lut_cam3
camera:    radtan 1824x1376 (mccalib:camera_3 from res/calibrated_cameras_data.yml)
LUT size:  1824x1376
ray enter: isaac_lut_cam3/radtan_1824x1376_5fbd76b235e9_ray_enter_direction.exr
ray exit:  isaac_lut_cam3/radtan_1824x1376_5fbd76b235e9_ray_exit_position.exr
manifest:  isaac_lut_cam3/radtan_1824x1376_5fbd76b235e9_isaac_lut.json
USD camera:isaac_lut_cam3/radtan_1824x1376_5fbd76b235e9_camera.usda
max round-trip error: 4.329e-13 px
```

</div>

The sample **max round-trip error** is 4.329e-13 px. The exporter samples valid sensor pixels and checks `project(unproject(pixel))`; it refuses to write a bundle if that check exceeds `1e-5` px. This checks the model’s internal consistency, not the calibration or rendered image accuracy.

Camera selection works like this:

- Without `--camera`, every camera in the file is exported.
- `--camera` chooses one, and can be repeated.
- A rig result whose cameras have names lists them by name, and `--camera` accepts the name or the number. The sample above used MC-Calib folders, `Cam_001` to `Cam_005`, which keep the numbered entries.
- For several cameras with `--stem`, each file name gets the camera name appended.

A single camchain works the same way:

<div class="termy">

```console
$ ds-msp lut --path ./results/camchain.yaml --camera cam0
camera:    kb 2592x1800 (kalibr:cam0 from results/camchain.yaml)
LUT size:  2592x1800
ray enter: results/isaac_lut/kb_2592x1800_1f973521c7ca_ray_enter_direction.exr
ray exit:  results/isaac_lut/kb_2592x1800_1f973521c7ca_ray_exit_position.exr
manifest:  results/isaac_lut/kb_2592x1800_1f973521c7ca_isaac_lut.json
USD camera:results/isaac_lut/kb_2592x1800_1f973521c7ca_camera.usda
max round-trip error: 6.225e-13 px
```

</div>

To write LUTs and LDC meshes together for every camera of a rig result, see [Write files for every camera](export_ldc_mesh.md#write-files-for-every-camera). `ds-msp --lut ...` is an alias for `ds-msp lut ...`.

Older MC-Calib artifacts may not state their exact camera family. Supply it explicitly:

```bash
ds-msp --lut --path ./camera.yml --model ds --camera 0 --resolution 2592 1800
```

## Step 3: Generate from typed lens values

List the exact parameter order for every installed model:

<div class="termy">

```console
$ ds-msp lut --list-models
Available camera models (ordered --params):
  ds       fx fy cx cy xi alpha
  eucm     fx fy cx cy alpha beta
  kb       fx fy cx cy k1 k2 k3 k4
  radtan   fx fy cx cy k1 k2 p1 p2 k3
  ucm      fx fy cx cy alpha
```

</div>

Named parameters are the easiest to audit:

<div class="termy">

```console
$ ds-msp lut --model ds --resolution 2592 1800 --params fx=999.98 fy=999.17 cx=1271.98 cy=878.03 xi=0.18 alpha=0.62 --output-dir ./isaac_lut
camera:    ds 2592x1800 (explicit parameters)
LUT size:  2592x1800
ray enter: isaac_lut/ds_2592x1800_8c3390055a45_ray_enter_direction.exr
ray exit:  isaac_lut/ds_2592x1800_8c3390055a45_ray_exit_position.exr
manifest:  isaac_lut/ds_2592x1800_8c3390055a45_isaac_lut.json
USD camera:isaac_lut/ds_2592x1800_8c3390055a45_camera.usda
max round-trip error: 7.007e-13 px
```

</div>

Ordered values in the order printed by `--list-models` give the same files, with the same hash `8c3390055a45`:

```bash
ds-msp lut --model ds --resolution 2592 1800 --params 999.98 999.17 1271.98 878.03 0.18 0.62
```

`--param` is accepted as a singular alias for `--params`.

## Step 4: Load it in Isaac Sim

Put the manifest and both EXR texture files on the machine running Isaac Sim. A WebRTC client displays the remote application but does not make client files visible to the server.

The quickest no-code path is to add or reference the generated `*_camera.usda` in the stage, then position that Camera prim (the camera object in the scene).

For the Python route, DS-MSP must be importable in Isaac Sim’s Python environment. To assign a manifest to an existing camera from Isaac’s Script Editor, replace both paths below with your camera object and server-side manifest:

```python
import omni.usd
from ds_msp.isaac_sim.usd import apply_lut_manifest

stage = omni.usd.get_context().get_stage()
apply_lut_manifest(
    stage,
    "/World/Robot/Camera",
    "/absolute/server/path/ds_2592x1800_..._isaac_lut.json",
)
```

The validation script below comes from the [DS-MSP source checkout](../learn/README.md#setup-once). Put that checkout on the host running Isaac Sim and run the command from its root so `tools/verify_isaac_lut_in_kit.py` resolves. The validator must run inside Isaac Sim, not ordinary system Python.

## Step 5: Validate in your Isaac Sim build

LUT support depends on the RTX renderer and its version. Validate the files and rendered distortion in the Isaac Sim and Kit build you will use.

The validator loads each manifest in a directory, checks both textures, renders an asymmetric scene, and compares it with a pinhole camera. The following command uses Bash-style environment assignments and line continuations:

```bash
DS_MSP_ISAAC_LUT_MANIFEST_DIR=/absolute/server/path/to/luts \
DS_MSP_ISAAC_LUT_OUTPUT_DIR=./lut_report \
  isaacsim isaacsim.exp.full --no-window \
  --exec tools/verify_isaac_lut_in_kit.py
```

Inspect `report.json` and the PNG captures in the output directory. The project records passing results for the five supported models on Isaac Sim 6.0.1.0 / Kit 110.1.2; that result does not establish compatibility with every build or GPU.

A visible difference from the pinhole render confirms that the simulator applied the LUT. Measuring geometric error requires a separate check.

For geometric accuracy, render small emissive points along rays unprojected from known pixels, and compare their centroids with those pixels. The recorded experiment used Isaac Sim 6.0.1 / RTX 5090 and format v2, with these results for its tested lens parameters:

- KB, double-sphere, UCM, EUCM and RadTan LUT cameras matched to 0.05 to 0.08 px median (0.66 px worst point).
- Every point rendered out to 120 degrees off axis.
- A point within about 1 degree of a model's own validity limit (double sphere: 122 degrees) can be lost, because the ray-exit texture interpolates across the edge of the model's domain.

## What the output contains

A bundle is a group of files whose names include a hash of the export settings. EXR files hold floating-point texture values; USD files describe the scene camera. NDC means normalized image coordinates.

Each bundle contains:

- `*_ray_enter_direction.exr`: RGB float32, image NDC to RTX camera-local XYZ ray;
- `*_ray_exit_position.exr`: RGB float32, with RG holding ray-to-image NDC and B unused;
- `*_isaac_lut.json`: model parameters, dimensions, checksums, validation numbers, and the exact USD attribute names;
- `*_camera.usda`: a Camera prim with `OmniLensDistortionLutAPI` already authored.

For the 2592 x 1800 sample at full size, the two EXRs are about 45 MB and 34 MB. DS-MSP writes them with its own scanline OpenEXR writer, so no OpenEXR-enabled OpenCV build is required.

- Writer: `ds_msp.isaac_sim.exr`.
- Compression: ZIP.
- Verified against the reference OpenEXR library.

The calibration principal point is baked into both textures. Therefore the generated USD sets `opticalCenter` to half the nominal width and height, as NVIDIA requires, rather than applying `cx, cy` a second time.

Two conventions matter for geometric accuracy:

- **Pixel centres.** DS-MSP pixel coordinates are integers at pixel centres, so pixel `i` maps to NDC `(i + 0.5) / width`.
- **Field of view.** RTX discards every ray outside the camera's `fthetaMaxFov` cone, which defaults to 200 degrees. The exporter writes `fthetaMaxFov` to cover the widest valid ray of the model, so a lens seeing more than 100 degrees off axis keeps its outer field.

Manifests before format v2 had neither: renders were shifted by about (-0.5, -0.5) px and lost the field beyond 100 degrees. They are refused, so regenerate them with `--overwrite`.

Model parameters in an old manifest can still be rebaked:

```bash
ds-msp lut --path old_manifest.json
```

<span id="python-api"></span>

## Export from Python

In an application that already has a calibrated `camera_model`, call `export_lut` with its image width and height. To construct or load that object, follow [the first Python example](../learn/first-steps.md) or [load a camchain](read_write_kalibr.md).

```python
from ds_msp.isaac_sim import export_lut

bundle = export_lut(camera_model, 2592, 1800, "./isaac_lut")
print(bundle.manifest)
```

Generation checks `project(unproject(pixel))` at sampled valid sensor pixels and refuses to write a bundle when the maximum error exceeds `1e-5` pixels. Invalid input pixels use RTX's documented `(0, 0, +1)` ray sentinel; non-projectable directions in the exit map are placed off-screen rather than incorrectly mapped to pixel `(0, 0)`.

<span id="related"></span>

## Continue with device or browser export

- [Export a TI LDC mesh](export_ldc_mesh.md): the on-chip counterpart, written by the same `ds-msp export` command.
- [Studio export guide](../studio-tutorial/06-export-ldc-lut.md): the same files from the browser, with a preview.
