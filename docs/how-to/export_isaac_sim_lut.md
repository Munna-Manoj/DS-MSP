# Export a calibrated camera to Isaac Sim

Use this recipe when an Isaac Sim camera must reproduce the same projection as a
camera calibrated by DS-MSP. The exporter works through the common
`CameraModel.project`/`unproject` interface, so there is no model-specific renderer code.

## Generate the LUT during calibration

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
  1954   0.547   0.264   1.860  21.357   1.287

training-fit verdict: PASS  median 0.264px, p95 1.860px <= 1.00/3.00px
Physical accuracy: NOT_EVALUATED (requires independent metric validation).

wrote results/camchain.yaml
wrote results/intrinsics.json
wrote results/lensinfo.dsl (657 B)
wrote results/lens.png
wrote Isaac LUT manifest results/isaac_lut/kb_2592x1800_41ff25a6f52b_isaac_lut.json
```

</div>

For a one-off run, use flags instead. This run passes `--lut-texture-size 648 450`, a quarter of
the 2592x1800 image in each dimension, so the textures are small. The manifest records
`nominal_resolution` 2592x1800 and `texture_resolution` 648x450.

<div class="termy">

```console
$ ds-msp-calibrate ./images --board charuco --rows 6 --cols 6 --square-size 0.1 --model kb --save-dir ./results --isaac-lut --lut-texture-size 648 450 --quiet
=== charuco / kb: 58 images, 2592x1800 ===

board: charuco   model: kb   images: 58/58 detected
     n    mean  median     p95     max     rms
----------------------------------------------
  1954   0.547   0.264   1.860  21.357   1.287

training-fit verdict: PASS  median 0.264px, p95 1.860px <= 1.00/3.00px
Physical accuracy: NOT_EVALUATED (requires independent metric validation).

wrote ./results/camchain.yaml
wrote results/intrinsics.json
wrote results/lensinfo.dsl (657 B)
wrote ./results/lens.png
wrote Isaac LUT manifest results/isaac_lut/kb_2592x1800_6068e5b24d4b_isaac_lut.json
```

</div>

`--lut-texture-size WIDTH HEIGHT` is for a quick lower-resolution test. For final
rendering, use a LUT at least as large as the render product; a smaller texture adds
interpolation error.

## Generate from an existing artifact

Kalibr/DS-MSP camchains, MC-Calib `calibrated_cameras_data.yml`, COLMAP `cameras.txt`,
nerfstudio `transforms.json`, model JSON/YAML, and a previous DS-MSP LUT manifest are accepted.
Without `--camera`, every camera in the file is exported; `--camera` chooses one and can be
repeated:

<div class="termy">

```console
$ ds-msp lut --path ./results/camchain.yaml --camera cam0
camera:    kb 2592x1800 (kalibr:cam0 from results/camchain.yaml)
LUT size:  2592x1800
ray enter: results/isaac_lut/kb_2592x1800_41ff25a6f52b_ray_enter_direction.exr
ray exit:  results/isaac_lut/kb_2592x1800_41ff25a6f52b_ray_exit_position.exr
manifest:  results/isaac_lut/kb_2592x1800_41ff25a6f52b_isaac_lut.json
USD camera:results/isaac_lut/kb_2592x1800_41ff25a6f52b_camera.usda
max round-trip error: 6.650e-13 px
```

</div>

<div class="termy">

```console
$ ds-msp-lut --path ./Results/calibrated_cameras_data.yml --camera camera_3 --output-dir ./isaac_lut_cam3
camera:    kb 2592x1800 (mccalib:camera_3 from Results/calibrated_cameras_data.yml)
LUT size:  2592x1800
ray enter: isaac_lut_cam3/kb_2592x1800_e55dd1248450_ray_enter_direction.exr
ray exit:  isaac_lut_cam3/kb_2592x1800_e55dd1248450_ray_exit_position.exr
manifest:  isaac_lut_cam3/kb_2592x1800_e55dd1248450_isaac_lut.json
USD camera:isaac_lut_cam3/kb_2592x1800_e55dd1248450_camera.usda
max round-trip error: 1.201e-12 px
```

</div>

<div class="termy">

```console
$ ds-msp lut --path ./Results/calibrated_cameras_data.yml --list-cameras
camera_0: kb 2592x1800
camera_1: kb 2592x1800
$ ds-msp lut --path ./Results/calibrated_cameras_data.yml --list-cameras
camera_0: kb 2592x1800
camera_1: kb 2592x1800
camera_2: kb 2592x1800
camera_3: kb 2592x1800
camera_4: radtan 1920x1080
camera_5: radtan 1920x1080
camera_6: kb 640x480
camera_7: kb 640x480
```

</div>

For several cameras with `--stem`, each file name gets the camera name appended. To write LUTs
and LDC meshes together, for every camera of a rig result, see
[Write files for every camera](export_ldc_mesh.md#write-files-for-every-camera).

`ds-msp --lut ...` is an alias for `ds-msp lut ...`.

Older MC-Calib artifacts may not state their exact camera family. Supply it explicitly:

```bash
ds-msp --lut --path ./camera.yml --model ds --camera 0 --resolution 2592 1800
```

## Generate directly from parameters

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

Named parameters are easiest to audit:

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

Ordered values are also accepted in the order printed by `--list-models`:

<div class="termy">

```console
$ ds-msp lut --model ds --resolution 2592 1800 --params 999.98 999.17 1271.98 878.03 0.18 0.62 --output-dir ./isaac_lut_ordered
camera:    ds 2592x1800 (explicit parameters)
LUT size:  2592x1800
ray enter: isaac_lut_ordered/ds_2592x1800_8c3390055a45_ray_enter_direction.exr
ray exit:  isaac_lut_ordered/ds_2592x1800_8c3390055a45_ray_exit_position.exr
manifest:  isaac_lut_ordered/ds_2592x1800_8c3390055a45_isaac_lut.json
USD camera:isaac_lut_ordered/ds_2592x1800_8c3390055a45_camera.usda
max round-trip error: 7.007e-13 px
```

</div>

`--param` is accepted as a singular alias for `--params`.

The same commands support `radtan`, `kb`, `ucm`, `eucm`, and `ds`.

## What the output contains

Each content-addressed bundle contains:

- `*_ray_enter_direction.exr`: RGB float32, image NDC to RTX camera-local XYZ ray;
- `*_ray_exit_position.exr`: RGB float32, with RG holding ray-to-image NDC and B unused;
- `*_isaac_lut.json`: model parameters, dimensions, checksums, validation numbers, and the
  exact USD attribute names;
- `*_camera.usda`: a Camera prim with `OmniLensDistortionLutAPI` already authored.

DS-MSP writes the EXRs with its own scanline OpenEXR writer (`ds_msp.isaac_sim.exr`, ZIP
compressed, verified against the reference OpenEXR library), so no OpenEXR-enabled OpenCV
build is required.

The calibration principal point is baked into both textures. Therefore the generated USD
sets `opticalCenter` to half the nominal width/height, as NVIDIA requires, rather than
applying `cx,cy` a second time.

Two conventions matter for geometric accuracy:

- **Pixel centres.** DS-MSP pixel coordinates are integers at pixel centres, so pixel `i`
  maps to NDC `(i + 0.5) / width`.
- **Field of view.** RTX discards every ray outside the camera's `fthetaMaxFov` cone, which
  defaults to 200°. The exporter writes `fthetaMaxFov` to cover the widest valid ray of the
  model, so a lens seeing more than 100° off-axis keeps its outer field.

Manifests before format v2 had neither: renders were shifted by about (−0.5, −0.5) px and
lost the field beyond 100°. They are refused; regenerate them with `--overwrite`. Model
parameters in an old manifest can still be rebaked (`ds-msp lut --path old_manifest.json`).

## Load it in Isaac Sim

The quickest no-code path is to add/reference the generated `*_camera.usda` in the stage,
then position that Camera prim.

To assign a manifest to an existing camera from Isaac's Script Editor:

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

The manifest and EXRs must be on the machine running Isaac Sim. A WebRTC client displays
the remote application but does not make local client paths visible to the server.

## Validate in the target Isaac Sim build

LUT support is an RTX renderer capability, so validate both schema loading and rendered
distortion in the exact Isaac/Kit build used for an experiment. DS-MSP includes a bounded
headless validator that loads every manifest in a directory, checks both assets, renders an
asymmetric scene, and compares each result with a pinhole baseline:

```bash
DS_MSP_ISAAC_LUT_MANIFEST_DIR=/absolute/server/path/to/luts \
DS_MSP_ISAAC_LUT_OUTPUT_DIR=/tmp/ds_msp_lut_test \
  isaacsim isaacsim.exp.full --no-window \
  --exec tools/verify_isaac_lut_in_kit.py
```

Inspect `report.json` and the PNG captures in the output directory. Every model shipped
with DS-MSP has also passed this validator on Isaac Sim 6.0.1.0 / Kit 110.1.2.

That validator shows that the LUT loads and distorts the image. It does not measure where a
point lands. For geometric accuracy, render small emissive points along rays unprojected
from known pixels, and compare their centroids with those pixels. On Isaac Sim 6.0.1 /
RTX 5090 with format v2, KB, double-sphere, UCM, EUCM and RadTan LUT cameras matched to
0.05–0.08 px median (0.66 px worst point). Every point rendered out to 120° off-axis. A
point within about 1° of a model's own validity limit (double sphere: 122°) can be lost,
because the ray-exit texture interpolates across the edge of the model's domain.

## Python API

```python
from ds_msp.isaac_sim import export_lut

bundle = export_lut(camera_model, 2592, 1800, "./isaac_lut")
print(bundle.manifest)
```

Generation checks `project(unproject(pixel))` on the valid sensor domain and refuses to
write a bundle when the maximum error exceeds `1e-5` pixels. Invalid input pixels use RTX's
documented `(0, 0, +1)` ray sentinel; non-projectable directions in the exit map are placed
off-screen rather than incorrectly mapped to pixel `(0, 0)`.
