# Export a TI Jacinto LDC displacement mesh

Generate a displacement-mesh lookup table (LUT) that the on-chip
<abbr title="Lens Distortion Correction -- hardware that undistorts a fisheye frame from a stored per-pixel displacement mesh, instead of a CPU/GPU remap.">LDC</abbr>
engine on a TI Jacinto J7 / TDA4 <abbr title="System on Chip">SoC</abbr> can read.

The hardware then undistorts each fisheye frame for you.

This is a task recipe — no theory. If you want to undistort on the CPU/GPU instead of on the
SoC, see [Undistort a fisheye image](undistort_images.md).

**Prerequisites**

- `ds_msp` installed (`numpy` comes with it).
- A calibrated camera — **any** DS-MSP `CameraModel` (`DoubleSphereModel`, `UCMModel`,
  `EUCMModel`, `KannalaBrandtModel`, `RadTanModel`, the legacy
  `DoubleSphereCamera`, or a model you add later). The generator only calls `project()` and
  reads `K`, so every model that implements the contract works with no exporter changes.
  `width`/`height` on the model are **not** required by the mesh generator — it uses the
  `output_width`/`output_height` arguments you pass to `generate_mesh_and_intrinsics`. If you
  still need to calibrate, start from the [README usage](https://github.com/Munna-Manoj/DS-MSP#readme).
- The output of this recipe is a NumPy array. To write it as a file with a record of its
  settings and measured error, use `write_ldc_mesh` or `ds-msp ldc`; see
  [Write files for every camera](#write-files-for-every-camera). This page does not
  cover the board-side flashing toolchain.

## Generate the mesh in five lines

Build the camera, wrap it in `TI_LDC_MeshGenerator`, and ask for a mesh at the output
resolution you want on-chip. You get back the quantized mesh and the rectified intrinsics
`K_new` that describe the undistorted image the mesh produces.

{* docs_src/how_to/export_ldc_mesh/mesh_pipeline.py ln[10:30] hl[20:21,23:24,29:30] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.mesh_pipeline
# (excerpt -- this stage's prints; the full pipeline output is at the end of this page)
(69, 121, 2) int16
426.84
```

</div>

You now have everything the SoC needs: the displacement mesh and the matrix `K_new` that
defines the undistorted image it will output.

The grid is `(69, 121, 2)` because the generator samples one mesh node every
`2**downsample_factor = 16` output pixels, plus a one-node border, across the `1920x1080`
frame.

`generate_mesh_and_intrinsics(output_width, output_height, ...)` takes the *output*
(undistorted) resolution. It can differ from the sensor resolution — the dimensions on `cam`
describe the input fisheye, the arguments describe the on-chip output.

## What the dictionary contains

`generate_mesh_and_intrinsics` returns one dict. These are the keys and their shapes for the
call above.

| Key | Type / shape | What it is |
| :-- | :-- | :-- |
| `mesh_lut` | `(69, 121, 2)` `int16` | Q3 fixed-point `(h, v)` displacements, one node per `2**downsample_factor` output pixels. Write it with `write_ldc_mesh` for the board (see below). |
| `mesh_lut_float` | `(69, 121, 2)` `float64` | The same displacements before quantization (for verification on the host). |
| `K_new` | `(3, 3)` `float64` | Rectified pinhole intrinsics of the undistorted output image. |
| `valid_mask` | `(69, 121)` `bool` | `False` at nodes the model cannot project (outside its field of view); those nodes hold zero displacement and a warning is issued. |
| `config` | `dict` | The call parameters, the resulting `mesh_size`, the source `camera_model` (name + parameters, whatever the model), `n_invalid_nodes` and `q3_overflow` — a self-describing record to flash alongside the mesh. |

{* docs_src/how_to/export_ldc_mesh/mesh_pipeline.py ln[10:35] hl[33:35] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.mesh_pipeline
# (excerpt -- this stage's prints)
['mesh_lut', 'mesh_lut_float', 'K_new', 'valid_mask', 'config']
(69, 121, 2)
4
```

</div>

## Read the Q3 fixed-point format

Each mesh node holds two `int16` values — the horizontal and vertical displacement — in
<abbr title="Q3 fixed point: a real value stored as an integer equal to the value times 2^3 (8), rounded; the hardware divides by 8 to recover it.">Q3</abbr>
fixed point.

The LDC hardware reads these integers and divides by `8` internally.

To recover a node's displacement in pixels, divide by `8`. Read a displacement this way: to
fill output pixel `p`, sample the input fisheye at `p + delta`. Displacements grow toward the
corners.

{* docs_src/how_to/export_ldc_mesh/mesh_pipeline.py ln[10:43] hl[39:41,43] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.mesh_pipeline
# (excerpt -- this stage's prints)
[ -87 -156]
[-10.875 -19.5  ]
-3046 2873
```

</div>

The integer range of this mesh runs from `-3046` to `2873` Q3 units — roughly `-381 px` to
`+359 px`.

A much wider FOV produces larger displacements, which can push Q3 values past the `int16`
range (`-32768..32767`, i.e. about `±4096 px`). The generator clips such values instead of
letting them wrap, issues a warning, and sets `config["q3_overflow"] = True`. A clipped mesh
is wrong at the periphery — raise `balance` to crop it before flashing.

**Do not write `mesh_lut` to a file yourself.** The board reads a different layout from the array: `(v, h)` per node, each row padded to a
multiple of 16 nodes. `ds_msp.ldc.write_ldc_mesh(res, folder, stem, input_size=(w, h))` writes
that file. Its record lists every `tiovxldc` setting to load it with, including the table size
(the output rounded up to whole cells) and the output block size that keeps the board's LDC
within its memory. See
[Use a mesh on the board](#use-a-mesh-on-the-board).

## Trade mesh size against accuracy with `downsample_factor`

`downsample_factor` is the power-of-two spacing between mesh nodes: the generator samples one
node every `2**downsample_factor` output pixels.

- A smaller factor stores more nodes — a denser, more accurate mesh.
- A larger factor stores fewer — a smaller LUT the hardware bilinearly interpolates between.

| `downsample_factor` | Node spacing | Mesh shape (for `1920x1080`) | Nodes |
| :-- | :-- | :-- | :-- |
| `3` | 8 px | `(136, 241, 2)` | denser, larger LUT |
| `4` | 16 px | `(69, 121, 2)` | balanced (the default) |
| `5` | 32 px | `(35, 61, 2)` | coarser, smaller LUT |

{* docs_src/how_to/export_ldc_mesh/mesh_pipeline.py ln[10:48] hl[46:48] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.mesh_pipeline
# (excerpt -- this stage's prints)
3 8 (136, 241, 2)
4 16 (69, 121, 2)
5 32 (35, 61, 2)
```

</div>

`balance` is the same field-of-view knob as in CPU undistortion:

- `balance=0.0` keeps the widest scene, with black corners.
- `balance=1.0` crops in until the borders are gone.

It sets `K_new` — at `balance=0.5` here, `fx_new = 426.84 px`. See
[Undistort a fisheye image](undistort_images.md) for how `balance` trades FOV against borders.

## Undistort keypoints with the closed form, not the mesh

Use the mesh for the **picture**. Undistort **keypoints** with the closed form at the same
`K_new` — that is, the same `balance`: `Undistorter(cam, w, h).undistort_points(pts, K_new)`
from `ds_msp.ops.undistort` for any model, or `cam.undistort_points(pts, K_new)` on the
legacy `DoubleSphereCamera` shown here.

The mesh's point-inverse is exact at the center and diverges toward the periphery. Sharing
`K_new` keeps the image pipeline and the keypoint pipeline on the same rectified frame.

{* docs_src/how_to/export_ldc_mesh/mesh_pipeline.py ln[10:57] hl[52:57] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.mesh_pipeline
(69, 121, 2) int16
426.84
['mesh_lut', 'mesh_lut_float', 'K_new', 'valid_mask', 'config']
(69, 121, 2)
4
[ -87 -156]
[-10.875 -19.5  ]
-3046 2873
3 8 (136, 241, 2)
4 16 (69, 121, 2)
5 32 (35, 61, 2)
[[ 967.68  555.05]
 [1427.98  832.03]
 [ 657.04  350.07]]
[ True  True  True]
```

</div>

That last block is the full pipeline output — the same command as every stage above, run once,
start to finish.

### Why share `K_new`

Measured against the closed-form result over keypoints spread across the frame:

- the mesh point-inverse agrees to a **median of ~0.08 px**,
- and to **~0.05 px in the central region** (radius `< 300 px`).

It diverges sharply toward the periphery. Out at the corners (here, roughly `r > 600 px` from
the principal point) the disagreement reached **~80 px** in this configuration.

So use the mesh to render the image, and the closed form for any coordinate you need
precisely: PnP, feature tracks, reprojection. Both must use the same `K_new`.

Do not undistort keypoints by inverting the displacement mesh. It is accurate only near the
center. The closed form is exact everywhere a ray is recoverable, and its second return value
flags points that are not.

## The same recipe for any camera model

Nothing above is specific to Double Sphere. `TI_LDC_MeshGenerator` calls only the
`CameraModel` contract — `project()` for each node's distorted source location and `K` for
the focal that seeds `K_new` — so a Kannala-Brandt fisheye, an EUCM camera, or a
model added to DS-MSP next year all export through the same code path. `K_new` is the same
matrix `Undistorter` builds for that model and `balance`, so the mesh and the software
undistorter always share one rectified frame.

{* docs_src/how_to/export_ldc_mesh/any_model.py hl[18:20,29] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.any_model
kb (31, 41, 2) int16 True
192.3 kb
[[320.0, 240.0], [441.83, 179.28]] [True, True]
eucm (31, 41, 2) int16 True
144.0 eucm
[[320.0, 240.0], [462.44, 168.78]] [True, True]
```

</div>

`config["camera_model"]` records the model's name and parameters whatever the model is, so
the flashed record stays self-describing. Two situations are reported rather than silently
absorbed: a node whose pinhole ray the model cannot project (a very wide `K_new` for a
narrow-FOV model) is marked `False` in `valid_mask`, holds zero displacement, and triggers a
warning; a displacement beyond the `int16` Q3 range is clipped and flagged in
`config["q3_overflow"]`. In both cases raise `balance`.

## Troubleshooting: a camera method raises about image dimensions

`width`/`height` on the legacy `DoubleSphereCamera` are **not** used by `TI_LDC_MeshGenerator`
— the mesh is sized from the explicit `output_width`/`output_height` arguments. The camera's
own image-level helpers do need them: `cam.compute_K_new()` and `cam.get_undistortion_maps()`
both raise `ValueError` without them.

{* docs_src/how_to/export_ldc_mesh/troubleshooting.py hl[15,23:26,29:31] *}

<div class="termy">

```console
$ python3 -m docs_src.how_to.export_ldc_mesh.troubleshooting
(69, 121, 2)
ValueError: compute_K_new requires image dimensions; construct with width=... and height=... (only needed for image-level ops).
426.84
```

</div>

## Try it yourself

Re-run the generator with `downsample_factor=5`. Before you run it, predict two things: will
the mesh shape have more or fewer nodes than `(69, 121, 2)`, and will `K_new` change?

Run it, then open the answer.

The node count drops to `(35, 61, 2)` — a coarser grid stores fewer nodes. `K_new` is
unchanged: it depends on `balance`, not on the node spacing. So you can shrink the LUT without
re-deriving the rectified frame your keypoint pipeline shares.

## Write files for every camera

`ds-msp export` writes an LDC mesh and an Isaac Sim lens LUT for every camera of a calibration
result. The [Studio Export page](../studio-tutorial/05-after-calibration.md) and a calibration with
the files turned on write the same ones. The folder looks like this:

| Path | Holds |
|---|---|
| `ldc/<camera>_ldc_mesh.bin` | The mesh |
| `ldc/<camera>_ldc.json` | Its record: sizes, settings, the camera, the measured error, a checksum |
| `isaac_lut/<camera>_*` | Two EXR textures, a manifest and a USD camera |
| `exports.json` | Each camera's files, its measured error, or why it could not be written |

### While calibrating

In Studio, step 5 of a new calibration (More settings) has **Files for a device or a simulator**.
In `calib_param.yml`:

```yaml
export_ldc: "true"
ldc_downsample_factor: 4          # a grid point every 2^4 = 16 output pixels
ldc_balance: 0.5                  # 0 keeps all of the view, 1 crops the edges
# ldc_output_size: [ 1280, 720 ]  # corrected image size; leave out for each camera's own
export_isaac_lut: "true"
# isaac_lut_texture_size: [ 1024, 768 ]
```

For one camera with `ds-msp-calibrate`:add `--ldc`, `--isaac-lut`, or both. The same
settings are also available as the `ldc:` and `isaac_lut:` blocks of `calib_config.yml`.

A camera whose files cannot be written is named in `exports.json`, with the reason. The
calibration itself is still saved.

### From camera values you already have

```bash
ds-msp export --input results/calibrated_cameras_data.yml --ldc --isaac-lut --output-dir exports
```

Without `--camera`, every camera in the file is exported. Use `--camera camera_2` (repeatable)
to choose cameras. For one camera from typed values, give `--model`, `--params` and
`--resolution` instead of `--input`:

```bash
ds-msp export --model ds --params fx=380 fy=380 cx=639.5 cy=399.5 xi=-0.2 alpha=0.6 \
  --resolution 1280 800 --ldc --isaac-lut --lut-texture-size 320 200 --output-dir exports
```

```text
LDC mesh cam0: worst mesh error 0.303 px -> exports/ldc/cam0_ldc.json
Isaac LUT cam0: /abs/path/exports/isaac_lut/cam0_isaac_lut.json
export summary: exports/exports.json
```

`ds-msp ldc` and `ds-msp lut` write one kind of file each, with the same camera choices.
`ds-msp ldc --input FILE --list-cameras` lists what a file holds.

## Read the LDC error

The error is how far the stored mesh sends a corrected pixel from where the lens values say it
belongs, in pixels of the camera image. It covers the grid spacing and the rounding to eighths of
a pixel that the file format uses. The page shows the typical (median) and the worst value.

**Shows the scene** is the share of the corrected image whose source lies on the sensor. The
rest is black.

A mesh is marked **Do not use** when some shifts were too large for the file (`q3_overflow` in
the record). Those shifts were cut off, so the edges are corrected wrongly.

Measured on the 184 calibrated cameras of the seven MC-Calib sequences and six rendered
25-camera rigs:

| How much of the view to keep | Grid every | Cameras cut off | Typical error px | Worst camera's worst px |
|---|---|---|---|---|
| 0 (all) | 16 px | 59 of 184, all standard lenses | 0.065 | 15.9 (not cut off) |
| 0.5 (usual) | 8 px | 0 | 0.033 | 0.83 |
| 0.5 (usual) | 16 px | 0 | 0.051 | 3.10 |
| 0.5 (usual) | 32 px | 0 | 0.145 | 11.3 |
| 1 (crop) | 16 px | 0 | 0.044 | 0.33 |

The worst values come from standard (RadTan) lenses at the edge of the image. On the fisheye
types (DS, EUCM, KB, UCM) the worst error at the usual settings was 0.29 px.

## Use a mesh on the board

The mesh file is the table TI's LDC module reads, so the `tiovxldc` GStreamer element loads it
directly. Its record lists every setting to load it with, under `tiovxldc`:

```json
"tiovxldc": {"lut-file": "camera_0_ldc_mesh.bin", "ldc-ds-factor": 4,
             "ldc-table-width": 960, "ldc-table-height": 544,
             "out-block-width": 64, "out-block-height": 64, "pixel-pad": 1}
```

Pass all of them to the element, and give it the output size the mesh was made for:

```bash
gst-launch-1.0 filesrc location=in.nv12 blocksize=777600 \
  ! rawvideoparse width=960 height=540 format=nv12 framerate=1/1 \
  ! tiovxldc lut-file=camera_0_ldc_mesh.bin ldc-ds-factor=4 \
      ldc-table-width=960 ldc-table-height=544 \
      out-block-width=64 out-block-height=64 pixel-pad=1 \
      sensor-name=SENSOR_SONY_IMX390_UB953_D3 \
  ! video/x-raw,format=NV12,width=960,height=540 ! filesink location=out.nv12
```

`sensor-name` is required by the element but is not used with `lut-file`.

DS-MSP sets these for each mesh, so any output size works. Three limits of the board decide them.

- **The table can be larger than the output.** It is the output size rounded up to whole mesh
  cells: 544 rows for a 540-row output at 16 px nodes. Below its last row of nodes, the board
  uses zero displacement.
- **Each block's input must fit the LDC's memory.** The LDC corrects the image in output blocks.
  Where a lens stretches the image, a 64 x 64 block can read too many input pixels; the board
  then writes that block wrong, with no error.
- **DS-MSP picks the largest block that fits**, with a 16 % margin below the limit measured on
  the board.
- **The block width must divide the output row.** Rows start every output width rounded up to
  16 bytes, and the LDC writes whole blocks, so a wider block spills into the next row. A
  944-wide output gets 16-wide blocks.
- **A folded mesh is reported.** A RadTan model fitted to the middle of a fisheye and used
  beyond it is not one-to-one there. The corrected image repeats or scrambles the picture, the
  export warns, and Studio marks the mesh "Check this".

## Read the LDC error

The error is how far the stored mesh sends a corrected pixel from where the lens values say it
belongs, in pixels of the camera image. It covers the grid spacing and the rounding to eighths of
a pixel that the file format uses. The page shows the typical (median) and the worst value.

**Shows the scene** is the share of the corrected image whose source lies on the sensor. The
rest is black.

A mesh is marked **Do not use** when some shifts were too large for the file (`q3_overflow` in
the record). Those shifts were cut off, so the edges are corrected wrongly.

Measured on the 184 calibrated cameras of the seven MC-Calib sequences and six rendered
25-camera rigs:

| How much of the view to keep | Grid every | Cameras cut off | Typical error px | Worst camera's worst px |
|---|---|---|---|---|
| 0 (all) | 16 px | 59 of 184, all standard lenses | 0.065 | 15.9 (not cut off) |
| 0.5 (usual) | 8 px | 0 | 0.033 | 0.83 |
| 0.5 (usual) | 16 px | 0 | 0.051 | 3.10 |
| 0.5 (usual) | 32 px | 0 | 0.145 | 11.3 |
| 1 (crop) | 16 px | 0 | 0.044 | 0.33 |

The worst values come from standard (RadTan) lenses at the edge of the image. On the fisheye
types (DS, EUCM, KB, UCM) the worst error at the usual settings was 0.29 px.

## Use a mesh on the board

The mesh file is the table TI's LDC module reads, so the `tiovxldc` GStreamer element loads it
directly. Its record lists every setting to load it with, under `tiovxldc`:

```json
"tiovxldc": {"lut-file": "camera_0_ldc_mesh.bin", "ldc-ds-factor": 4,
             "ldc-table-width": 960, "ldc-table-height": 544,
             "out-block-width": 64, "out-block-height": 64, "pixel-pad": 1}
```

Pass all of them to the element, and give it the output size the mesh was made for:

```bash
gst-launch-1.0 filesrc location=in.nv12 blocksize=777600 \
  ! rawvideoparse width=960 height=540 format=nv12 framerate=1/1 \
  ! tiovxldc lut-file=camera_0_ldc_mesh.bin ldc-ds-factor=4 \
      ldc-table-width=960 ldc-table-height=544 \
      out-block-width=64 out-block-height=64 pixel-pad=1 \
      sensor-name=SENSOR_SONY_IMX390_UB953_D3 \
  ! video/x-raw,format=NV12,width=960,height=540 ! filesink location=out.nv12
```

`sensor-name` is required by the element but is not used with `lut-file`.

DS-MSP sets these for each mesh, so any output size works. Three limits of the board decide them.

- **The table can be larger than the output.** It is the output size rounded up to whole mesh
  cells: 544 rows for a 540-row output at 16 px nodes. Below its last row of nodes, the board
  uses zero displacement.
- **Each block's input must fit the LDC's memory.** The LDC corrects the image in output blocks.
  Where a lens stretches the image, a 64 x 64 block can read too many input pixels; the board
  then writes that block wrong, with no error.
- **DS-MSP picks the largest block that fits**, with a 16 % margin below the limit measured on
  the board.
- **The block width must divide the output row.** Rows start every output width rounded up to
  16 bytes, and the LDC writes whole blocks, so a wider block spills into the next row. A
  944-wide output gets 16-wide blocks.
- **A folded mesh is reported.** A RadTan model fitted to the middle of a fisheye and used
  beyond it is not one-to-one there. The corrected image repeats or scrambles the picture, the
  export warns, and Studio marks the mesh "Check this".

### What was checked on a board

The board was a TI TDA4VM SK (Linux 6.12.17-ti, Arago 2025.01). Two lenses were used, both
halved to 960 pixels wide: a KB fisheye from a rendered 25-camera rig, and a Double Sphere
fisheye from a rendered robot head.

Each lens was converted into the other camera types with `ds_msp.adapt.convert` (RadTan fitted
over the central 120°), so every type corrects the same photo.

The board corrected the photo through each mesh, loaded with its record's settings. Its output
was compared over the whole image with DS-MSP's model of the same correction:

| Meshes | Board against DS-MSP's model |
|---|---|
| KB, DS, EUCM, UCM and RadTan, 960 x 768 and 960 x 540 | median difference 0 grey levels, PSNR 44.0 to 56.4 dB, no pixel off by more than 30 grey levels, shifts at most 0.46 px |
| Output sizes 952 x 760, 952 x 540, 944 x 540, 936 x 748, 928 x 768, 912 x 768, 1216 x 1024 | PSNR 44.1 to 56.4 dB, no pixel off by more than 30 grey levels, bottom rows and right columns included |
| Node spacing 4, 8 and 16 px | PSNR 53.0 to 53.4 dB |

Before these changes, on the same board:

- **540-row output:** the bottom 11 rows were off by 13 to 33 grey levels on average.
- **944, 936, 928 and 912 wide:** 0.7 to 2.0 % of pixels were off by more than 30 grey levels
  near the left edge.
- **The DS mesh of the KB lens at 960 x 768:** two 64 x 64 blocks in the middle needed more
  input than the LDC holds, and came out wrong (PSNR 33.6 dB).

The block limit was measured with meshes that magnify the input evenly. Input boxes of up to
19,505 pixels per block came out right, and from 19,667 pixels wrong.

The shape of the box did not matter: 258 x 76 was right, 140 x 140 wrong. DS-MSP keeps each
block within 16,384 pixels.

For output widths that are not a multiple of 16: The board starts each output row at a multiple of 16 bytes, and `filesink` writes the rows as they are. A 952-wide output file has rows 960 bytes apart: read it with that stride.

## Check a mesh by correcting real photos

The error above compares the mesh with the lens values directly. As a second check, board photos
from the same 13 captures were corrected through each mesh, as the board would, and through the
exact lens values. The corners were then found again in both images.

- **The two sets of corners agreed.** In each capture, the camera with the largest difference
  had a median of 0.03 to 0.14 px on the MC-Calib sequences, and 0.12 to 0.13 px on the
  rendered rigs.
- **Single corners differed by up to 11 px.** This happened at the steep edge of 190° lenses,
  where the corner finder settled differently in the two images. The mesh error measured
  directly for those cameras is at most 0.21 px.
- **No half-pixel offset.** Corners found in the exact correction lay a median of 0.05 to
  0.10 px from where the lens values put them. A half-pixel offset between the mesh and the
  lens values would show here as about 0.5 px.

## Related

- **Undistort on the CPU/GPU instead** —
  [Undistort a fisheye image](undistort_images.md): the software path with the same `balance`
  knob, for hosts without an LDC engine.
- **Reproduce the same camera in Isaac Sim** —
  [Export an Isaac Sim camera LUT](export_isaac_sim_lut.md): the renderer-side counterpart,
  also generated from any `CameraModel`.
- **The code used here** — source on GitHub:
  [`ds_msp/ldc.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/ldc.py)
  (`TI_LDC_MeshGenerator.generate_mesh_and_intrinsics`),
  [`ds_msp/ops/undistort.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/ops/undistort.py)
  (`Undistorter.undistort_points`, any model) and
  [`ds_msp/model.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/model.py)
  (`DoubleSphereCamera.undistort_points`, legacy class).
- **Other recipes** — back to the [How-to guides](README.md).
