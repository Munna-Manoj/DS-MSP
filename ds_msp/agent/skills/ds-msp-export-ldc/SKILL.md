---
name: ds-msp-export-ldc
description: Export a TI Jacinto LDC (lens distortion correction) displacement mesh from a calibrated DS-MSP camera, with its measured mesh error, using ds-msp ldc or ds-msp export. Use when the user needs an LDC mesh for a TI board.
---

# Export a TI LDC mesh

## Inputs from the user

- A finished calibration: `calibrated_cameras_data.yml` from a result folder. A Kalibr camchain,
  COLMAP `cameras.txt`, nerfstudio `transforms.json` or a DS-MSP model JSON also work.
  Or typed lens values (see below).
- Optional: corrected output size, `--balance` (0 keeps the widest view, 1 crops tightest, default 0.5).

## With the DS-MSP tools

`export` with `source` (a result folder or `calibrated_cameras_data.yml`), a new `output`
folder and `ldc: true` (optional `ldc_balance`, `ldc_output_size`, `cameras`) runs
`ds-msp export --ldc` and returns the files written and the printed mesh error.

## Steps

List the cameras, then write the mesh:

```console
$ ds-msp ldc --input out_one/calibrated_cameras_data.yml --list-cameras
camera_0: kb 2592x1800
$ ds-msp ldc --input out_one/calibrated_cameras_data.yml --output-dir ldc
camera_0: kb 2592x1800 -> 2592x1800, mesh 163x114 nodes
  mesh error px: median 0.047, 99% 0.100, worst 0.131
  output that shows the scene: 84.3 %
  mesh:   ldc/camera_0_ldc_mesh.bin
  record: ldc/camera_0_ldc.json
```

The sample result comes from a folder named `Cam_001`, so its camera is `camera_0`. A result whose
cameras have other names lists and writes them by name (`left_far: radtan 1824x1376`,
`ldc/left_far_ldc_mesh.bin`), and `--camera` takes the name or the number.

`mesh error px` is the measured distance between the mesh and the calibrated lens. The mesh
`camera_0_ldc_mesh.bin` is 80,256 bytes here. The record `camera_0_ldc.json` has `accuracy`
(`median_px`, `p99_px`, `max_px`, `in_view_fraction`), `K_new` (the corrected camera matrix),
`mesh_width`, `mesh_height`, `downsample_factor`, `q3_overflow`, `n_invalid_nodes`, `board_check`, `layout`
(the exact binary layout: one 32-bit word per node, two int16 values, Q3 fixed point).

Options, measured: `--output-size 1920 1080 --balance 1 --downsample-factor 3` gave a 241 x 136
node mesh, worst error 0.088 px and 100.0 % of the output showing the scene.

LDC and the Isaac Sim LUT together (a new folder; an existing one needs `--overwrite`):

```console
$ ds-msp export --input out_one/calibrated_cameras_data.yml --ldc --isaac-lut --output-dir exports
LDC mesh camera_0: worst mesh error 0.131 px -> exports/ldc/camera_0_ldc.json
Isaac LUT camera_0: exports/isaac_lut/camera_0_isaac_lut.json
export summary: exports/exports.json
```

From typed lens values, with no file (order from `ds-msp ldc --list-models`):

```console
$ ds-msp export --model kb --params 995.4 995.4 1276.4 875.2 0.24 -0.028 -0.089 0.028 --resolution 2592 1800 --ldc --output-dir exports_typed
LDC mesh cam0: worst mesh error 0.137 px -> exports_typed/ldc/cam0_ldc.json
```

During calibration: `ds-msp-calibrate ... --ldc`, or `export_ldc: true` in the rig config
(`--set export_ldc=true`), writes `ldc/` in the result folder.

## Check success

- Exit code 0, `mesh error px` worst value is what you accept (measured here 0.088 to 0.137 px).
- `q3_overflow` is `false` and `n_invalid_nodes` is `0` in the record.
- The board needs an output that shows the scene: read `output that shows the scene` (here 84.3 %
  at balance 0.5 and full size; 100.0 % with `--output-size 1920 1080 --balance 1`).
- On the board, a test image shows straight lines after correction (Studio shows this in
  Export, "On the TI board"). Guide: `https://munna-manoj.github.io/DS-MSP/studio-tutorial/06-export-ldc-lut/`, how-to:
  `https://munna-manoj.github.io/DS-MSP/how-to/export_ldc_mesh/`.

## Common errors

- `ds-msp ldc: error: ... already exists; choose another folder or name, or allow overwrite` (exit 2):
  add `--overwrite` or use a new `--output-dir`.
- `ds-msp export: error: exports already holds an export; choose another folder or add --overwrite` (exit 2).
- With `--params`: `--model` and `--resolution` are both required.
- Several cameras in the file: name one with `--camera left_far` or `--camera camera_2` (repeatable),
  or `--camera all`.
