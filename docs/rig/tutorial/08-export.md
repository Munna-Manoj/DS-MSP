---
description: "Load a calibrated camera in Python and export TI LDC meshes or Isaac Sim lookup tables from rig results."
---

# 8. Export

Load a camera in Python and write meshes and look-up tables for hardware and simulators.

![The export preview in Studio: the corrected image from a TI LDC mesh](../../assets/studio/guide/export/08-preview-ldc.webp){ .shot }

The browser version is the [Studio export guide](../../studio-tutorial/06-export-ldc-lut.md).

You need the `out/` folder from [page 4](04-full-rig.md).

## Step 1: see what a run wrote

Every run writes the same set of files. The two to know are `calibrated_cameras_data.yml` (lenses and poses) and `calibration_report.json` (the report as data).

<div class="termy">

```console
$ ls out | head -7
calibrated_cameras_data.yml
calibrated_objects_data.yml
calibrated_objects_pose_data.yml
calibration_acceptance.json
calibration_manifest.json
calibration_report.json
calibration_report.txt
```

</div>

Seven more entries follow (four files and three folders), among them `report.html`, which opens in a browser. [Output files](../reference/output-files.md) lists them all.

## Step 2: load a camera in Python

`rig.load_camera` reads one camera from the YAML and returns a camera model that can project points. The index counts from 0, like the report. Save this as `load_camera.py`:

{* docs_src/rig/export/load_camera.py *}

<div class="termy">

```console
$ python load_camera.py out
RadTanModel(fx=1579.397, fy=2106.227, cx=910.621, cy=687.648, k1=0.00029, k2=0.00259, p1=0.00002, p2=-0.00016, k3=-0.01072)
[0.0, 0.0, 2.0] -> (910.62, 687.65) px  valid=True
[0.3, -0.2, 1.5] -> (1226.47, 406.83) px  valid=True
```

</div>

A point straight ahead (`[0, 0, 2]`) lands on the principal point (910.62, 687.65). `valid=True` means the point is inside the lens's valid region.

## Step 3: export meshes and look-up tables

Two config keys write per-camera files for other tools: `export_ldc` (a mesh for TI's lens-distortion-correction hardware) and `export_isaac_lut` (look-up tables for Isaac Sim). Run again with both set.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set save_path=out_export --set export_ldc=true --set export_isaac_lut=true --quiet > export.log
$ grep -o "LDC mesh camera_[0-9]: worst mesh error [0-9.]* px" export.log | head -3
LDC mesh camera_0: worst mesh error 0.088 px
LDC mesh camera_1: worst mesh error 0.088 px
LDC mesh camera_2: worst mesh error 0.095 px
$ ls out_export/ldc | head -4
camera_0_ldc.json
camera_0_ldc_mesh.bin
camera_1_ldc.json
camera_1_ldc_mesh.bin
```

</div>

The worst mesh error is the largest distance, in pixels, between the mesh and the calibrated lens. Over the five cameras it is at most 0.095 px.

What the export wrote:

- `out_export/isaac_lut/` holds, per camera, `camera_N_isaac_lut.json`, `camera_N_camera.usda` and two `.exr` ray tables.
- `out_export/exports.json` summarises both exports.

To use them, see [Export an LDC mesh](../../how-to/export_ldc_mesh.md) and [Export an Isaac Sim camera LUT](../../how-to/export_isaac_sim_lut.md).

## Next

The [Reference](../reference/cli.md) lists every key and file. To check or repeat a run, see [verify and replay a run](../reference/output-files.md#run-manifest-and-replay).
