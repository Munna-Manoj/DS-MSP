---
description: "Load a calibrated camera in Python and export TI LDC meshes or Isaac Sim lookup tables from rig results."
---

<span id="8-export"></span>

# 8. Use and export the calibrated cameras

Load the lens fitted to Cam_002 and project two points to check the result. Then export an image correction mesh for TI hardware and a lens lookup table for Isaac Sim.

![The export preview in Studio: the corrected image from a TI LDC mesh](../../assets/studio/guide/export/08-preview-ldc.webp){ .shot }

The browser version is the [Studio export guide](../../studio-tutorial/06-export-ldc-lut.md).

Use the results from [Calibrate all five cameras](04-full-rig.md). Check the [calibration decision](05-read-report.md) before using a camera in another application.

## Step 1: see what a run wrote

For a completed run, start with `calibrated_cameras_data.yml` (lenses and poses) and `calibration_report.json` (the report as data).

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

The recorded sample folder also contains `report.html`, which opens in a browser. Optional exports add files and folders according to the run’s settings. [Output files](../reference/output-files.md) lists them all.

## Step 2: load a camera in Python

`rig.load_camera` reads one camera from the YAML and returns a camera model that can project points. It takes the camera's number, counted from 0 in folder order: `1` is `Cam_002`. Save this as `load_camera.py`:

{* docs_src/rig/export/load_camera.py *}

<div class="termy">

```console
$ python load_camera.py out
RadTanModel(fx=1579.397, fy=2106.227, cx=910.621, cy=687.648, k1=0.00029, k2=0.00259, p1=0.00002, p2=-0.00016, k3=-0.01072)
[0.0, 0.0, 2.0] -> (910.62, 687.65) px  valid=True
[0.3, -0.2, 1.5] -> (1226.47, 406.83) px  valid=True
```

</div>

The first point lies on the optical axis. It projects to the principal point at column 910.62 and row 687.65. The second point lies to the right and above, so its column increases and its row decreases.

A valid projection lies within the lens model’s mathematical domain. Also check the pixel against the image width and height before reading it.

## Step 3: export meshes and look-up tables

The next command enables both exports and writes to a new folder. Each camera gets its own mesh for TI lens distortion correction (LDC) and its own lookup tables for Isaac Sim.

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

The worst mesh error is the largest measured image-coordinate difference between the mesh approximation and the calibrated model over the exporter’s tested samples. In this recorded five-camera run it is at most 0.095 px. This checks the export approximation, not the physical accuracy of the camera calibration.

What the export wrote:

- `out_export/isaac_lut/` holds, per camera, `camera_N_isaac_lut.json`, `camera_N_camera.usda` and two `.exr` ray tables.
- `out_export/exports.json` summarises both exports.

Folders named in the MC-Calib pattern, `Cam_001` to `Cam_005` here, keep the numbered file names `camera_0` to `camera_4`. When the folders have other names, or `camera_names` is set, each file is named after its camera, such as `front_left_ldc.json`.

To use them, see [Export an LDC mesh](../../how-to/export_ldc_mesh.md) and [Export an Isaac Sim camera LUT](../../how-to/export_isaac_sim_lut.md).

<span id="next"></span>

## Look up export settings and saved files

Look up [configuration keys](../reference/config-keys.md), [command options](../reference/cli.md) or [how to verify and replay a run](../reference/output-files.md#run-manifest-and-replay).
