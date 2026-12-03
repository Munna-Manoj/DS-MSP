# 8. Export

Use the calibration: load a camera in Python, and write meshes and look-up tables for hardware and simulators.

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

Six more files follow, among them `report.html`, which opens in any browser. The full list with contents is in [Output files](../reference/output-files.md).

## Step 2: load a camera in Python

`rig.load_camera` reads one camera from the YAML and returns a camera model you can project with. The index counts from 0, like the report. Save this as `load_camera.py`:

{* docs_src/rig/export/load_camera.py *}

<div class="termy">

```console
$ python load_camera.py out
RadTanModel(fx=1579.397, fy=2106.227, cx=910.621, cy=687.648, k1=0.00029, k2=0.00259, p1=0.00002, p2=-0.00016, k3=-0.01072)
[0.0, 0.0, 2.0] -> (910.62, 687.65) px  valid=True
[0.3, -0.2, 1.5] -> (1226.47, 406.83) px  valid=True
```

</div>

A point straight ahead (`[0, 0, 2]`) lands on the principal point (910.62, 687.65), as it should. `valid=True` means the point is inside the lens's valid region.

## Step 3: export meshes and look-up tables

Two config keys write per-camera files for other tools: `export_ldc` (a mesh for TI's lens-distortion-correction hardware) and `export_isaac_lut` (look-up tables for Isaac Sim). Run again with both on.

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

The worst mesh error is how far, in pixels, the mesh is from the calibrated lens: at most 0.095 px over the five cameras. `out_export/isaac_lut/` holds, per camera, `camera_N_isaac_lut.json`, `camera_N_camera.usda` and two `.exr` ray tables. `out_export/exports.json` summarises both exports. For using them, see [Export an LDC mesh](../../how-to/export_ldc_mesh.md) and [Export an Isaac Sim camera LUT](../../how-to/export_isaac_sim_lut.md).

## Recap

* A run writes a YAML with lenses and poses, a JSON/text report and an HTML report.
* `rig.load_camera(path, index)` gives a camera model; a point on the optical axis lands on the principal point.
* `export_ldc` and `export_isaac_lut` write per-camera files; the worst LDC mesh error is 0.095 px.

## Next

Look up exact keys and file contents in the [Reference](../reference/cli.md), or see how to [verify and replay a run](../reference/output-files.md#run-manifest-and-replay).
