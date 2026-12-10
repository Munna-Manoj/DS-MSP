---
description: "Export a calibrated camera from Studio as a TI LDC mesh or an Isaac Sim lens lookup table."
---

# Export a TI LDC mesh and an Isaac Sim LUT

Turn a calibrated camera into the files a TI Jacinto board and Isaac Sim load.

You need:

- A finished calibration, such as the one from [Calibrate one camera](02-one-camera.md).

The screenshots use that one-camera result, a 2592 x 1800 fisheye lens.

## Step 1: Open Export

Click **Export** in the top bar.

![The Export tab in the top bar](../assets/studio/guide/export/01-export-tab.webp){ .shot }

## Step 2: Choose A Studio result

![The A Studio result card](../assets/studio/guide/export/02-start-from-result.webp){ .shot }

## Step 3: Pick the result

Click the result <span class="mk">1</span> (**one_camera**, **1 camera · kb**). Check that Studio says **1 camera found in a mccalib file**, then click **Next: Cameras** <span class="mk">2</span>.

![The one_camera result chosen and the Next: Cameras button](../assets/studio/guide/export/03-pick-result.webp){ .shot }

## Step 4: Keep the camera ticked

Leave **camera_0** ticked <span class="mk">1</span> (**Fisheye · 2592 × 1800 px**) and click **Next: What to write** <span class="mk">2</span>.

![camera_0 ticked and the Next: What to write button](../assets/studio/guide/export/04-cameras.webp){ .shot }

## Step 5: Turn on both files

Turn on **TI LDC mesh** <span class="mk">1</span> and **Isaac Sim lens LUT** <span class="mk">2</span>. Studio measures the mesh with the default settings: **0.048 / 0.13** px, **Usable**.

Click **Next: Name and start**.

![Both switches on, the mesh measured Usable at 0.048 / 0.13 px](../assets/studio/guide/export/05-what-to-write.webp){ .shot }

## Step 6: Name it and start

Type a name <span class="mk">1</span> and click **Start the export** <span class="mk">2</span>.

![The name field and the Start the export button](../assets/studio/guide/export/06-name-and-start.webp){ .shot }

## Step 7: Read the result

Check that Studio says **The export finished**. The mesh is **Usable** <span class="mk">1</span>, typical error 0.047 px, worst 0.13 px. The LUT is **Written** <span class="mk">2</span>.

![The mesh marked Usable and the LUT marked Written](../assets/studio/guide/export/07-export-finished.webp){ .shot }

## Step 8: Look at the mesh

Under **See the exports**, **On the TI board (LDC)** shows the test room as the camera sees it (left) and after the mesh correction (right). Straight lines on the right mean the mesh corrects the lens.

![The test room before and after the mesh correction](../assets/studio/guide/export/08-preview-ldc.webp){ .shot }

## Step 9: Look at the LUT

Click **In Isaac Sim (LUT)**.

![The test room as Isaac Sim draws it from the LUT](../assets/studio/guide/export/09-preview-lut.webp){ .shot }

The files are in the folder you named, under the folder Studio saves results in:

- `ldc/camera_0_ldc_mesh.bin` and `ldc/camera_0_ldc.json`
- `isaac_lut/`: two EXR files, a manifest and a USD camera
- `exports.json`

## From the command line

One command writes both. Point `--input` at the result's `calibrated_cameras_data.yml`:

<div class="termy">

```console
$ ds-msp export --input one_camera/calibrated_cameras_data.yml --ldc --isaac-lut --output-dir exports
LDC mesh camera_0: worst mesh error 0.131 px -> exports/ldc/camera_0_ldc.json
Isaac LUT camera_0: /tmp/calibration/exports/isaac_lut/camera_0_isaac_lut.json
export summary: exports/exports.json
$ find exports | sort
exports
exports/exports.json
exports/isaac_lut
exports/isaac_lut/camera_0_camera.usda
exports/isaac_lut/camera_0_isaac_lut.json
exports/isaac_lut/camera_0_ray_enter_direction.exr
exports/isaac_lut/camera_0_ray_exit_position.exr
exports/ldc
exports/ldc/camera_0_ldc.json
exports/ldc/camera_0_ldc_mesh.bin
```

</div>

Only the mesh, with its measured error:

<div class="termy">

```console
$ ds-msp ldc --input one_camera/calibrated_cameras_data.yml --output-dir ldc
camera_0: kb 2592x1800 -> 2592x1800, mesh 163x114 nodes
  mesh error px: median 0.047, 99% 0.100, worst 0.131
  output that shows the scene: 84.3 %
  mesh:   ldc/camera_0_ldc_mesh.bin
  record: ldc/camera_0_ldc.json
$ ls ldc
camera_0_ldc.json
camera_0_ldc_mesh.bin
```

</div>

Only the Isaac Sim LUT:

<div class="termy">

```console
$ ds-msp lut --input one_camera/calibrated_cameras_data.yml --output-dir isaac_lut
camera:    kb 2592x1800 (mccalib:camera_0 from one_camera/calibrated_cameras_data.yml)
LUT size:  2592x1800
ray enter: /tmp/calibration/isaac_lut/kb_2592x1800_538ed95f589c_ray_enter_direction.exr
ray exit:  /tmp/calibration/isaac_lut/kb_2592x1800_538ed95f589c_ray_exit_position.exr
manifest:  /tmp/calibration/isaac_lut/kb_2592x1800_538ed95f589c_isaac_lut.json
USD camera:/tmp/calibration/isaac_lut/kb_2592x1800_538ed95f589c_camera.usda
max round-trip error: 6.092e-13 px
$ ls isaac_lut
kb_2592x1800_538ed95f589c_camera.usda
kb_2592x1800_538ed95f589c_isaac_lut.json
kb_2592x1800_538ed95f589c_ray_enter_direction.exr
kb_2592x1800_538ed95f589c_ray_exit_position.exr
```

</div>

## Use case

Use case: a camera is going onto a TI Jacinto board, or into Isaac Sim. Export both files from the one calibration. Here the mesh is Usable at a typical error of 0.047 px, worst 0.13 px.

## Recap

| Step | Click (or command) | You should see |
|---|---|---|
| 1 | **Export** | The three starting points |
| 2 | **A Studio result** | A list of results |
| 3 | The result, **Next: Cameras** | 1 camera found in a mccalib file |
| 4 | **Next: What to write** | camera_0, Fisheye, 2592 × 1800 px |
| 5 | **TI LDC mesh**, **Isaac Sim lens LUT** | Usable, 0.048 / 0.13 px |
| 6 | Name, **Start the export** | The job page |
| 7 | | The export finished, Usable, Written |
| 8 | **On the TI board (LDC)** | The test room, straight after correction |
| 9 | **In Isaac Sim (LUT)** | The test room from the LUT |
| terminal | `ds-msp export`, `ds-msp ldc`, `ds-msp lut` | `ldc/` and `isaac_lut/` files |

Next: [Write the lens picture](07-lens-picture.md).
