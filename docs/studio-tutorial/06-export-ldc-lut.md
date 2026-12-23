---
description: "Export a calibrated camera from Studio as a TI LDC mesh or an Isaac Sim lens lookup table."
---

# Export a TI LDC mesh and an Isaac Sim LUT

For TI Jacinto hardware, export a lens distortion correction (LDC) mesh to straighten camera images. For Isaac Sim, export a lookup table (LUT) so the simulator can render a scene through the calibrated lens.

[Start Studio](index.md#install-and-start-studio) with a [saved calibration](02-one-camera.md). The screenshots use a 2592 × 1800 fisheye camera.

## Step 1: Open Export

Click **Export** in the top bar.

![The Export tab in the top bar](../assets/studio/guide/export/01-export-tab.webp){ .shot }

## Step 2: Choose A Studio result

![The A Studio result card](../assets/studio/guide/export/02-start-from-result.webp){ .shot }

## Step 3: Pick the result

Click the result <span class="mk">1</span> (**one_camera**, **1 camera · kb**). Check that Studio says **1 camera found in a mccalib file**, then click **Next: Cameras** <span class="mk">2</span>.

![The one_camera result chosen and the Next: Cameras button](../assets/studio/guide/export/03-pick-result.webp){ .shot }

## Step 4: Keep the camera ticked

Leave **one_camera** ticked <span class="mk">1</span> (**Fisheye · 2592 × 1800 px**) and click **Next: What to write** <span class="mk">2</span>.

![one_camera ticked and the Next: What to write button](../assets/studio/guide/export/04-cameras.webp){ .shot }

<details class="field-guide" markdown="1">
<summary>How does the TI mesh fill an output pixel?</summary>

Choose an output column. The mesh stores source image positions at grid points. Between those points the hardware estimates a source position from neighboring entries. Compare that estimate with the position calculated directly from the lens model.

<div data-field="mesh"></div>

</details>

## Step 5: Turn on both files

Turn on **TI LDC mesh** <span class="mk">1</span> and **Isaac Sim lens LUT** <span class="mk">2</span>. The sample preview rates the mesh **Usable**. The two errors, **0.048 / 0.13** pixels, are the typical and worst differences between the mesh and the lens model at the sampled points. A close match tells you how well the mesh reproduces that model. The camera calibration needs its own accuracy check.

Click **Next: Name and start**.

![Both switches on, the mesh measured Usable at 0.048 / 0.13 px](../assets/studio/guide/export/05-what-to-write.webp){ .shot }

## Step 6: Name it and start

Type a name <span class="mk">1</span> and click **Start the export** <span class="mk">2</span>.

![The name field and the Start the export button](../assets/studio/guide/export/06-name-and-start.webp){ .shot }

## Step 7: Read the result

Check that Studio says **The export finished**. In this sample the mesh is **Usable** <span class="mk">1</span>, with typical error 0.047 px and worst error 0.13 px. The LUT is **Written** <span class="mk">2</span>. If your export reports a problem, inspect its reason before loading the device.

![The mesh marked Usable and the LUT marked Written](../assets/studio/guide/export/07-export-finished.webp){ .shot }

## Step 8: Look at the mesh

Under **See the exports**, **On the TI board (LDC)** shows the test room as the camera sees it (left) and after the mesh correction (right). Straight lines on the right are a useful visual check of the simulated correction. Confirm the result on your actual device and images before relying on it.

![The test room before and after the mesh correction](../assets/studio/guide/export/08-preview-ldc.webp){ .shot }

## Step 9: Look at the LUT

Click **In Isaac Sim (LUT)**.

![The test room as Isaac Sim draws it from the LUT](../assets/studio/guide/export/09-preview-lut.webp){ .shot }

Open the folder you named under Studio’s results directory. Check the export list before moving files to the device.

- `ldc/one_camera_ldc_mesh.bin`: the hardware mesh. The adjacent JSON file records its dimensions and settings.
- `isaac_lut/`: two floating-point image textures (EXR), a JSON settings file (manifest), and a scene camera (USD).
- `exports.json`: the list of exported files and any failures.

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

The optional listing commands (`find`, `sort`, and `ls`) use Unix tools; omit them if your shell does not provide them.

One command writes both. Point `--input` at the result's `calibrated_cameras_data.yml`:

<div class="termy">

```console
$ ds-msp export --input one_camera/calibrated_cameras_data.yml --ldc --isaac-lut --output-dir exports
LDC mesh one_camera: worst mesh error 0.131 px -> exports/ldc/one_camera_ldc.json
Isaac LUT one_camera: /tmp/calibration/exports/isaac_lut/one_camera_isaac_lut.json
export summary: exports/exports.json
$ find exports | sort
exports
exports/exports.json
exports/isaac_lut
exports/isaac_lut/one_camera_camera.usda
exports/isaac_lut/one_camera_isaac_lut.json
exports/isaac_lut/one_camera_ray_enter_direction.exr
exports/isaac_lut/one_camera_ray_exit_position.exr
exports/ldc
exports/ldc/one_camera_ldc_mesh.bin
exports/ldc/one_camera_ldc.json
```

</div>

Only the mesh, with its measured error:

<div class="termy">

```console
$ ds-msp ldc --input one_camera/calibrated_cameras_data.yml --output-dir ldc
one_camera: kb 2592x1800 -> 2592x1800, mesh 163x114 nodes
  mesh error px: median 0.047, 99% 0.100, worst 0.131
  output that shows the scene: 84.3 %
  mesh:   ldc/one_camera_ldc_mesh.bin
  record: ldc/one_camera_ldc.json
$ ls ldc
one_camera_ldc_mesh.bin
one_camera_ldc.json
```

</div>

Only the Isaac Sim LUT:

<div class="termy">

```console
$ ds-msp lut --input one_camera/calibrated_cameras_data.yml --output-dir isaac_lut
camera:    kb 2592x1800 (mccalib:one_camera from one_camera/calibrated_cameras_data.yml)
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

</details>

## Use the result

Load the files using [the TI board instructions](../how-to/export_ldc_mesh.md#use-a-mesh-on-the-board) or [the Isaac Sim instructions](../how-to/export_isaac_sim_lut.md#step-4-load-it-in-isaac-sim). These explain device prerequisites and how to verify the exported projection.

Next: [Write the lens picture](07-lens-picture.md).
