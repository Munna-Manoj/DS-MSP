---
description: Choose a browser or terminal calibration workflow, prepare your images, inspect the result, and export it for use elsewhere.
---

# Calibrate cameras

A calibration tells you which direction each image pixel represents. With several cameras you also need their positions and orientations relative to one another.

Starting without photos? [Make and measure a calibration board](prepare_calibration_board.md) before you capture the first view.

## Choose a workflow

Choose Studio for a guided browser workflow with no programming. Choose the terminal if you want to save settings and repeat a run. Both produce results you can inspect and export.

| You have | Use Studio | Use the terminal |
|---|---|---|
| One camera and a folder of photos | [Calibrate one camera](../studio-tutorial/02-one-camera.md) | [Use your own camera data](../CALIBRATE_GUIDE.md) |
| Two cameras with matching captures | [Calibrate a stereo pair](../studio-tutorial/03-stereo.md) | [Follow the stereo example](../rig/tutorial/03-stereo-pair.md) |
| Three or more cameras | [Calibrate a rig](../studio-tutorial/04-rig.md) | [Follow the full rig example](../rig/tutorial/04-full-rig.md) |
| A connected camera and no photos yet | [Take photos with live capture](../studio-tutorial/01-live.md) | Start with the Studio capture guide, then use the saved photos |

New to the tool? [Install DS-MSP](../learn/install.md), then [start Studio](../studio-tutorial/index.md). New to the terminal workflow? Begin with [the sample data and configuration](../rig/tutorial/01-install-and-data.md) before its stereo or rig steps.

## Prepare the images and board settings

Photograph a printed calibration board. Count its squares and measure one side of a square, then use those measurements in the setup for your chosen workflow. Ordinary scene photos lack the known dimensions these workflows require.

For a multi-camera run, the cameras need shared observations that connect them. The [rig walkthrough](../studio-tutorial/04-rig.md) shows the folder layout and how to inspect those connections.

<details class="field-guide" markdown="1">
<summary>Which cameras see the same target?</summary>

Check which numbered tags appear in both photos taken at the same time. The photos link the two cameras through a common board pose. For a larger rig, a chain of shared views can connect cameras that never see the board together.

<div data-field="grid"></div>

</details>

## Check the result before using it

A completed run is the start of review. Check the camera images, reported errors, and any warning or corrective action. The [report walkthrough](../rig/tutorial/05-read-report.md) explains the rig decision and how to read the per-camera results.

If a camera connection is weak, follow [the capture advice](../rig/tutorial/06-weak-links.md). Use [a second capture](../rig/tutorial/07-validate.md) to check the calibration on observations that were not used to fit it.

## Use the calibration

Choose the result your application needs. Each guide explains its required inputs and how to inspect what it creates.

| You want to… | Guide |
|---|---|
| Make a perspective view from a fisheye image | [Undistort an image](undistort_images.md) |
| Use a different supported camera model | [Convert in Studio](../studio-tutorial/08-convert.md) or [convert in Python](convert_between_models.md) |
| Convert an existing `.dsl` lens file | [Convert a saved lens file](convert_with_lensinfo.md) |
| Save a lens picture with calibration data | [Create a lens picture](../studio-tutorial/07-lens-picture.md) |
| Exchange a Kalibr camera file | [Read and write Kalibr YAML](read_write_kalibr.md) |
| Use the cameras in COLMAP or nerfstudio | [Export cameras and poses](export_reconstruction.md) |
| Use TI lens-distortion hardware | [Export a correction mesh](export_ldc_mesh.md) |
| Use the camera in Isaac Sim | [Export a lens lookup table](export_isaac_sim_lut.md) |

For browser export controls, use [export from Studio](../studio-tutorial/06-export-ldc-lut.md). To build your own workflow, continue with [Build with Python](../reference/index.md).

## Look up a setting or file

The [Studio reference](../studio-tutorial/reference.md) lists startup options. The [rig command reference](../rig/reference/cli.md), [configuration keys](../rig/reference/config-keys.md), and [output-file reference](../rig/reference/output-files.md) describe the exact command and file interfaces. Use them when a walkthrough points to a setting you need to change.
