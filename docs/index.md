---
description: Calibrate a camera without writing code, build camera workflows in Python, or learn the geometry behind DS-MSP.
---

# Calibrate your cameras with DS-MSP

Use DS-MSP to turn calibration-board photos into lens parameters and, for several cameras, their relative positions and orientations. Choose Studio’s browser controls or integrate the Python library into your software.

<details class="field-guide" markdown="1">
<summary>What can one photo tell you about distance?</summary>

Pick a corner and change its simulated distance from the camera. The 3D point moves along a ray, but its projected pixel stays fixed. To recover distance, add another observation from a different position or use a target of known size.

<div data-field="sphere"></div>

</details>

## Try the geometry in your browser

[Follow one pixel into 3D](learn/01_fisheye_and_camera_models.md#what-happens-to-a-real-photo). Move a point along the gold ray and see why the photograph alone cannot tell you its distance.

[Build a virtual camera](learn/01_fisheye_and_camera_models.md#return-a-prediction-to-the-physical-camera). Drag a box across a fisheye image, export a square crop and check a 3D prediction in the original frame.

[Measure depth from stereo](learn/stereo_depth.md#test-a-real-stereo-pair). Play the sweep on a synchronized pair and inspect where a match places a point in the room.

## Choose what you want to do

Start with the tool you plan to use. The geometry lessons are also available independently.

- [Calibrate cameras](how-to/README.md): use browser controls to turn photos into a checked calibration and export it. No programming required.
- [Build with Python](reference/index.md): run examples, assemble workflows, and integrate DS-MSP into your software.
- [Learn the concepts](learn/book.md): study camera geometry, calibration, motion, and depth through worked examples.

## Get your first calibration

Start with [installation](learn/install.md), then [open Studio](studio-tutorial/index.md). Studio runs on your computer and displays its controls in your browser.

1. **Prepare photos of a measured calibration board.** The [one-camera guide](studio-tutorial/02-one-camera.md) explains the inputs. Use [live capture](studio-tutorial/01-live.md) if you want to take photos with a connected camera.
2. **Run the calibration.** Select the camera images and board settings, then inspect the result.
3. **Check and use the result.** Review the reported errors and warnings before [exporting to another tool](how-to/README.md#use-the-calibration).

For two cameras, follow the [stereo guide](studio-tutorial/03-stereo.md). For a larger group of cameras, called a **rig**, follow the [rig guide](studio-tutorial/04-rig.md). If you prefer commands or automation, use the [terminal walkthrough](rig/tutorial/index.md).

## Try the Python library without photos

The [first Python example](learn/first-steps.md) maps three points in space to image pixels. It needs no camera hardware or dataset. Continue with [validity masks](learn/validity-masks.md) to handle inputs a model cannot project.

<details markdown="1">
<summary>Run a larger projection example</summary>

After the first example, this program checks a Double Sphere camera on 500 points. Save it as `quickstart.py` and run it in the environment where you installed DS-MSP.

{* docs_src/guides/index/quickstart.py hl[19,20,21] title["quickstart.py"] *}

<div class="termy">

```console
$ python quickstart.py
500/500 points valid through the round trip
max round-trip error: 2.27e-13 px
```

</div>

The final digits can vary with the numerical libraries on your machine. This checks the forward and inverse calculations on these points; it does not measure the accuracy of a calibration against real photos.

</details>
