---
description: "Calibrate fisheye cameras and rigs with DS-MSP, use the Python camera models, and find guides for conversion and export."
---

# Calibrate a camera. Understand the result.

DS-MSP is a Python library for fisheye and wide-angle cameras. Calibrate one camera or a rig, work with pixels and rays, and export the result to the tools you use.

[Find a guide for your task](learn/features.md) or follow [the DS-MSP book](learn/book.md) from camera geometry to calibration, motion, depth, and export.

[Start the tutorial](learn/install.md){ .md-button .md-button--primary }
[Open the Python reference](reference/index.md){ .md-button }

## Your first camera model

Start with a small Python example. You will project three points, turn the pixels back into ray directions, and check the result. You need Python 3.10 or later; no camera, photos, or dataset is required.

1. [Install DS-MSP](learn/install.md) in a virtual environment.
2. [Run your first projection](learn/first-steps.md) and read the output.
3. [Handle validity masks](learn/validity-masks.md) before using pixels in another calculation.

The [full tutorial map](learn/README.md) continues into camera geometry, calibration, stereo, and multi-camera rigs.

## Calibrate your own cameras

Choose a path based on how you want to work. The Studio guides show each action in the browser; the rig tutorial walks through terminal commands and their outputs.

| Your task | Start here |
|---|---|
| Capture photos from a connected camera | [Live capture in Studio](studio-tutorial/01-live.md) |
| Calibrate one camera from a photo folder | [One-camera walkthrough](studio-tutorial/02-one-camera.md) |
| Calibrate two cameras together | [Stereo walkthrough](studio-tutorial/03-stereo.md) |
| Calibrate a multi-camera rig from the terminal | [Rig calibration tutorial](rig/tutorial/index.md) |
| Understand whether a rig result is usable | [Read the calibration report](rig/tutorial/05-read-report.md) |

## Find a specific answer

- [How-to guides](how-to/README.md): convert a lens, undistort an image, solve a pose, or export a mesh.
- [Explanation](explain/README.md): understand the geometry and the assumptions behind a result.
- [Reference](reference/index.md): look up Python signatures, command-line options, and output files.
- [Camera-model demo](https://munna-manoj.github.io/DS-MSP/studio/): explore projection in your browser. This standalone demo is separate from the local calibration Studio.

## Check a larger example

After the first steps, this example tests a Double Sphere camera on 500 points. Save the code as `quickstart.py` and run it in the environment where you installed DS-MSP.

{* docs_src/guides/index/quickstart.py hl[19,20,21] title["quickstart.py"] *}

<div class="termy">

```console
$ python quickstart.py
500/500 points valid through the round trip
max round-trip error: 2.27e-13 px
```

</div>

The final digits can vary with the numerical libraries on your machine. This checks the forward and inverse calculations on these points; it does not measure the accuracy of a calibration against real photos.
