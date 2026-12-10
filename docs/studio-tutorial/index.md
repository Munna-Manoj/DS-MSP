---
description: "Choose a Studio walkthrough for live capture, camera or rig calibration, lens conversion, and hardware or simulator export."
---

# Start Studio

Studio is DS-MSP's browser interface for camera calibration. It runs on your computer; you do not need to write a Python program to select images, run a calibration, inspect the result, or export it.

Use Python 3.10 or later in an isolated environment; [install Python and DS-MSP](../learn/install.md) covers that setup.

## Install and start Studio

<div class="termy">

```console
$ pip install "ds-msp[ui]"
$ ds-msp studio
DS-MSP Studio: http://127.0.0.1:8765/?token=...
Press Ctrl+C to stop.
```

</div>

Studio opens in your browser. On a remote machine, add `--no-browser` and open the printed link,
access key included. [Reference](reference.md) lists every option.

## Calibrate

| You have | Guide |
|---|---|
| One camera, photos taken live as you go | [Live capture](01-live.md) |
| One camera, a folder of photos | [One camera](02-one-camera.md) |
| Two cameras | [Stereo pair](03-stereo.md) |
| Three or more cameras | [Rig](04-rig.md) |

## Use the result

| You want | Guide |
|---|---|
| A TI LDC mesh or an Isaac Sim LUT | [Export LDC and LUT](06-export-ldc-lut.md) |
| A picture of the lens that carries the calibration | [Lens picture, with and without QR](07-lens-picture.md) |
| The same lens in another camera model | [Convert](08-convert.md) |
