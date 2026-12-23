---
description: "Choose a Studio walkthrough for live capture, camera or rig calibration, lens conversion, and hardware or simulator export."
---

# Start Studio

Studio runs in a browser on your computer. Use it to calibrate a camera from board photos, inspect the fit and export a lens without writing a Python program.

Follow [the Python setup instructions](../learn/install.md) to create and activate an isolated environment with Python 3.10 or later.

## Install and start Studio

Run both commands in that environment. The first installs the browser interface and the second starts Studio.

<div class="termy">

```console
$ pip install "ds-msp[ui]"
$ ds-msp studio
DS-MSP Studio: http://127.0.0.1:8765/?token=...
Press Ctrl+C to stop.
```

</div>

Keep the terminal running while you work. If Studio starts on another computer, use the [SSH connection instructions](reference.md#remote-access) to open it in your local browser.

Before taking photos, [design and check a board](00-board.md). The tutorial includes two printable sheets, matching Studio settings and a practice image. Use them to check the detector before printing.

<details class="field-guide" markdown="1">
<summary>What will Studio fit?</summary>

Choose a corner on the printed board. The photograph fixes its measured pixel. Moving the board in the simulation changes where the camera predicts the corner will appear. During calibration, Studio estimates one lens for the entire set of photos and a separate board position and orientation for each photo.

<div data-field="pose"></div>

</details>

<span id="calibrate"></span>

## Choose a calibration task

Select a walkthrough based on the number of cameras and whether you have already taken the photos.

| You have | Guide |
|---|---|
| One camera, photos taken live as you go | [Live capture](01-live.md) |
| One camera, a folder of photos | [One camera](02-one-camera.md) |
| Two cameras | [Stereo pair](03-stereo.md) |
| Three or more cameras | [Rig](04-rig.md) |

## Use the result

Once you have a calibration, choose the format your next tool needs.

| You want | Guide |
|---|---|
| A TI LDC mesh or an Isaac Sim LUT | [Export LDC and LUT](06-export-ldc-lut.md) |
| A picture of the lens that carries the calibration | [Lens picture, with and without QR](07-lens-picture.md) |
| The same lens in another camera model | [Convert](08-convert.md) |
