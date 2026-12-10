---
description: "Convert a calibrated lens to another camera model in Studio using a lens file or lens picture without repeating capture."
---

# Convert a lens to another model

Turn a calibrated lens into another camera model, here a pinhole lens with radial-tangential distortion (RadTan), from its lens file or from the lens picture. No photos are needed.

You need:

- One of: `Cam_000.dsl` from a result, the `lens.png` from [the previous guide](07-lens-picture.md), or a picture written with `--qr` (also after a screenshot or resize).

The screenshots convert the Kannala-Brandt lens of `one_camera`.


Before the first step, [install and start Studio](index.md#install-and-start-studio). Keep it running in your browser. The terminal alternatives use the same installed DS-MSP environment.

## Step 1: Open the Convert tab

Click **Convert** in the top bar <span class="mk">1</span>.

![The Convert tab in the top bar](../assets/studio/guide/convert/01-convert-tab.webp){ .shot }

## Step 2: Drop a lens file

Studio says **Drop a lens here**. Drop a file on the circle, or click it and choose one.

These work:

- `Cam_000.dsl`
- `lens.png`
- a screenshot or resized copy of a picture written with `--qr`

![The Drop a lens here circle](../assets/studio/guide/convert/02-drop-a-lens.webp){ .shot }

Here: `Cam_000.dsl`. Studio shows the lens, **Kannala-Brandt**, and the file name above it.

## Step 3: Pick RadTan and convert

Click **RadTan** <span class="mk">1</span>, then **Convert to Pinhole, radial-tangential** <span class="mk">2</span>.

![The RadTan choice, the Convert to Pinhole, radial-tangential button and the terminal command with its Copy button](../assets/studio/guide/convert/03-pick-radtan.webp){ .shot }

## Step 4: Read the result

Check that Studio says **Pinhole, radial-tangential fits the stored views to 0.964 px RMS (95% under 1.63 px), over 58 views** <span class="mk">1</span>. Under **The same conversion from a terminal**, **Copy** copies the command.

![The fit line and the values: fx 1003.81, fy 1003.72, cx 1275.74, cy 874.87, k1 -0.1440, k2 0.01549, p1 0.00001722, p2 0.00006213, k3 -0.0006408](../assets/studio/guide/convert/04-result.webp){ .shot }

## Step 5: Save it

Click **Download Kalibr camchain** <span class="mk">1</span> or **Download JSON** <span class="mk">2</span>.

![The Download Kalibr camchain and Download JSON buttons under the values](../assets/studio/guide/convert/05-save.webp){ .shot }

## Which files open

Every row below was converted to RadTan.

| File | Opens | Result |
|---|---|---|
| `Cam_000.dsl` | yes | 0.964 px RMS, median 0.795, 95% under 1.634 px |
| `lens.png` | yes | 0.964 px RMS, median 0.795, 95% under 1.634 px |
| `lens_share_small.jpg` (QR picture resized 60%, JPEG) | yes | 0.964 px RMS, median 0.795, 95% under 1.634 px |
| `lens_share_screenshot.png` (QR picture padded and shrunk to 50%) | yes | 0.964 px RMS, median 0.795, 95% under 1.634 px |
| `lens_plain_small.jpg` (plain picture resized 60%, JPEG) | no | This file did not open |

The parameters are identical in all four that open.

![This file did not open: this picture carries no QR codes, so only the original file can be read](../assets/studio/guide/convert/09-plain-resized-fails.webp){ .shot }

A resized plain picture cannot be read. Write the picture again with `--qr`, as in [the previous guide](07-lens-picture.md).

## Shortcut: from the result page

The result page has the same panel under **Lens fingerprint**. Click **RadTan** <span class="mk">1</span>, then **Convert to Pinhole, radial-tangential** <span class="mk">2</span>. Studio says the same **0.964 px RMS**.

![The Convert to another model panel on the result page, RadTan chosen](../assets/studio/guide/convert/10-result-page-panel.webp){ .shot }

## From the command line

From the lens file:

<div class="termy">

```console
$ ds-msp convert --lensinfo one_camera/lensinfo/Cam_000.dsl --to radtan --output cam_radtan.json
kb -> radtan  (2592x1800, 58 views, 1954 corners, 0.13 s)
fit: 0.964 px RMS, median 0.795, 95% under 1.634 px; up to 67.0 deg off axis
params: 1003.81, 1003.72, 1275.74, 874.867, -0.144045, 0.0154911, 1.7222e-05, 6.21285e-05, -0.000640838
wrote cam_radtan.json
```

</div>

From the original `lens.png`:

<div class="termy">

```console
$ ds-msp convert --lensinfo lens.png --to radtan --output cam_radtan_png.json
kb -> radtan  (2592x1800, 58 views, 1954 corners, 0.13 s)
fit: 0.964 px RMS, median 0.795, 95% under 1.634 px; up to 67.0 deg off axis
params: 1003.81, 1003.72, 1275.74, 874.867, -0.144045, 0.0154911, 1.7222e-05, 6.21285e-05, -0.000640838
wrote cam_radtan_png.json
```

</div>

From the QR picture resized to 60% and saved as JPEG, and from the padded 50% copy:

<div class="termy">

```console
$ ds-msp convert --lensinfo lens_share_small.jpg --to radtan --output cam_radtan_small.json
kb -> radtan  (2592x1800, 58 views, 1954 corners, 0.14 s)
fit: 0.964 px RMS, median 0.795, 95% under 1.634 px; up to 67.0 deg off axis
params: 1003.81, 1003.72, 1275.74, 874.867, -0.144045, 0.0154911, 1.7222e-05, 6.21285e-05, -0.000640838
wrote cam_radtan_small.json
$ ds-msp convert --lensinfo lens_share_screenshot.png --to radtan --output cam_radtan_screenshot.json
kb -> radtan  (2592x1800, 58 views, 1954 corners, 0.14 s)
fit: 0.964 px RMS, median 0.795, 95% under 1.634 px; up to 67.0 deg off axis
params: 1003.81, 1003.72, 1275.74, 874.867, -0.144045, 0.0154911, 1.7222e-05, 6.21285e-05, -0.000640838
wrote cam_radtan_screenshot.json
```

</div>

From the plain picture resized to 60%, which fails:

<div class="termy">

```console
$ ds-msp convert --lensinfo lens_plain_small.jpg --to radtan --output cam_radtan_plain_small.json
error: no valid lensinfo payload in this image: this picture carries no QR codes, so only the original file can be read: use the lens.png file itself (not a screenshot), or write a shareable copy with QR codes (`ds-msp convert --lensinfo lensinfo.dsl --png lens_share.png --qr`)
```

</div>

## Use case

Use case: your software wants RadTan, the lens was calibrated as Kannala-Brandt, and the photos are gone. Convert from the lens file or the lens picture. Here the fit is 0.964 px RMS, 95% under 1.63 px, over 58 views.

## Recap

| Step | Click (or command) | You should see |
|---|---|---|
| 1 | **Convert** in the top bar | The Convert page |
| 2 | Drop `Cam_000.dsl`, `lens.png` or a QR picture | Kannala-Brandt |
| 3 | **RadTan**, **Convert to Pinhole, radial-tangential** | A fit line under the button |
| 4 | Read the fit | 0.964 px RMS (95% under 1.63 px), 58 views |
| 5 | **Download Kalibr camchain** or **Download JSON** | A saved lens file |
| CLI | `ds-msp convert --lensinfo <file> --to radtan --output cam_radtan.json` | `fit: 0.964 px RMS, median 0.795, 95% under 1.634 px` |

Back to the [Studio guides](index.md).
