---
description: "Save a calibrated lens as a lens.png image, with optional QR codes for recovering the lens data after image changes."
---

# Write the lens picture

Studio stores the lens calibration inside the original PNG file. If you plan to share a screenshot or a resized copy, choose the version with visible QR codes so the recipient can recover the data from the pixels.

The browser steps require a [finished calibration](02-one-camera.md). The screenshots use a Kannala-Brandt lens from the one-camera example.

Before the first step, [install and start Studio](index.md#install-and-start-studio). Keep it running in your browser. The terminal alternatives use the same installed DS-MSP environment.

If you have only a saved lens file, skip to [From the command line](#from-the-command-line) and substitute its path for the sample input.

## Step 1: Open the result

Open the calibration from **Results**. Scroll to the **Lens fingerprint** card <span class="mk">1</span>.

![The Lens fingerprint card on the result page: the picture, the lens values and three download links](../assets/studio/guide/lenspng/01-lens-fingerprint.webp){ .shot }

Check that the model matches your calibration. The sample says **Kannala-Brandt** and **The whole file is 657 bytes**; this size describes its lens-data file, not the larger PNG picture.

## Step 2: Download both pictures

Click **Download lens.png** <span class="mk">1</span>, then **Download a picture to share** <span class="mk">2</span>. The second file is named `lens_share.png`.

![The Download lens.png and Download a picture to share buttons](../assets/studio/guide/lenspng/02-two-downloads.webp){ .shot }

## Step 3: Compare the two files

The plain picture shows the lens fingerprint alone. The shareable version adds five QR codes above it and five below.

![The plain lens.png: the board views drawn through the lens](../assets/studio/guide/lenspng/lens-plain.webp){ .shot }

![The shared lens_share.png: the same print with a row of five QR codes above and a row of five below](../assets/studio/guide/lenspng/lens-share.webp){ .shot }

The plain picture works only as the original file. The QR version can also be recovered from a screenshot or resized copy, provided the codes remain sharp and large enough to read. Keep the original `.dsl` or PNG as your reliable copy.

## From the command line

This is an optional terminal route. You can finish the browser steps above without running these commands.

<details markdown="1">
<summary>Show the commands and recorded output</summary>

Write the plain picture:

<div class="termy">

```console
$ ds-msp convert --lensinfo one_camera/lensinfo/one_camera.dsl --png lens.png
wrote lens.png
```

</div>

Add `--qr` to write the picture with QR codes:

<div class="termy">

```console
$ ds-msp convert --lensinfo one_camera/lensinfo/one_camera.dsl --png lens_share.png --qr
wrote lens_share.png (with QR codes)
```

</div>

Optionally inspect the picture sizes with the Unix `wc` utility, or use your file manager’s file properties:

<div class="termy">

```console
$ wc -c lens.png lens_share.png
  869897 lens.png
 2286614 lens_share.png
 3156511 total
```

</div>

The browser and terminal routes use the same picture export. The sizes above are recorded sample values.

</details>

## Use the result

Keep the original lens file and send the picture to your colleague. Open the exact copy you plan to send in [Convert](08-convert.md) to check that the lens data survived resizing or compression.

Next: [Convert a lens to another model](08-convert.md).
