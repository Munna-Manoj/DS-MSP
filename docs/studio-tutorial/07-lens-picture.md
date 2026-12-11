---
description: "Save a calibrated lens as a lens.png image, with optional QR codes for recovering the lens data after image changes."
---

# Write the lens picture

Save a calibrated lens as a picture, `lens.png`, that holds the lens values inside it. You can write it plain, or with QR codes so the lens data can be recovered from a screenshot or resized copy when the codes remain readable.

You need:

- A finished calibration (the screenshots use `one_camera`, a Kannala-Brandt lens), or its `lensinfo/Cam_000.dsl` file.


Before the first step, [install and start Studio](index.md#install-and-start-studio). Keep it running in your browser. The terminal alternatives use the same installed DS-MSP environment.

If you have only a `.dsl` file, go directly to [From the command line](#from-the-command-line) and replace the example input path with your file. The Studio steps below require a saved calibration result.

## Step 1: Open the result

Open the calibration from **Results**. Scroll to the **Lens fingerprint** card <span class="mk">1</span>.

![The Lens fingerprint card on the result page: the picture, the lens values and three download links](../assets/studio/guide/lenspng/01-lens-fingerprint.webp){ .shot }

Check that the model matches your calibration. The sample says **Kannala-Brandt** and **The whole file is 657 bytes**; this size describes its lens-data file, not the larger PNG picture.

## Step 2: Download both pictures

Click **Download lens.png** <span class="mk">1</span>, then **Download a picture to share** <span class="mk">2</span>. The second file is named `lens_share.png`.

![The Download lens.png and Download a picture to share buttons](../assets/studio/guide/lenspng/02-two-downloads.webp){ .shot }

## Step 3: Compare the two files

The plain picture is the print alone. The shared one has five QR codes above and five below it.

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
$ ds-msp convert --lensinfo one_camera/lensinfo/Cam_000.dsl --png lens.png
wrote lens.png
```

</div>

Add `--qr` to write the picture with QR codes:

<div class="termy">

```console
$ ds-msp convert --lensinfo one_camera/lensinfo/Cam_000.dsl --png lens_share.png --qr
wrote lens_share.png (with QR codes)
```

</div>

Optionally inspect the picture sizes with the Unix `wc` utility, or use your file manager’s file properties:

<div class="termy">

```console
$ wc -c lens.png lens_share.png
 869934 lens.png
2286560 lens_share.png
3156494 total
```

</div>

The browser and terminal routes use the same picture export. The sizes above are recorded sample values.

</details>

## Use the result

Send a calibrated lens to a colleague as one picture. The receiver does not need your original photos. If you send a screenshot or resized QR picture, test that it opens before discarding the original.

Next: [Convert a lens to another model](08-convert.md).
