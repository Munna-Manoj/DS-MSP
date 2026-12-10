---
description: "Save a calibrated lens as a lens.png image, with optional QR codes for recovering the lens data after image changes."
---

# Write the lens picture

Save a calibrated lens as a picture, `lens.png`, that holds the lens values inside it. You can write it plain, or with QR codes so it still opens after a screenshot or a resize.

You need:

- A finished calibration (the screenshots use `one_camera`, a Kannala-Brandt lens), or its `lensinfo/Cam_000.dsl` file.


Before the first step, [install and start Studio](index.md#install-and-start-studio). Keep it running in your browser. The terminal alternatives use the same installed DS-MSP environment.

If you have only a `.dsl` file, go directly to [From the command line](#from-the-command-line) and replace the example input path with your file. The Studio steps below require a saved calibration result.

## Step 1: Open the result

Open the calibration from **Results**. Scroll to the **Lens fingerprint** card <span class="mk">1</span>.

![The Lens fingerprint card on the result page: the picture, the lens values and three download links](../assets/studio/guide/lenspng/01-lens-fingerprint.webp){ .shot }

Check that Studio says **Kannala-Brandt** and **The whole file is 657 bytes**.

## Step 2: Download both pictures

Click **Download lens.png** <span class="mk">1</span>, then **Download a picture to share** <span class="mk">2</span>. The second file is named `lens_share.png`.

![The Download lens.png and Download a picture to share buttons](../assets/studio/guide/lenspng/02-two-downloads.webp){ .shot }

## Step 3: Compare the two files

The plain picture is the print alone. The shared one has five QR codes above and five below it.

![The plain lens.png: the board views drawn through the lens](../assets/studio/guide/lenspng/lens-plain.webp){ .shot }

![The shared lens_share.png: the same print with a row of five QR codes above and a row of five below](../assets/studio/guide/lenspng/lens-share.webp){ .shot }

The plain picture works only as the original file. The one with QR codes also opens from a screenshot or a resized copy.

## From the command line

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

Check the sizes:

<div class="termy">

```console
$ wc -c lens.png lens_share.png
 869934 lens.png
2286560 lens_share.png
3156494 total
```

</div>

The pictures Studio downloaded are byte for byte the same as these two files.

## Use case

Use case: send a calibrated lens to a colleague as one picture. With QR codes it still opens after a screenshot or a resize, and the receiver does not need your photos.

## Recap

| Step | Click (or command) | You should see |
|---|---|---|
| 1 | Open the result, scroll to **Lens fingerprint** | Kannala-Brandt, 657 bytes |
| 2 | **Download lens.png**, **Download a picture to share** | `lens.png` 869,934 bytes, `lens_share.png` 2,286,560 bytes |
| 3 | Look at both | QR codes above and below only on the shared one |
| CLI | `ds-msp convert ... --png lens.png [--qr]` | `wrote lens.png` / `wrote lens_share.png (with QR codes)` |

Next: [Convert a lens to another model](08-convert.md).
