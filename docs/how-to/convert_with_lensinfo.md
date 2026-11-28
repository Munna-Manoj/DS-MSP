# Convert to any model from a calibration's lensinfo

Every `ds-msp-calibrate` run writes a small file, `lensinfo.dsl` (at most 1 KB), next to its
camchain. From that file alone you can later get another camera model that fits the original
calibration images within about 1% of calibrating that model on them directly (measured on 7
source/target pairs on 4 real fisheye cameras, below). Models added to DS-MSP later use the
same fit, since it needs only their projection; the 1% figure is measured on the tested
pairs. You need no images, no corner lists and no
logs.

> **Prerequisites**
> - DS-MSP installed (`pip install ds-msp`).
> - A `lensinfo.dsl` or `lens.png` from a calibration. This recipe makes one from a
>   synthetic camera, so it runs with no files.

## Why not just `convert()`?

[`convert()`](convert_between_models.md) needs only the lens parameters and the image size,
and that is all it can use. A direct calibration of the target model knows two more things:

- **where the board was seen**, so it does not fit regions where the source lens is only
  extrapolating;
- **that each view's corners move together under one board pose**, so each pose can absorb
  part of the target model's error.

`lensinfo` stores exactly that, compactly: about 95 representative board views (an 8-bit
pose plus the corners that were actually detected) and the source lens.
`convert_from_lensinfo` draws those corners through the source lens and re-fits the target
with the poses free.

## Write the export and convert from it

{* docs_src/how_to/convert_with_lensinfo/write_and_convert.py hl[55:56,61] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_with_lensinfo.write_and_convert
lensinfo: 474 bytes, 40 views, source=kb
target=eucm views_used=40
fit_rms_px=0.09
```

</div>

With 40 views every view fits, so the file is 474 bytes. With a real calibration of a few
hundred images the writer keeps the most representative views up to 1024 bytes.

## From the command line

`ds-msp-calibrate` writes `lensinfo.dsl` and `lens.png` into its `save_path`. Turn this off
with `--no-lensinfo`, or with `lensinfo: false` in `calib_config.yml`.

<div class="termy">

```console
$ ds-msp convert --lensinfo out/lensinfo.dsl --to eucm --output eucm.json
kb -> eucm  (1280x960, 40 views, 1454 corners, 0.11 s)
params: 484.33, 484.257, 643.079, 478.288, 0.614125, 1.05103
wrote eucm.json
```

</div>

This is the file the recipe above writes. `--output` writes JSON (`.json`) or a Kalibr
camchain (`.yaml`).

## `lens.png`: the same bytes, as a picture

`lens.png` draws the stored board views through the lens over rings of constant incidence
angle. Each view is coloured by how far off the optical axis it sits, blue at the centre to
yellow at the widest view, and drawn brighter the more views it stands for, so you can see at a
glance where the calibration had data. It carries the payload in a PNG chunk, which is exact
through any file copy, so `ds-msp convert --lensinfo lens.png` works on the file itself.

A screenshot or a re-saved JPEG of that picture loses the chunk. To share a picture that still
decodes from a screenshot, write a copy with QR codes:

<div class="termy">

```console
$ ds-msp convert --lensinfo out/lensinfo.dsl --png lens_share.png --qr
wrote lens_share.png (with QR codes)
```

</div>

It adds 10 QR codes (8 data, 2 parity) in a row above and below the picture; one unreadable
code in each half is rebuilt. Set `lensinfo_png_qr: true` in `calib_config.yml` to have
`ds-msp-calibrate` write the QR version directly.

/// warning
Only the QR version survives a screenshot. It was tested at 0.35x to 2x of its saved size,
resized with area or linear filtering, as PNG and as JPEG down to quality 40, with OpenCV 4.7
and 5.0 (the range DS-MSP supports). A rotated photo of a screen does not decode. Copy the file
itself when you can.
///

## In DS-MSP Studio

A Studio result shows each camera's **lens fingerprint**: its `lens.png`, what its lensinfo file
holds, and buttons to download the file, the picture, or a picture to share with QR codes.
Pick a model under **Convert to another model** to run `ds-msp convert` on it; the result
downloads as JSON or a Kalibr camchain, and the converted lens downloads as its own
`lensinfo.dsl` and `lens.png` (see [Save a converted lens](#save-a-converted-lens-and-convert-it-again)).
Nothing is written into the result folder.

The **Convert** tab opens a lens you were sent: drop, choose or paste a `lensinfo.dsl`, a
`lens.png`, or a screenshot of a picture written to share. **Open this lens** under a result
shows the converted lens there, with the calibration it came from.

## Save a converted lens, and convert it again

`--dsl` and `--png` write the converted lens as a lensinfo file and picture:

```console
$ ds-msp convert --lensinfo lensinfo.dsl --to ds --dsl ds.dsl --png ds.png
```

That file holds the original calibration, unchanged, next to the converted lens and how well
it fitted. Converting it again always starts from the original calibration:

```console
$ ds-msp convert --lensinfo ds.png --to kb
note: this file holds ds, converted from a kb calibration; converting from the original kb calibration
```

So a chain such as KB → DS → EUCM → UCM → KB gives, at every step, exactly what converting the
original KB calibration straight to that model gives. Without this, the error locks in at the
worst model in the chain. On a 140° benchmark camera, KB converted back from an EUCM step scored
3.25 px on the original photos, against 0.35 px converted straight from the original. A
converted file is about 30–50 bytes larger than the calibration it came from.

## Fisheye to pinhole: what RadTan can cover

RadTan is a pinhole model: it maps a ray at angle θ off the optical axis to a radius of
`f·tan θ`, bent by its distortion polynomial. A ray at 90° or more has no pinhole image, and
near 90° the radius grows without bound. A wide fisheye converted to RadTan therefore only
fits a central field of view. The converter handles this for you:

- Corners at 90° or more off axis are always left out.
- If RadTan cannot fit the rest within 1 px RMS (`--fov-tol`), the converter fits narrower
  fields of view in 10° steps and keeps the widest one that is within the tolerance.
- It prints every field of view it tried and what it left out. Use the model only inside
  that field of view.

On a 190° fisheye from the benchmark (its data reaches 100° off axis):

| Field of view | RadTan fit RMS | Corners used |
|---|---|---|
| all below 90° off axis | 150,000 px | 2372 |
| 170° | 11.5 px | 2286 |
| 150° | 2.93 px | 1965 |
| 140° | 1.52 px | 1739 |
| **130° (chosen)** | **0.62 px** | 1534 |

```console
$ ds-msp convert --lensinfo lensinfo.dsl --to radtan
fit: 0.621 px RMS, median 0.496, 95% under 1.081 px; up to 65.0 deg off axis
...
note: radtan is fitted only up to 65.0 deg off axis; this lens has data up to 100.1 deg. ...
```

To choose the field of view yourself, pass `--max-fov 150` (or `max_fov_deg=150`). The 140°
fisheyes in the benchmark reach about 70° off axis, and RadTan fits all of their data
(0.7–0.9 px), so nothing is left out for them.

The other direction needs no limit. A pinhole calibration converted to a fisheye model is
fitted on exactly the corners that calibration saw, so the result covers the same field of
view. Outside it, both models are extrapolating.

A fit whose RMS is a quarter of the image diagonal or more is not a fit: the command prints
an error, writes nothing and exits with status 1.

## How close is it?

These results compare against a direct DS-MSP calibration of the target model on the same
images, measured on the same corners with poses re-solved. They cover fisheye targets (DS,
EUCM, UCM, KB); RadTan is covered in the section above.

- **Real cameras:** 4 fisheye cameras (130–190°), 7 model pairs, in-sample and held-out
  splits, 3 different view selections. Of the 252 runs, 174 were fair (the source model fits
  at least as well as the target's direct calibration; a conversion cannot recover what the
  source never fitted). All 174 fair runs were within **+1%**; the worst was +0.52% and the median
  −1.75%.
- **Synthetic lenses:** 68° to 249°. Every case was within +0.4%.

A negative gap means the converted model fits the real corners better than the direct
calibration did.

| Size | Views | Fair runs above +1% (78 of 252 excluded as unfair) |
|---|---|---|
| 0 B (`convert()` only) | — | 3 of 24 (worst +1.70%; no view selection, so 24 fair runs) |
| 1024 B (default) | ~95 | 0 of 174 (worst +0.52%) |
| 1280 B | ~120 | 0 of 174 (worst +0.34%) |

Pass `limit=1280` to `build_lensinfo` if you want more margin.

Conversion took 0.49 s on average on one CPU core of a workstation in these runs (4.0 s worst case).
