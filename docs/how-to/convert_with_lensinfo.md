---
description: "Convert a lens from its saved lensinfo file and inspect the output model without processing the original photos again."
---

<span id="convert-to-any-model-from-a-calibrations-lensinfo"></span>

# Convert a saved lens calibration

Use a saved `lensinfo.dsl` or `lens.png` to fit another supported camera model without reopening the original photos. This guide covers terminal commands, Python integration, and the checks needed before using the converted lens.

![Studio's convert page: a Kannala-Brandt lens converted to RadTan, with the fit line and the new values](../assets/studio/guide/convert/04-result.webp){ .shot }

The picture is Studio's result for the sample photos. Studio calibrates through the rig pipeline, so its numbers differ slightly from the `ds-msp-calibrate` run used below.

A calibration run with a save directory writes `lensinfo.dsl` beside its camchain by default. The default calibration payload limit is 1 KB; the file stores the source model and a compact selection of representative board views.

A recorded comparison on four real fisheye cameras found gaps below 1% for the selected cases described in [the conversion evaluation](#how-close-is-it). That result is conditional on the source fit and tested data; inspect the error and usable field of view for every new conversion.

You need:

- `pip install ds-msp`.
- A `lensinfo.dsl` or `lens.png` from a calibration. Step 1 makes one.

To convert in the browser, follow the [Studio convert guide](../studio-tutorial/08-convert.md).


For the Python example modules on this page, follow [the source-repository setup](../learn/README.md#setup-once) and run `python -m docs_src...` from the repository root. Bundled-example programs do not require the optional TUM-VI download.

If you already have `lensinfo.dsl` or `lens.png`, skip to [convert from the terminal](#step-2-convert-from-the-terminal). Otherwise, first prepare the photos and `calib_config.yml` using [calibrate a single camera](../CALIBRATE_GUIDE.md); set its output directory to `results` to match the commands below.

<span id="step-1-calibrate-and-look-at-the-export"></span>

## Step 1: Calibrate and inspect the saved lens file

The following transcript is a recorded example. The optional `wc` file-size check and `/dev/null` redirection use Unix shell conventions; omit them on other systems or use your file manager to inspect the files.

<div class="termy">

```console
$ ds-msp-calibrate --config calib_config.yml --quiet > /dev/null
$ wc -c results/lensinfo.dsl results/lens.png
   657 results/lensinfo.dsl
868707 results/lens.png
869364 total
```

</div>

`lensinfo.dsl` is 657 bytes. `lens.png` holds the same bytes inside a picture. Turn both off with `--no-lensinfo`, or with `lensinfo: false` in `calib_config.yml`.

## Step 2: Convert from the terminal

<div class="termy">

```console
$ ds-msp convert --lensinfo results/lensinfo.dsl --to radtan --output radtan.json
kb -> radtan  (2592x1800, 58 views, 1954 corners, 0.13 s)
fit: 0.977 px RMS, median 0.805, 95% under 1.654 px; up to 67.0 deg off axis
params: 1004.62, 1004.4, 1275.54, 875.818, -0.144006, 0.0154353, 1.82803e-05, 6.56475e-05, -0.000631366
wrote radtan.json
```

</div>

Read the `fit` line: the recorded conversion has 0.977 px RMS over 1954 reconstructed corners, reaching 67.0 degrees from the optical axis (the direction straight ahead). These corners are generated from the saved source model and representative views; this number is not a new error measurement on the original photos. RadTan is a pinhole model, so on a wider lens the converter searches for the widest tested field meeting the 1 px RMS target and prints a note. If no candidate meets the target, it returns the lowest-error candidate; inspect the reported RMS and coverage. [Fisheye to pinhole](#fisheye-to-pinhole-what-radtan-can-cover) explains the choice.

Another target:

<div class="termy">

```console
$ ds-msp convert --lensinfo results/lensinfo.dsl --to eucm --output eucm.yaml
kb -> eucm  (2592x1800, 58 views, 1954 corners, 2.68 s)
fit: 3.433 px RMS, median 2.558, 95% under 6.063 px; up to 67.0 deg off axis
note: alpha=1.0000 is at the edge of eucm's valid range [1e-06, 1]: this is the best eucm fit within it
params: 1004.14, 1001.37, 1275.21, 871.788, 0.999999, 0.374096
wrote eucm.yaml
```

</div>

`--output` writes JSON (`.json`) or a Kalibr camchain (`.yaml`). The tool prints a note when a parameter reaches its allowed bound. That note describes the fitted result; it does not prove a global optimum or the target model’s best possible accuracy.

Calibrating EUCM directly on the same 58 photos with `ds-msp-calibrate` ends at 3.872 px RMS (see [Calibrate a single camera](../CALIBRATE_GUIDE.md#step-6-try-another-model)). The conversion’s 3.433 px is measured on reconstructed source observations, whereas the direct fit’s 3.872 px uses real detections. Those two numbers alone do not establish which model is more physically accurate.

## Step 3: Share the lens as a picture

`lens.png` draws the stored board views through the lens. Rings mark incidence angle: how far a viewing direction is from the optical axis.

The views are blue near the image centre and yellow at wider angles. Brighter views represent more of the original observations. Use the picture to inspect where the saved calibration had data, not as a display of independent accuracy.

![lens.png of the sample calibration, from its Studio result](../assets/studio/guide/lenspng/lens-plain.webp){ .shot }

The picture carries the payload in a PNG chunk, which is exact through any file copy, so `ds-msp convert --lensinfo lens.png` works on the file itself. A screenshot or a re-saved JPEG loses the chunk. To share a picture that still decodes from a screenshot, write a copy with QR codes:

<div class="termy">

```console
$ ds-msp convert --lensinfo results/lensinfo.dsl --png lens_share.png --qr
wrote lens_share.png (with QR codes)
```

</div>

The QR export adds 10 QR codes (8 data, 2 parity) in a row above and below the picture; one unreadable code in each half is rebuilt. Set `lensinfo_png_qr: true` in `calib_config.yml` to have `ds-msp-calibrate` write the QR version directly.

A screenshot needs readable QR codes because it does not retain the original PNG payload. The QR decoder was tested under these conditions:

- Size: 0.35x to 2x of its saved size, resized with area or linear filtering.
- Format: PNG, and JPEG down to quality 40.
- OpenCV: 4.7 and 5.0, the range DS-MSP supports.

A rotated photo of a screen does not decode, so copy the file itself when you can. The [Studio lens-picture guide](../studio-tutorial/07-lens-picture.md) shows both files.

## Step 4: Save a converted lens and convert it again

`--dsl` and `--png` write the converted lens as a lensinfo file and a picture:

<div class="termy">

```console
$ ds-msp convert --lensinfo results/lensinfo.dsl --to ds --dsl ds.dsl --png ds.png
kb -> ds  (2592x1800, 58 views, 1954 corners, 0.51 s)
fit: 5.918 px RMS, median 4.233, 95% under 10.005 px; up to 67.0 deg off axis
params: 1040.73, 1034.99, 1272.84, 877.647, 0.00116448, 0.472882
wrote ds.dsl (691 B)
wrote ds.png
```

</div>

The new file holds the original calibration, unchanged, next to the converted lens and how well it fitted. Converting it again always starts from the original calibration:

<div class="termy">

```console
$ ds-msp convert --lensinfo ds.png --to kb
note: this file holds ds, converted from a kb calibration; converting from the original kb calibration
kb -> kb  (2592x1800, 58 views, 1954 corners, 0.07 s)
fit: 0.000 px RMS, median 0.000, 95% under 0.000 px; up to 67.0 deg off axis
params: 996.135, 996.006, 1276.3, 876.135, 0.239801, -0.0273987, -0.0907627, 0.0294358
```

</div>

The parameters are exactly the original KB values. So a chain such as KB, DS, EUCM, UCM, KB gives at every step what converting the original KB calibration straight to that model gives. If only each converted model were saved, later conversions would instead fit an approximation that may already have lost information.

- On a 140 degree benchmark camera, KB converted back from an EUCM step scored 3.25 px on the original photos.
- Converted straight from the original, it scored 0.35 px.
- A converted file is about 30 to 50 bytes larger than the calibration it came from.

## Step 5: Convert in Python

The example builds a synthetic camera, writes its lensinfo bytes, and calls `convert_from_lensinfo`. Its final value is the error of the target fit on reconstructed observations.

{* docs_src/how_to/convert_with_lensinfo/write_and_convert.py hl[55:56,61] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_with_lensinfo.write_and_convert
lensinfo: 474 bytes, 40 views, source=kb
target=eucm views_used=40
fit_rms_px=0.09
```

</div>

This recipe builds a synthetic KB camera, so it runs with no files. With 40 views every view fits and the file is 474 bytes. With a real calibration of a few hundred images the writer keeps the most representative views up to 1024 bytes.

## Convert saved lenses in Studio { #in-ds-msp-studio }

A Studio result shows each camera's **lens fingerprint**: its `lens.png`, what its lensinfo file holds, and buttons to download the file, the picture, or a picture to share with QR codes.

Pick a model under **Convert to another model** to run `ds-msp convert` on it:

- The result downloads as JSON or a Kalibr camchain.
- The converted lens downloads as its own `lensinfo.dsl` and `lens.png` (see [Step 4](#step-4-save-a-converted-lens-and-convert-it-again)).
- Nothing is written into the result folder.

The **Convert** tab opens a lens you were sent: drop, choose or paste a `lensinfo.dsl`, a `lens.png`, or a screenshot of a picture written to share. **Open this lens** under a result shows the converted lens there, with the calibration it came from.

<span id="why-not-just-convert"></span>

## Choose lensinfo when you have representative board views

[`convert()`](convert_between_models.md) needs only the lens parameters and the image size, and that is all it can use. A direct calibration of the target model knows two more things:

- **where the board was seen**, so it does not fit regions where the source lens is only extrapolating;
- **that each view's corners move together under one board pose**, so each pose can absorb part of the target model's error.

`lensinfo` stores exactly that, compactly: about 95 representative board views (an 8-bit pose plus the corners that were actually detected) and the source lens. `convert_from_lensinfo` draws those corners through the source lens and re-fits the target with the poses free.

## Fisheye to pinhole: what RadTan can cover

RadTan is a pinhole model. It maps a ray at angle theta off the optical axis to a radius of `f * tan(theta)`, bent by its distortion polynomial.

A ray at 90 degrees or more has no pinhole image, and near 90 degrees the radius grows without bound. A wide fisheye converted to RadTan therefore only fits a central field of view. The converter handles this for you:

- Corners at 90 degrees or more off axis are always left out.
- If RadTan’s initial fit exceeds 1 px RMS (`--fov-tol`), the converter tries narrower fields in 10 degree steps. It selects the widest tested field within tolerance; if none qualifies, it retains the lowest-error tested fit. Check the printed result rather than assuming the tolerance was met.
- It prints every field of view it tried and what it left out. Use the model only inside that field of view.

On a 190 degree fisheye from the benchmark (its data reaches 100 degrees off axis):

| Field of view | RadTan fit RMS | Corners used |
|---|---|---|
| all below 90° off axis | 150,000 px | 2372 |
| 170° | 11.5 px | 2286 |
| 150° | 2.93 px | 1965 |
| 140° | 1.52 px | 1739 |
| **130° (chosen)** | **0.62 px** | 1534 |

To choose the field of view yourself, pass `--max-fov 150` (or `max_fov_deg=150`).

The recorded narrower-lens examples met the tolerance without further restriction:

- The 140 degree fisheyes in the benchmark reach about 70 degrees off axis. RadTan fits all of their data (0.7 to 0.9 px), so nothing is left out.
- The sample lens in Step 2 is similar: its data reaches 67.0 degrees off axis, and RadTan covers all of them (0.977 px RMS).

The other direction needs no limit. A pinhole calibration converted to a fisheye model is fitted on exactly the corners that calibration saw, so the result covers the same field of view. Outside it, both models are extrapolating.

A fit whose RMS is a quarter of the image diagonal or more is not a fit: the command prints an error, writes nothing and exits with status 1.

## Compare conversion with recorded calibration fits { #how-close-is-it }

The following recorded evaluation compares converted models against direct DS-MSP fits of the target model. Both were measured on the same real corners with board poses estimated again for evaluation. They cover fisheye targets (DS, EUCM, UCM, KB); RadTan is covered in the section above.

- **Real cameras:** 4 fisheye cameras (130 to 190 degrees), 7 model pairs, in-sample and held-out splits, 3 different view selections.
    - Of the 252 runs, 174 were fair: the source model fits at least as well as the target's direct calibration.
    - A conversion cannot recover what the source never fitted.
    - All 174 fair runs were within **+1%**; the worst was +0.52% and the median -1.75%.
- **Synthetic lenses:** 68 to 249 degrees. Every case was within +0.4%.

A negative gap means the converted model fits the real corners better than the direct calibration did.

| Size | Views | Fair runs above +1% (78 of 252 excluded as unfair) |
|---|---|---|
| 0 B (`convert()` only) | none | 3 of 24 (worst +1.70%; no view selection, so 24 fair runs) |
| 1024 B (default) | about 95 | 0 of 174 (worst +0.52%) |
| 1280 B | about 120 | 0 of 174 (worst +0.34%) |

Pass `limit=1280` to `build_lensinfo` to store more representative views. The improvement shown here is a measurement on this evaluation set, not a guaranteed gain for another capture. Conversion took 0.49 s on average in these runs (4.0 s worst case), on one CPU core of a workstation.
