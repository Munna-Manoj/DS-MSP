---
name: ds-msp-convert-lens
description: Convert a calibrated lens to another camera model (kb, ds, eucm, ucm, radtan) with ds-msp convert from a lensinfo .dsl, a lens.png or a QR picture, with no photos needed. Use when the user needs the same lens in another model or format, or wants to share a lens as a picture.
---

# Convert a lens between models

## Inputs from the user

- A lens file from a calibration result folder (`lensinfo/`): `<camera>.dsl` or `.png`, named after
  the camera (`front_left.dsl`). Folders `Cam_001`, `Cam_002` give `Cam_000.dsl`, `Cam_001.dsl`
  (numbered from 0). Or `lensinfo.dsl` / `lens.png` from `ds-msp-calibrate`. Or a screenshot or resized copy of a
  picture written with `--qr`.
- The target model: `kb`, `ds`, `eucm`, `ucm`, or `radtan`.

## With the DS-MSP tools

`convert_lens` with `lens` (a `.dsl` or `lens.png`), `to` (target model) and a new `output`
folder runs `ds-msp convert` and returns what it printed, including the fit error.

## Convert

```console
$ ds-msp convert --lensinfo out_one/lensinfo/Cam_000.dsl --to radtan --output cam_radtan.json
kb -> radtan  (2592x1800, 58 views, 1954 corners, 0.13 s)
fit: 0.964 px RMS, median 0.795, 95% under 1.634 px; up to 67.0 deg off axis
params: 1003.81, 1003.72, 1275.74, 874.867, -0.144045, 0.0154911, 1.7222e-05, 6.21285e-05, -0.000640838
wrote cam_radtan.json
```

`--output` ends in `.json` (keys `model params width height source_model report`) or `.yaml`/`.yml`
(Kalibr camchain; a radtan export drops k3 with a warning). `--dsl out.dsl` writes the converted
lens as a new lens file. Read the `fit:` line: that is the measured residual of the converted
model on the stored board views.

Other targets from the same sample lens (kb, 130 degrees field of view):

| Target | Command change | Measured fit |
|---|---|---|
| ds | `--to ds` | 5.914 px RMS |
| ds, fitted to 100 degrees | `--to ds --max-fov 100` | 2.306 px RMS, valid up to 50 deg off axis only |
| eucm | `--to eucm` | 3.421 px RMS (alpha at the edge of its range, the output says so) |
| radtan | `--to radtan` | 0.964 px RMS |

A high number is the fit of this conversion on this lens, not a property of the model. Try
`--max-fov DEG`, another target, or calibrate the target model from the photos instead
(the `ds-msp-calibrate-camera` skill). Do not call a model unable to represent a lens
from one conversion.

## Lens picture, with and without QR

```console
$ ds-msp convert --lensinfo out_one/lensinfo/Cam_000.dsl --png lens.png
wrote lens.png
$ ds-msp convert --lensinfo out_one/lensinfo/Cam_000.dsl --png lens_share.png --qr
wrote lens_share.png (with QR codes)
```

`lens.png` carries the lens in a PNG chunk: it opens only as the original file (869,934 bytes here).
`--qr` adds QR codes so a screenshot or a resized copy still opens (2,286,560 bytes). A resized
plain picture cannot be read. The converter accepts either:

```console
$ ds-msp convert --lensinfo lens_share.png --to eucm
kb -> eucm  (2592x1800, 58 views, 1954 corners, 2.56 s)
```

`--png` and `--to` can be given together: the picture is then of the converted lens. At least one
of `--to` and `--png` is required.

## Studio

Convert tab: drop a lens file on the circle, click the target model, click Convert. Guide:
`https://munna-manoj.github.io/DS-MSP/studio-tutorial/08-convert/`. The lens picture guide: `https://munna-manoj.github.io/DS-MSP/studio-tutorial/07-lens-picture/`.

## Check success

The command exits 0 and prints `fit:` and `params:`. Re-load the JSON in Python with
`model_class(d["model"]).from_params(np.array(d["params"]))` (the `ds-msp-python-api` skill).

## Common errors

- `ds-msp convert: error: give --to MODEL, --png PATH, or both` (exit 2).
- `error: [Errno 2] No such file or directory` (exit 2): wrong `--lensinfo` path.
- `error: unknown camera model 'foo'; known: ['ds', 'eucm', 'kb', 'radtan', 'ucm']` (exit 2).
- A resized plain `lens.png` does not open: write the picture again with `--qr`.
- No `lensinfo/` folder: the run was made without photos of one planar board (a camera whose boards
  do not lie on one lattice is skipped) or with `--no-lensinfo` / `write_lensinfo: false`.
