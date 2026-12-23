---
name: ds-msp-troubleshoot
description: Explain a DS-MSP calibration verdict (PROCEED WITH CAUTION or DO NOT USE), each decision reason code, and the fix, plus common command errors. Use when a run exits with 2 or 3, prints "MUST FIX" or "check", or fails with an error.
---

# Troubleshoot a calibration

## Inputs from the user

The result folder, or the terminal output. Read `calibration_report.txt` ("what to fix") and
`calibration_report.json` -> `decision.reasons[]`. Each reason has `code`, `level`, `cams`, `pair`,
`what`, `fix`. Quote `what` and `fix` to the user; they name the cameras.

## With the DS-MSP tools

`read_result` lists the reasons with their `fix` text; `read_result` with `camera` shows that
camera's worst frames and error pattern; `lookup` with topic `reasons` (query: a code) gives the
table row below. For a run that ended with an error, `job_status` returns the log tail.

## Exit codes and levels

| Exit | Verdict | Worst reason level |
|---|---|---|
| 0 | PROCEED | `info` or none |
| 2 | PROCEED WITH CAUTION | `caution` |
| 3 | DO NOT USE | `block` |
| 1 | error, nothing written | not a verdict |

Adding a reason never improves the verdict. The first line of `calibration_report.txt` after
`DECISION:` is the headline. Full table of reason codes: `https://munna-manoj.github.io/DS-MSP/rig/reference/decision/`.

## Reason codes and what to do

Reproduced on the sample data: `link_uncertain`, `link_limits_unset`, `not_validated`, `validated`,
`validation_disagrees`, `camera_no_data`, `config_warning`. The others are from the reference page.

| Code | Level | Meaning | What to do |
|---|---|---|---|
| `link_limits_unset` | info | no uncertainty limits set | set `max_rotation_sigma_deg` and `max_centre_sigma` to what the application needs, or ignore |
| `not_validated` | info | no second capture | set `validate_config` (the `ds-msp-rig` skill) |
| `validated` | info | second capture agrees | none |
| `config_warning` | caution | unknown or ignored config key (measured: `bogus_key`) | fix or remove the key |
| `link_uncertain` | caution or block (gate) | a pose is looser than its limit | capture the number of extra frames the `fix` text names, where both cameras see the board, board tilted 20 to 40 degrees, near and far |
| `camera_fit_weak` | caution | camera median px above `pass_px` (1.0) | calibrate that lens on its own, inspect its worst views |
| `camera_fit_bad` | block | median above `warn_px` (3.0) or over half the corners 5 px off | check frame numbering, lens model, starting intrinsics |
| `camera_gross_corners` | caution | over 2 % of corners 5 px off | inspect detection overlays, add `exclude_views` |
| `frames_unsupported` | caution | a board pose does not fit its corners | exclude those frames or recapture |
| `camera_no_data` | block | no corners for a camera (measured: `number_camera=7` with 5 folders) | check folder names, numbering, board visibility |
| `camera_not_linked` | block | camera shares too few frames with the reference group | at least 10 shared frames, tilt the board |
| `lens_uncertain`, `lens_edge_uncertain`, `lens_unbounded` | gate, caution, block | lens not well determined, especially near edges | add views covering the whole image, board in the corners, tilted |
| `lens_at_bound` | gate | a lens parameter sits at its optimizer bound | check the model choice |
| `lens_seeded` | caution | starting lens came from a fallback | give a starting lens or more frames |
| `intrinsics_shared` | caution | cameras share one copied lens | calibrate each camera's lens on its own |
| `fixed_lens_disagrees` | caution | fixed lenses and this capture disagree | per-unit lenses, or free the intrinsics |
| `validation_disagrees` | block | a pose differs between two captures beyond uncertainty (measured: swapped folders, 30.011 deg) | check the mount (did it move?), wiring or folder order, then the lens |
| `validation_incomplete`, `validation_session_unusable` | caution | second capture incomplete or itself DO NOT USE | fix the second capture, validate again |
| `not_converged` | gate | solver did not converge | raise `number_iterations`, drop outlier views |
| `solver_numerical_failure` | block | non-finite cost | check detections and model |
| `audit_<kind>` | block | the data cannot determine something (observability audit) | the `fix` text per kind: tilt the board 30 to 45 degrees, fill image corners, move the board in all directions |
| `truth_failed` | block | independent ground truth disagrees | check mounts |

Gates: a gate set to `warn` gives `caution`, `refuse` gives `block`, `off` skips the check
(`https://munna-manoj.github.io/DS-MSP/rig/reference/gates-profiles/`).

## Command errors

| Message | Cause and fix |
|---|---|
| `ERROR: the calibration board was not found in any image under ...` (exit 1) | wrong `number_x_square` / `number_y_square` (squares, not corners), wrong `root_path`, photos not in `Cam_001/`. The message prints the board it expected |
| `[ds-msp] <folder>: N files left out ...` | not an error: these files are not photos the detector can read (notes, `.npy`, `.blend`, raw or depth TIFF, cut-off photos). Check that the number is what the user expects; no cleanup is needed |
| `photos cannot be matched across cameras: ...` (exit 1) | the file names do not show which photos belong together. Do not guess: rename the files, keep one kind of photo per folder, or set `frame_pattern` |
| `<folder>: none of its N files can be read as a photo` (exit 1) | the folder holds only raw or other files; export ordinary 8- or 16-bit photos |
| `KeyError: unknown camera model 'foo'` | use `kb ds eucm ucm radtan` |
| `unrecognized arguments: --evaluate` or `unknown config key 'length_unit' is ignored` | the installed release is older than 0.30.0; run `pip install -U "ds-msp[ui]"` |
| `AprilGrid detection needs the 'aprilgrid' package` | `pip install "ds-msp[calib]"` |
| `... already exists; choose another folder or name, or allow overwrite` (exit 2) | new output folder or `--overwrite` |
| `precision: not applicable (one camera, no pose relative to another camera)` | a one-camera run has no camera pair, so there is no pose uncertainty; nothing to fix |

## High reprojection error

If the median is above 1 px: confirm the corner count and square size are right, drop blurry or
partial views, cover the whole image with the board tilted, check the lens model (`kb` or `ds`
for fisheye, `radtan` for ordinary lenses). Read `diagnostics/residuals.npz` (columns include `cam frame
corner u v dx dy valid`) to find the bad frames. Do not conclude a model cannot fit a lens from one
bad run: initialization and coverage cause most bad fits.

## Check success

The rerun exits 0 or 2 with the named reasons gone from `calibration_report.txt`.
