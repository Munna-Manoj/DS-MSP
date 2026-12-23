---
name: ds-msp-calibrate-camera
description: Calibrate the lens of one camera from a folder of ChArUco, checkerboard or AprilGrid photos with the ds-msp-calibrate-rig or ds-msp-calibrate command, or with DS-MSP Studio. Use when the user has one camera and board photos and wants intrinsics.
---

# Calibrate one camera

## Inputs from the user

- Folder of 20 to 60 board photos, all from this camera, board visible at many positions and tilts.
- Board type and size. For ChArUco: squares across and down (the printed count, for example 7 x 7)
  and the length of one square, measured. Say the unit.
- Camera model: `kb` for most fisheye lenses, `radtan` for an ordinary lens, or `ds`, `eucm`, `ucm`.
- Needs `ds-msp` installed (the `ds-msp-install` skill).

## With the DS-MSP tools

If the `ds-msp` MCP tools are available, use them instead of the commands below:

1. `inspect_photos` with the photo folder: checks the photos and reads the board's squares
   across and down from the ChArUco markers. A folder holding the photos directly is one camera.
2. Ask the user for the measured square size and its unit.
3. ChArUco: `calibrate_rig` with `photos`, `cameras: ["."]` (photos directly in the folder) or
   the camera subfolder, `board` and `models` (gives the verdict). Checkerboard or AprilGrid:
   `calibrate_camera` (rows and cols are inner corners).
   A reply with `state: already_calibrated` means these photos were calibrated with these
   settings before and nothing ran: report that result (`read_result` on its `result` folder);
   pass `again: true` only when the user asks to calibrate again.
4. `job_status` until finished, then report the decision, the reasons and the fit it returns.

## Option A: ds-msp-calibrate-rig (gives the verdict)

The folder layout is one subfolder per camera, named `Cam_001`.

```console
$ mkdir one_camera && ln -s "$PWD/photos" one_camera/Cam_001
$ cat one_camera.yml
%YAML:1.0
number_x_square: 7
number_y_square: 7
square_size: 0.1
length_unit: "m"
number_camera: 1
camera_models: ["kb"]
root_path: "one_camera"
save_path: "out_one"
$ ds-msp-calibrate-rig --config one_camera.yml --quiet
```

Keys: `number_x_square` and `number_y_square` are squares (not corners), `square_size` is one
square in `length_unit`. `length_unit` is `m`, `cm` or `mm`. `ds-msp-calibrate-rig --init-config
full.yml` writes every key. Add `--quiet` to hide per-image progress.

Real output (58 photos found, 7 x 7 board, 0.1 m squares, 2592 x 1800 fisheye):

```console
Capture: one_camera.yml
  Cameras: 1 calibrated / 1 configured
  Boards:  1
  Camera Cam_001: kb

RESULT: PROCEED
  Cameras besides reference: 0 ok, 0 to check, 0 to fix

What to do
  nothing: the calibration can be used as it is

Accuracy
  fit to the images:  median 0.31 px, 95% 0.93 px over all cameras
  precision: not applicable (one camera, no pose relative to another camera)
```

The exit code is the verdict: 0 PROCEED, 2 PROCEED WITH CAUTION, 3 DO NOT USE, 1 error.
The run took about 3 seconds. The report names the camera after its folder, `Cam_001`; a folder
with another name (or `camera_names: ["front"]`) names the camera and its files that way.

## Option B: ds-msp-calibrate (intrinsics only, no rig report)

Here `--rows` and `--cols` are interior corners, so a 7 x 7 ChArUco board is 6 x 6.

```console
$ ds-msp-calibrate photos --board charuco --rows 6 --cols 6 --square-size 0.1 --model kb --save-dir out_calib --quiet
=== charuco / kb: 58 images, 2592x1800 ===
board: charuco   model: kb   images: 58/58 detected
     n    mean  median     p95     max     rms
  1954   0.371   0.287   0.946   3.735   0.506
training-fit verdict: PASS  median 0.287px, p95 0.946px <= 1.00/3.00px
wrote out_calib/camchain.yaml
wrote out_calib/intrinsics.json
wrote out_calib/lensinfo.dsl (657 B)
wrote out_calib/lens.png
```

This writes a Kalibr `camchain.yaml`, not the MC-Calib YAML. Its fit is not the rig pipeline's
fit (0.287 against 0.31 median px on the same photos), so quote the one you ran.

## Option C: Studio (browser)

```console
$ ds-msp studio --root . --port 8899 --token demo --no-browser
DS-MSP Studio: http://127.0.0.1:8899/?token=demo
```

Give the user the link. Steps: New calibration, My photos, Choose the photo folder, Find the board
in my photos, type the square size, Measure my lenses, Start calibration, Open the result. With
`--host` other than 127.0.0.1 a `--token` is required. The saved `calib_param.yml` in the result
folder reruns the same calibration from a terminal. Guide with screenshots:
`https://munna-manoj.github.io/DS-MSP/studio-tutorial/02-one-camera/`.

## Check success

- Exit code 0 and `RESULT: PROCEED`, median under 1 px (the default bar: `--pass-px 1.0`, `--warn-px 3.0`).
- `out_one/calibrated_cameras_data.yml` exists. Read it with the `ds-msp-read-results` skill.
- A low pixel error alone is not proof of accuracy. Say so if the user asks for physical accuracy.

## Common errors

- `ERROR: the calibration board was not found in any image ...`: wrong `number_x_square` or
  `number_y_square` (measured: setting 9 instead of 7 gives this), wrong `root_path`, or the
  photos are not in `Cam_001/`. The message prints the board it expected.
- `KeyError: unknown camera model 'foo'`: use `kb`, `ds`, `eucm`, `ucm` or `radtan`.
- `config_warning` "unknown config key ... is ignored" (PROCEED WITH CAUTION): a typo in a key.
- Result worse than 1 px: see the `ds-msp-troubleshoot` skill.
