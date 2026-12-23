---
name: ds-msp-export-isaac-lut
description: Export an NVIDIA Isaac Sim lens distortion LUT (two EXR files, a manifest and a USD camera) from a calibrated DS-MSP camera with ds-msp lut or ds-msp export. Use when the user wants the calibrated lens in Isaac Sim.
---

# Export an Isaac Sim lens LUT

## Inputs from the user

- `calibrated_cameras_data.yml` from a result folder, a Kalibr camchain, or a DS-MSP model JSON/YAML,
  or typed lens values with `--model`, `--params` and `--resolution`.
- Optional: `--texture-size WIDTH HEIGHT` (default: the calibrated image size).
- About 80 MB of disk per 2592 x 1800 camera (two float32 EXR files).

## With the DS-MSP tools

`export` with `source`, a new `output` folder and `isaac_lut: true` runs
`ds-msp export --isaac-lut`; a large LUT continues in the background, follow it with
`job_status`.

## Steps

```console
$ ds-msp lut --input out_one/calibrated_cameras_data.yml --output-dir isaac_lut
camera:    kb 2592x1800 (mccalib:camera_0 from out_one/calibrated_cameras_data.yml)
LUT size:  2592x1800
ray enter: isaac_lut/kb_2592x1800_538ed95f589c_ray_enter_direction.exr
ray exit:  isaac_lut/kb_2592x1800_538ed95f589c_ray_exit_position.exr
manifest:  isaac_lut/kb_2592x1800_538ed95f589c_isaac_lut.json
USD camera:isaac_lut/kb_2592x1800_538ed95f589c_camera.usda
max round-trip error: 6.092e-13 px
```

File names are content-addressed (`kb_<size>_<hash>_...`); `--stem NAME` sets a fixed name.
With `ds-msp export --isaac-lut` the names are `camera_0_isaac_lut.json`, `camera_0_camera.usda`,
`camera_0_ray_enter_direction.exr`, `camera_0_ray_exit_position.exr`, from the camera's name: here
`camera_0`, because the sample's folder is `Cam_001`. A camera with another name, such as `left`,
gives `left_isaac_lut.json` and so on; `--camera` takes the name or the number.

Measured file sizes: ray enter 45,030,522 bytes, ray exit 33,860,080 bytes, manifest 1,712 bytes,
USD 613 bytes.

In the manifest (`*_isaac_lut.json`): `isaac_sim.attributes` holds the `omni:lensdistortion:*` values
(`model: lut`, `nominalWidth`, `nominalHeight`, `opticalCenter`, the two texture names) and
`fthetaMaxFov` (168.58 degrees for the sample lens); `validation.round_trip_max_error_px` and
`valid_pixel_fraction` (1.0 here) report the quality. The USD file is a camera with the
`OmniLensDistortionLutAPI` schema that references the two EXR files by relative path, so keep the
four files in one folder.

During calibration: `ds-msp-calibrate ... --isaac-lut`, or `--set export_isaac_lut=true` in a rig run.
One command for LDC and LUT together: `ds-msp export --ldc --isaac-lut --output-dir DIR`
(the `ds-msp-export-ldc` skill). Guide: `https://munna-manoj.github.io/DS-MSP/studio-tutorial/06-export-ldc-lut/`,
how-to: `https://munna-manoj.github.io/DS-MSP/how-to/export_isaac_sim_lut/`.

## Check success

- Exit 0; `max round-trip error` is near zero (6e-13 px here) and `valid_pixel_fraction` is 1.0.
- Four files exist in the output folder. Open the `.usda` in Isaac Sim or reference it from a stage.
  This skill did not run Isaac Sim itself; the round-trip error is the DS-MSP side check.

## Common errors

- An existing bundle in the folder: add `--overwrite` or use a new `--output-dir`.
- Large texture and little memory: `--chunk-rows` sets the working-set rows (default 128); `--texture-size` sets the LUT size.
- With `--params` you must also give `--model` and `--resolution`. Parameter order:
  `ds-msp lut --list-models` (`ds: fx fy cx cy xi alpha`, `kb: fx fy cx cy k1 k2 k3 k4`,
  `eucm: ... alpha beta`, `ucm: ... alpha`, `radtan: ... k1 k2 p1 p2 k3`).
