---
name: ds-msp-stereo-pair
description: Calibrate a stereo pair (two cameras) with ds-msp-calibrate-rig or Studio to get both lenses and where the second camera sits from the first. Use when the user has two synchronized cameras and photos of one board.
---

# Calibrate a stereo pair

## Inputs from the user

- A parent folder with `Cam_001` and `Cam_002`. Photos taken at the same moment have the same
  file name in both folders. At least 10 frames where both cameras see the board.
- Board squares across and down, and the length of one square with its unit.
- A camera model per camera (`radtan` for ordinary lenses, `kb`, `ds`, `eucm`, `ucm` for fisheye).
- `ds-msp` 0.30.0 or later (see the `ds-msp-install` skill, section on the verdict).

## With the DS-MSP tools

A stereo pair is a two-camera rig: follow the tool steps of the `ds-msp-rig` skill with the two
camera folders. `read_result` gives the second camera's position from the first (`xyz`, `dist`) with its
1-sigma. Results name each camera after its folder.

## Steps

Write `stereo.yml` (sample: 99 photos per camera of a 5 x 5 ChArUco board, 0.192 m squares):

```yaml
%YAML:1.0
number_x_square: 5
number_y_square: 5
length_square: 0.04
length_marker: 0.03
number_board: 1
square_size: 0.192
length_unit: "m"
number_camera: 2
camera_models: ["radtan"]
root_path: "stereo_data"
save_path: "out_stereo"
```

`length_square` and `length_marker` are the sizes in the board's own generation units. `camera_models`
with one entry applies to all cameras; give two entries for different models.

```console
$ ds-msp-calibrate-rig --config stereo.yml --quiet
```

Real output, trimmed:

```console
  Cameras: 2 calibrated / 2 configured
  Camera Cam_001: radtan
  Camera Cam_002: radtan
RESULT: PROCEED
  Cameras besides reference: 1 ok, 0 to check, 0 to fix
What to do
  nothing: the calibration can be used as it is
  fit to the images:  median 0.04 px, 95% 0.10 px over all cameras
  precision (1-sigma): position 0.2-0.2 mm, rotation 0.011-0.011 deg (loosest: camera Cam_002)
Where each camera is, relative to camera Cam_001 (lengths in mm, angles in deg)
    cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
Cam_001  ref              0       0       0       0    0.0 |               | 0.04
Cam_002  ok             700      -0      -0     700    0.0 |    0.2  0.011 | 0.04
```

The run took a few seconds. `Cam_002` is 700 mm from `Cam_001` and turned 0.0 degrees. `Cam_001`,
the first folder, is the reference: every pose is relative to it. Pose convention: `https://munna-manoj.github.io/DS-MSP/rig/reference/pose-convention/`.

## Studio

`ds-msp studio --root . --port 8899 --token demo --no-browser`, then New calibration, My photos,
Choose the photo folder (Studio says "Found 2 cameras and 198 photos"), Find the board in my photos,
Measure my lenses, Start calibration. Guide: `https://munna-manoj.github.io/DS-MSP/studio-tutorial/03-stereo/`.

## Check success

- `RESULT: PROCEED`, exit code 0, and the baseline matches the physical distance within the
  `+-pos` precision. A baseline that is off by centimetres means a wrong `square_size`.
- `ds-msp-calibrate-rig --evaluate out_stereo` prints the same one-page evaluation again.
- A stereo pair has one link only. To check it against a second capture, use
  `validate_config` as in the `ds-msp-rig` skill.

## Common errors

- `camera <name> found the board in none of its images`: `number_camera` is larger than the folders,
  or that camera's photos do not show the board. Result is DO NOT USE.
- Few shared frames: the pose is weak (`link_uncertain`, `camera_not_linked`). Capture more
  frames where both cameras see the board, tilted 20 to 40 degrees.
- Other verdict reasons: the `ds-msp-troubleshoot` skill.
