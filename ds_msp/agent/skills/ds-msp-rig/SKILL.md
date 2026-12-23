---
name: ds-msp-rig
description: Calibrate a multi-camera rig (3 or more cameras) with ds-msp-calibrate-rig, read the PROCEED / PROCEED WITH CAUTION / DO NOT USE verdict, and validate the poses with a second capture using validate_config. Use when the user has several cameras that see a common board.
---

# Calibrate a multi-camera rig

## Inputs from the user

- One parent folder with `Cam_001`, `Cam_002`, ... Photos taken at the same moment share the file name.
- Board squares across and down, square length and unit, camera count, camera model(s).
- For validation: a second capture of the same rig in its own folder.
- `ds-msp` 0.30.0 or later (verdict, `validate_config`; see the `ds-msp-install` skill).

## With the DS-MSP tools

If the `ds-msp` MCP tools are available, use them instead of the commands below:

1. `inspect_photos` with the parent folder. It lists the cameras, photos and frames shared
   between cameras, and reads the squares across and down. Folders not named `Cam_001` ... are
   fine: pass their names as `cameras`, in camera order. Mixed file types: `photo_glob`.
   File names that are timestamps: `frame_pattern` (a regex on the name without extension, group
   `frame`).
2. Ask the user for the measured square size and unit, and the lens model per camera if unknown.
3. `calibrate_rig` with `output`, `photos`, `cameras`, `board`, `models` and any other key in
   `settings` (for a second capture: `validate_config`; fixed lenses: `cam_params_path` and
   `fix_intrinsic`). `lookup` with topic `config` lists the keys.
   `output` is a new or empty folder: a result is never replaced. When the reply's `state` is
   `already_calibrated`, these photos were calibrated with these settings before and nothing
   ran: tell the user, and `read_result` the `result` folder it names. Calibrate again
   (`again: true`) only when the user asks.
4. `job_status` (wait up to 45 s per call) until finished; it returns the decision.
5. `read_result` for the summary, and `read_result` with `camera` for one camera's evidence.

## 1. Config file

Sample rig: 5 cameras, 99 photos each, 5 x 5 ChArUco board, 0.192 m squares.

```yaml
%YAML:1.0
number_x_square: 5
number_y_square: 5
length_square: 0.04
length_marker: 0.03
number_board: 1
square_size: 0.192
length_unit: "m"
number_camera: 5
camera_models: ["radtan"]
root_path: "rig_data"
save_path: "out_rig"
```

Write every key with `ds-msp-calibrate-rig --init-config full.yml`. Override one with
`--set key=value`. All keys: `https://munna-manoj.github.io/DS-MSP/rig/reference/config-keys/`.

## 2. Run and read the verdict

```console
$ ds-msp-calibrate-rig --config rig.yml --quiet > rig.log; echo $?
0
```

Real output of `ds-msp-calibrate-rig --evaluate out_rig`, trimmed. Every report names a camera
after its folder (or its entry in `camera_names`); the first camera is the reference.

```console
RESULT: PROCEED
  Cameras besides reference: 4 ok, 0 to check, 0 to fix
  fit to the images:  median 0.04 px, 95% 0.11 px over all cameras
  repeatability: not checked (name a second capture in validate_config)
Where each camera is, relative to camera Cam_001 (lengths in mm, angles in deg)
    cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
Cam_001  ref              0       0       0       0    0.0 |               | 0.05
Cam_002  ok             992      -0    -163    1005   15.0 |    0.5  0.030 | 0.04
Cam_005  ok           -1934      -0    -509    2000   30.0 |    1.1  0.046 | 0.04
```

| Verdict | Exit | Meaning | What to do |
|---|---|---|---|
| PROCEED | 0 | every check passed | use it |
| PROCEED WITH CAUTION | 2 | usable, a named quantity is weaker than its limit | read "What to do", fix or accept |
| DO NOT USE | 3 | do not use the cameras or links named | fix the named cause, rerun |

Exit 1 is an error (nothing written, for example the board was not found anywhere).
The reasons are in `calibration_report.txt` ("what to fix") and in `calibration_report.json`
under `decision.reasons[]`. Meaning of each reason code: the `ds-msp-troubleshoot` skill.
Print the one-page evaluation again at any time with `ds-msp-calibrate-rig --evaluate out_rig`
(its exit code is the verdict).

Optional limits: `--set max_rotation_sigma_deg=0.05 --set max_centre_sigma=0.002` (centre sigma in
`length_unit`). A pose looser than a limit gives PROCEED WITH CAUTION; measured on the sample rig
with limits 0.02 degrees and 0.0005 m: exit 2, `link_uncertain` on all 4 cameras, with the advice
"capture about 19 more frames where camera Cam_002 and camera Cam_001/Cam_003 both see the board".

## 3. Validate with a second capture

Put the second capture in its own folder with the same `Cam_00N` layout and write its config
(same keys, its own `root_path` and `save_path`). Name it in `validate_config` of the first run.
The sample splits one recording: odd frames in `session_a/`, even frames in `session_b/`.

```console
$ ds-msp-calibrate-rig --config rig.yml --set root_path=session_a --set save_path=out_a --set validate_config=session_b.yml --quiet > a.log; echo $?
0
$ grep agree out_a/calibration_report.txt
  - all 4 camera poses agree with the second capture within both sessions' uncertainty (median difference 0.0002181)  (no action)
$ ds-msp-calibrate-rig --evaluate out_a | grep repeatability
  repeatability (2nd capture): 4 of 4 cameras agree, within 0.5 mm / 0.005 deg
```

The second capture is solved with the first capture's lenses held fixed and each camera pose is
compared within both uncertainties (result in `validation/` and in the report JSON key `validation`).
In this example the second capture is the other half of the same recording (odd and even frames),
which catches swaps and mistakes but not drift over time. Use a capture from another day for that.

Failure case, measured: folders `Cam_002` and `Cam_004` swapped in the second capture
(`session_bad`), same command with `validate_config=session_bad.yml` and `save_path=out_a_bad`:

```console
$ echo $?
3
$ sed -n 4,5p out_a_bad/calibration_report.txt
DECISION: DO NOT USE   (exit code 3)
  cameras Cam_002, Cam_004: pose differs between the two captures beyond both sessions' uncertainty. Worst: camera Cam_002 by 30.011 deg / 1.983 (rotation d^2 1013445.0, centre d^2 113908654.3 > 19.6)
```

## Check success

PROCEED, exit 0, every camera `ok`, fit median under 1 px, and `repeatability: ... agree` after
step 3. Cameras that share no frame are linked through a chain; the weakest link is named in the notes.

## Common errors

- `camera_no_data` (DO NOT USE): camera folder empty, wrong numbering, or board not seen. Setting
  `number_camera=7` with 5 folders gave exit 3 and "camera Cam_006 found the board in none of its images".
- Cameras linked by too few shared frames: `link_uncertain` or `camera_not_linked`. Capture more
  frames where the cameras see the board together.
