---
description: "Validate a calibrated rig against a separate capture and interpret the resulting drift and coverage diagnostics."
---

<span id="7-validate"></span>

# 7. Check the rig against another capture

Calibrate on one capture and check the poses against a second capture.

![Rotation difference per camera between two captures, as shot and with two camera folders swapped](../../assets/guide/rig-validate.webp){ .shot }

The green bars are Step 2: all four cameras differ by under 0.005 degrees. The red bars are Step 3: swapping two folders moves cameras 1 and 3 by about 30 degrees.

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md).

A small fitting error describes agreement with the images used to estimate the cameras. A separately acquired capture tests whether the estimated poses repeat within their uncertainty. Differences can reveal a moved camera, inconsistent observations, or a calibration problem; agreement alone is not an independent measurement of absolute accuracy.

## Step 1: split the capture

The tutorial has one recording, so it is split in two. Odd-numbered images go to `session_a/` and even-numbered ones to `session_b/`. The shell loop below is specific to the sample’s numeric `.png` filenames and the Bash-compatible environment from [example setup](01-install-and-data.md). For your own recordings, prepare two image folders and a configuration for each instead.

**This is the other half of the same recording, not a new day or a new board position.**

- It shows the mechanics and catches mistakes such as swapped cameras.
- It cannot show that the rig stayed fixed over time.
- For that, validate against a capture taken another day.

<div class="termy">

```console
$ for c in 1 2 3 4 5; do mkdir -p session_a/Cam_00$c session_b/Cam_00$c; done
$ for f in rig_data/Cam_*/*.png; do n=$(basename $f .png); c=$(basename $(dirname $f)); if [ $((10#$n % 2)) -eq 1 ]; then cp $f session_a/$c/; else cp $f session_b/$c/; fi; done
$ sed -e "s/rig_data/session_b/" -e "s/save_path: \"out\"/save_path: \"out_b\"/" calib_param.yml > session_b.yml
$ grep -E "root_path|save_path" session_b.yml
root_path: "session_b"
save_path: "out_b"
```

</div>

`session_b.yml` is the config of the second capture. You do not run it yourself. The first run reads it.

## Step 2: calibrate A, validate on B

`validate_config` points at the second config. The tool calibrates session A, solves session B with A's lenses held fixed, and compares the pose of each camera.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=session_a --set save_path=out_a --set validate_config=session_b.yml --quiet > a.log
$ echo $?
0
$ grep "agree" out_a/calibration_report.txt
  - all 4 camera poses agree with the second capture within both sessions' uncertainty (median difference 0.0002181)  (no action)
```

</div>

In this recorded run, all four camera poses pass the agreement check. The median difference is 0.0002181, in the unit of `square_size`. This note replaces the earlier "poses were not checked" note.

`ds-msp-calibrate-rig --evaluate out_a --length-unit m` now has these second-capture columns for every camera:

- `2nd pos`
- `rot`
- `pass`/`fail`

For `out_a`, all four read `pass`, within 0.5 mm and 0.005 degrees.

## Step 3: swap two cameras, see it fail

Simulate a wiring mistake:

1. Make `session_bad/` as a copy of `session_b/`.
2. Swap the folders `Cam_002` and `Cam_004` in it.
3. Write `session_bad.yml` to point at it.
4. Run the same command with that config.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=session_a --set save_path=out_a_bad --set validate_config=session_bad.yml --quiet > bad.log
$ echo $?
3
$ sed -n 4,5p out_a_bad/calibration_report.txt
DECISION: DO NOT USE   (exit code 3)
  cameras 1, 3: pose differs between the two captures beyond both sessions' uncertainty. Worst: camera 1 by 30.011 deg / 1.983 (rotation d^2 1013713.1, centre d^2 113924200.9 > 19.6)
```

</div>

The folders `Cam_002` and `Cam_004` are cameras 1 and 3 in the report. The pose of each differs between the sessions by about 30 degrees.

The limit `19.6` applies to `d^2`:

- `d^2` is the squared distance between the two poses, in units of their combined uncertainty.
- The limit is a Hotelling T^2 limit that accounts for the number of frames and the number of tests across the rig (see [Decision](../reference/decision.md), `validation_disagrees`).
- Both `d^2` values are far above it.

`--evaluate` shows the size of each disagreement.

<div class="termy">

```console
$ ds-msp-calibrate-rig --evaluate out_a_bad --length-unit m | grep -A2 "repeatability (2nd"
  repeatability (2nd capture): 2 of 4 cameras agree, within 0.9 mm / 0.013 deg
    camera 3 moved 30.016 deg / 1983.5 mm between captures
    camera 1 moved 30.011 deg / 1983.3 mm between captures
```

</div>

Cameras 2 and 4 pass, with differences of 0.013 degrees. The fix for cameras 1 and 3 reads "check the mount (did it move between captures?), then the lens". Correct the wiring and run again.

Validate again whenever the rig may have been touched. With `validate_config` in the config file, every run is validated.

<span id="next"></span>

## Continue with exporting the calibration

[8. Export](08-export.md)
