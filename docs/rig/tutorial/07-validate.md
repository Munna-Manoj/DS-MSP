---
description: "Validate a calibrated rig against a separate capture and interpret the resulting drift and coverage diagnostics."
---

<span id="7-validate"></span>

# 7. Check the rig against another capture

Check whether a second set of images gives the same camera poses. The tutorial splits one recording to demonstrate the check, then deliberately swaps two camera folders to show how a mismatch appears.

<details class="field-guide" markdown="1">
<summary>What does a mismatch look like on a fresh image?</summary>

In this separate lens example, move the principal point, where the optical axis lands in the image. A wrong lens setting can shift predictions across the frame. In the rig exercise below, the deliberate error comes from assigning images to the wrong camera.

<div data-field="lens"></div>

</details>

![Rotation difference per camera between two captures, as shot and with two camera folders swapped](../../assets/guide/rig-validate.webp){ .shot }

The green bars show the four non-reference cameras with their correct IDs. Their rotations differ between the two sets by less than 0.005°. The red bars show the same comparison after swapping two folders. `Cam_002` and `Cam_004` now differ by about 30°.

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md).

A small fitting error tells you how well the calibration predicts the training images. A separate recording tests whether the poses repeat within their estimated uncertainty. Establishing absolute accuracy also requires an independent measurement.

## Step 1: split the capture

The tutorial has one recording, so it is split in two. Odd-numbered images go to `session_a/` and even-numbered ones to `session_b/`. The shell loop below is specific to the sample’s numeric `.png` filenames and the Bash-compatible environment from [example setup](01-install-and-data.md). For your own recordings, prepare two image folders and a configuration for each instead.

For a stability check over time, collect a fresh set of observations on a different day. Splitting one recording can catch problems such as swapped camera IDs but cannot reveal later movement.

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

The next command reads the second configuration automatically. Run only the calibration for session A.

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

All four non-reference cameras pass the agreement check. The median position difference is 0.0002181 m, about 0.22 mm. The report now includes a comparison where the original run said the poses were unchecked.

`ds-msp-calibrate-rig --evaluate out_a --length-unit m` now has a `2nd capture` line for every camera: how far it lands in the second capture, and `pass` or `fail`.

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
  cameras Cam_002, Cam_004: pose differs between the two captures beyond both sessions' uncertainty. Worst: camera Cam_002 by 30.011 deg / 1.983 (rotation d^2 1013445.0, centre d^2 113908654.3 > 19.6)
```

</div>

The report names the two swapped folders, `Cam_002` and `Cam_004`. The pose of each differs between the sessions by about 30 degrees.

The report compares rotation and position separately. Each score is a squared difference scaled by the combined uncertainty of both estimates. Both scores for `Cam_002` far exceed the dimensionless limit of 19.6. The [decision reference](../reference/decision.md) explains how the Hotelling test accounts for the frame count and the number of comparisons.

`--evaluate` shows the size of each disagreement.

<div class="termy">

```console
$ ds-msp-calibrate-rig --evaluate out_a_bad --length-unit m | grep -A2 "repeatability (2nd"
  repeatability (2nd capture): 2 of 4 cameras agree, within 0.9 mm / 0.013 deg
    camera Cam_004 moved 30.016 deg / 1983.5 mm between captures
    camera Cam_002 moved 30.011 deg / 1983.3 mm between captures
```

</div>

`Cam_003` and `Cam_005` still pass, with rotation differences of 0.013°. Before adjusting a mount or recalibrating a lens, check that each folder holds the photos of the camera it is named after. Restore the correct assignments and rerun the comparison.

Validate again whenever the rig may have been touched. With `validate_config` in the config file, every run is validated.

<span id="next"></span>

## Continue with exporting the calibration

[8. Export](08-export.md)
