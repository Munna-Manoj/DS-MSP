# 7. Validate

Calibrate on one capture, then check the poses against a second capture.

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md).

A good fit proves the data agree with themselves, not that the poses are right. A second capture of the same rig is an independent check: if the rig is calibrated correctly, both captures give the same poses.

## Step 1: split the capture

The tutorial has only one recording, so we split it: odd-numbered images become `session_a/`, even-numbered ones `session_b/`. **This is the other half of the same recording, not a new day or a new board position**, so it shows the mechanics and catches mistakes such as swapped cameras. It cannot show that the rig stayed fixed over time. For that, validate against a capture taken another day.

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

`session_b.yml` is the config of the second capture. It is not run yourself; the first run reads it.

## Step 2: calibrate A, validate on B

`validate_config` points at the second config. The tool calibrates session A, then solves session B with A's lenses held fixed and compares each camera's pose.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=session_a --set save_path=out_a --set validate_config=session_b.yml --quiet > a.log
$ echo $?
0
$ grep "agree" out_a/calibration_report.txt
  - all 4 camera poses agree with the second capture within both sessions' uncertainty (median difference 0.0002181)  (no action)
```

</div>

All four camera poses agree. The same result is on the [evaluation page](05-read-report.md) (`ds-msp-calibrate-rig --evaluate out_a --length-unit m`): with `validate_config` set, it gains the second-capture columns `2nd pos`, `rot` and `pass`/`fail` for every camera. The difference is 0.0002181 in length units (the unit of `square_size`), and the note replaces the earlier "poses were not checked" note.

## Step 3: swap two cameras, see it fail

Make `session_bad/` as a copy of `session_b/` in which the folders `Cam_002` and `Cam_004` are swapped (a wiring mistake), with `session_bad.yml` pointing at it. Run the same command with that config.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=session_a --set save_path=out_a_bad --set validate_config=session_bad.yml --quiet > bad.log
$ echo $?
3
$ sed -n 4,5p out_a_bad/calibration_report.txt
DECISION: DO NOT USE   (exit code 3)
  camera 1's pose differs between sessions by 30.011 deg / 1.983 (rotation d^2 1013714.1, centre d^2 113924243.2 > 16.3 (chi-square 3, p = 0.001))
```

</div>

The folders `Cam_002` and `Cam_004` are cameras 1 and 3 in the report. The report names camera 1 and camera 3 (30.011 and 30.016 degrees); its fix reads "check camera 1's mount (did it move between captures?), then its lens; re-run both sessions". It also lists camera 4, a 0.013 degree difference just over the limit (`d^2 16.7 > 16.3`); fix the first two and re-run.

/// tip
Run validation whenever the rig might have been touched. Set `validate_config` in the config file to make it part of every run.
///

## Recap

* A second capture of the same rig is the independent check on the poses.
* Here the second capture is the other half of the same recording: 4 of 4 poses agree (0.0002181), and it proves the mechanics only.
* Swapped cameras give `DO NOT USE` (exit 3) with the camera and the size of the disagreement.

## Next

[8. Export](08-export.md)
