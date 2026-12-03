# 6. Weak links

Find which camera pair holds the rig together least well, and capture what the report asks for.

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md) and the `out/` folder from [page 4](04-full-rig.md).

## Step 1: list the links

Two cameras are *linked* when they see the board in the same image. Few shared images means an uncertain relative pose. Save this as `list_links.py`:

{* docs_src/rig/weak_links/list_links.py *}

<div class="termy">

```console
$ python list_links.py out
pair 0-1: 15 shared frames, rotation 1-sigma 0.0299 deg
pair 0-3: 14 shared frames, rotation 1-sigma 0.0357 deg
pair 1-2: 15 shared frames, rotation 1-sigma 0.0328 deg
pair 3-4: 15 shared frames, rotation 1-sigma 0.0322 deg
```

</div>

Every link has 14 or 15 shared frames, so every uncertainty is below 0.04 degrees. Now make one link thin.

## Step 2: a thin link gives CAUTION

Copy `rig_data/` to `rig_thin/` and delete 12 of the 15 images that camera 4 shares with camera 3: `00026`, `00032`, `00034`, `00046`, `00048`, `00049`, `00052`, `00054`, `00060`, `00068`, `00080` and `00099` (`.png`) in `rig_thin/Cam_005`. Then set a limit: poses must be known to 0.05 degrees.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=rig_thin --set save_path=out_thin --set max_rotation_sigma_deg=0.05 --quiet > thin.log
$ echo $?
2
$ sed -n 4,9p out_thin/calibration_report.txt
DECISION: PROCEED WITH CAUTION   (exit code 2)
  camera 4's pose is known to 0.053 deg / 0.001218 (1-sigma; limit 0.05 deg)

-- what to fix --
 1. [check] camera 4's pose is known to 0.053 deg / 0.001218 (1-sigma; limit 0.05 deg)
      -> capture about 1 more frame where camera 4 and camera 3/0 both see the board; vary the board distance (near and far) in the shared views; tilt the board 20-40 degrees about both of its axes
```

</div>

The fix names the partner cameras (3 or 0), the number of frames (about 1) and how to move the board: near and far, tilted 20-40 degrees about both axes. `python list_links.py out_thin` shows the thin link: `pair 3-4:  3 shared frames, rotation 1-sigma 0.0424 deg`.

## Step 3: add a frame, get PROCEED

Copy `Cam_005/00026.png` from `rig_data` back into `rig_thin/Cam_005`. One more shared frame is enough here.

<div class="termy">

```console
$ cp rig_data/Cam_005/00026.png rig_thin/Cam_005/00026.png
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=rig_thin --set save_path=out_thin4 --set max_rotation_sigma_deg=0.05 --quiet > thin4.log
$ echo $?
0
$ python list_links.py out_thin4 | tail -1
pair 3-4:  4 shared frames, rotation 1-sigma 0.0336 deg
```

</div>

The uncertainty fell from 0.0424 to 0.0336 degrees and the decision is `PROCEED`.

## Step 4: a camera cut off gives DO NOT USE

Copy `rig_data/` again to `rig_cut/` and delete 15 images of `rig_cut/Cam_005`: the 12 above plus `00001`, `00002` and `00008`. Camera 4 now sees the board only when no other camera does.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=rig_cut --set save_path=out_cut --quiet > cut.log
$ echo $?
3
$ sed -n 4,9p out_cut/calibration_report.txt
DECISION: DO NOT USE   (exit code 3)
  camera 4 shares 0 frame(s) with the rest of the rig, so its pose relative to camera 0 is undetermined (the value written is a placeholder)

-- what to fix --
 1. [MUST FIX] camera 4 shares 0 frame(s) with the rest of the rig, so its pose relative to camera 0 is undetermined (the value written is a placeholder)
      -> capture at least 10 frames where camera 4 and a neighbouring camera whose view overlaps it see the same board at the same time, tilting the board 20-40 degrees between frames; fill its empty image regions (top-left, left, bottom-left)
```

</div>

Its lens still fits well (0.015 px median in the per-camera table), but its place in the rig does not exist. The fix asks for at least 10 shared frames with a neighbouring camera.

/// warning
Do not use the poses of a `DO NOT USE` run. The file still holds a value for camera 4, but the report says it is a placeholder.
///

## Recap

* A link is the set of images where two cameras see the board together; fewer images give a larger uncertainty.
* `PROCEED WITH CAUTION` (exit 2) names the partner cameras, the frame count and how to move the board.
* `DO NOT USE` (exit 3) means a camera has no link to the rig; capture at least 10 shared frames.

## Next

[7. Validate](07-validate.md)
