# 6. Weak links

Find the camera pair that holds the rig together least well and see what to capture to fix it.

![The link graph before and after thinning the shared frames of cameras 3 and 4](../../assets/guide/rig-links.webp){ .shot }

The left graph is the full capture. The right graph is the capture of Step 2 below, with 3 shared frames between cameras 3 and 4. Studio draws the same links under [Camera links](../../studio-tutorial/04-rig.md).

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md) and the `out/` folder from [page 4](04-full-rig.md).

## Step 1: list the links

Two cameras are linked when they see the board in the same image. Few shared images give an uncertain relative pose. Save this as `list_links.py`:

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

Every link has 14 or 15 shared frames, and every uncertainty is below 0.04 degrees. The next step makes one link thin.

## Step 2: a thin link gives CAUTION

Copy `rig_data/` to `rig_thin/` and delete 12 of the 15 images that camera 4 shares with camera 3: `00026`, `00032`, `00034`, `00046`, `00048`, `00049`, `00052`, `00054`, `00060`, `00068`, `00080` and `00099` (`.png`) in `rig_thin/Cam_005`. Then set a limit of 0.05 degrees on the pose uncertainty.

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

The fix names the partner cameras (3 or 0), the number of frames (about 1) and how to move the board: near and far, tilted 20-40 degrees about both axes. `python list_links.py out_thin` shows the thin link as `pair 3-4:  3 shared frames, rotation 1-sigma 0.0424 deg`.

## Step 3: add a frame, get PROCEED

Copy `Cam_005/00026.png` from `rig_data` back into `rig_thin/Cam_005`. This adds one shared frame, as the fix asked.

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

The uncertainty fell from 0.0424 to 0.0336 degrees, and the decision is `PROCEED`.

## Step 4: a camera cut off gives DO NOT USE

Copy `rig_data/` again to `rig_cut/` and delete 15 images of `rig_cut/Cam_005`: the 12 above plus `00001`, `00002` and `00008`. Camera 4 now sees the board only in frames where no other camera does.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=rig_cut --set save_path=out_cut --quiet > cut.log 2>&1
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

The lens of camera 4 still fits well (0.015 px median in the per-camera table), but nothing ties it to the rest of the rig. The fix asks for at least 10 shared frames with a neighbouring camera.

**Do not use the poses of a `DO NOT USE` run.** The file holds a pose for camera 4, but it is a placeholder.

## Next

[7. Validate](07-validate.md)
