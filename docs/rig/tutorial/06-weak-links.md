---
description: "Find weak camera-pair constraints in a rig report and identify which additional board observations could strengthen them."
---

<span id="6-weak-links"></span>

# 6. Improve weak camera connections

Find the camera pair that holds the rig together least well and see what to capture to fix it.

![The link graph before and after thinning the shared frames of cameras 3 and 4](../../assets/guide/rig-links.webp){ .shot }

The left graph is the full capture. The right graph is the capture of Step 2 below, with 3 shared frames between cameras 3 and 4. Studio draws the same links under [Camera links](../../studio-tutorial/04-rig.md).

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md) and the `out/` folder from [page 4](04-full-rig.md).

## Step 1: list the links

A shared frame means two cameras see the board at the same time, each in its own image. Too few shared frames, or too little variety in board positions, can leave the transform between them poorly constrained. Save this as `list_links.py`:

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

Make a thin capture, then set a limit of 0.05 degrees on the pose uncertainty:

1. Copy `rig_data/` to `rig_thin/`.
2. Delete 12 of the 15 images that camera 4 shares with camera 3 from `rig_thin/Cam_005` (the file names are in the block below).
3. Run the command below, which sets `max_rotation_sigma_deg=0.05`.

```text
00026.png  00032.png  00034.png  00046.png  00048.png  00049.png
00052.png  00054.png  00060.png  00068.png  00080.png  00099.png
```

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

The recorded report suggests three capture changes. Treat the frame count as an estimate, then rerun the checks:

- The partner cameras (3 or 0).
- The number of frames (about 1).
- How to move the board: near and far, tilted 20-40 degrees about both axes.

`python list_links.py out_thin` shows the thin link:

```text
pair 3-4:  3 shared frames, rotation 1-sigma 0.0424 deg
```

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

In this recorded experiment, the link’s estimated uncertainty fell from 0.0424 to 0.0336 degrees, and the decision became `PROCEED`. Adding one image is not a general guarantee; the new view must add useful information.

## Step 4: a camera cut off gives DO NOT USE

Cut camera 4 off from the rest of the rig:

1. Copy `rig_data/` again to `rig_cut/`.
2. Delete 15 images of `rig_cut/Cam_005`: the 12 above plus `00001.png`, `00002.png` and `00008.png`.

Camera 4 now sees the board only in frames where no other camera does.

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

<span id="next"></span>

## Continue with a second capture

[7. Validate](07-validate.md)
