---
description: "Find weak camera-pair constraints in a rig report and identify which additional board observations could strengthen them."
---

<span id="6-weak-links"></span>

# 6. Improve weak camera connections

A lens can fit the images from Cam_005 accurately even when the solver cannot locate the camera in the rig. Remove shared observations in a copy of the five-camera dataset to see when the position becomes uncertain and when it becomes impossible to recover from these images.

<details class="field-guide" markdown="1" open>
<summary>Can one more shared frame make a difference?</summary>

Start with 12 frames removed and then restore one. Compare the two recorded uncertainties. The improvement depends on the information in that particular view.

<div data-field="links"></div>

</details>

![The link graph before and after thinning the shared frames of Cam_004 and Cam_005](../../assets/guide/rig-links.webp){ .shot }

The left graph is the full capture. The right graph is the capture of Step 2 below, with 3 shared frames between `Cam_004` and `Cam_005`. Studio draws the same links under [Camera links](../../studio-tutorial/04-rig.md).

You need `rig_data/` and `calib_param.yml` from [page 1](01-install-and-data.md) and the `out/` folder from [page 4](04-full-rig.md).

## Step 1: list the links

A shared frame means two cameras see the board at the same time, each in its own image. Too few shared frames, or too little variety in board positions, can leave the transform between them poorly constrained. Save this as `list_links.py`:

{* docs_src/rig/weak_links/list_links.py *}

<div class="termy">

```console
$ python list_links.py out
Cam_001 and Cam_002: 15 shared frames, rotation 1-sigma 0.0299 deg
Cam_001 and Cam_004: 14 shared frames, rotation 1-sigma 0.0357 deg
Cam_002 and Cam_003: 15 shared frames, rotation 1-sigma 0.0329 deg
Cam_004 and Cam_005: 15 shared frames, rotation 1-sigma 0.0322 deg
```

</div>

Each neighbouring pair shares 14 or 15 frames. Its estimated rotation uncertainty is below 0.04° at one standard deviation. Keep these values for comparison with the run below.

## Step 2: a thin link gives CAUTION

Reduce the overlap between `Cam_004` and `Cam_005`. Set a limit of 0.05° on the estimated rotation uncertainty of each camera relative to the reference.

1. Copy `rig_data/` to `rig_thin/`.
2. Delete 12 of the 15 images that `Cam_005` shares with `Cam_004` from `rig_thin/Cam_005` (the file names are in the block below).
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
  camera Cam_005's pose is known to 0.053 deg / 0.001218 (1-sigma; limit 0.05 deg)

-- what to fix --
 1. [check] camera Cam_005's pose is known to 0.053 deg / 0.001218 (1-sigma; limit 0.05 deg)
      -> capture about 1 more frame where camera Cam_005 and camera Cam_004/Cam_001 both see the board; vary the board distance (near and far) in the shared views; tilt the board 20-40 degrees about both of its axes
```

</div>

`Cam_005` exceeds the limit. Its estimated rotation uncertainty **relative to `Cam_001`** has reached 0.053°. The report suggests adding about one more shared view with `Cam_004` or `Cam_001`. Vary the distance and tilt the board 20–40° about both axes to give the solver new information.

Why does the pair itself appear to pass? Look up the direct connection between `Cam_004` and `Cam_005`.

~~~bash
python list_links.py out_thin
~~~

```text
Cam_004 and Cam_005:  3 shared frames, rotation 1-sigma 0.0424 deg
```

The 0.0424° estimate describes only the rotation between `Cam_004` and `Cam_005`. Relating `Cam_005` to `Cam_001` also depends on how well `Cam_004` is located. This is why the run can exceed the limit even when the direct pair is below it.

## Step 3: add a frame, get PROCEED

Restore one of the removed images. Keep the uncertainty limit fixed so you can compare the decisions.

<div class="termy">

```console
$ cp rig_data/Cam_005/00026.png rig_thin/Cam_005/00026.png
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=rig_thin --set save_path=out_thin4 --set max_rotation_sigma_deg=0.05 --quiet > thin4.log
$ echo $?
0
$ python list_links.py out_thin4 | tail -1
Cam_004 and Cam_005:  4 shared frames, rotation 1-sigma 0.0336 deg
```

</div>

With four shared frames, the direct pair’s uncertainty fell from 0.0424° to 0.0336°. The full run now passes the limit. One extra frame helped in this case. A repeated view from the same position may contribute much less.

## Step 4: a camera cut off gives DO NOT USE

Now test whether fitting the lens alone is enough to locate a camera. Remove every shared view from a fresh copy of the capture.

1. Copy `rig_data/` again to `rig_cut/`.
2. Delete 15 images of `rig_cut/Cam_005`: the 12 above plus `00001.png`, `00002.png` and `00008.png`.

`Cam_005` now sees the board only in frames where no other camera does.

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --set root_path=rig_cut --set save_path=out_cut --quiet > cut.log 2>&1
$ echo $?
3
$ sed -n 4,9p out_cut/calibration_report.txt
DECISION: DO NOT USE   (exit code 3)
  camera Cam_005 shares 0 frame(s) with the rest of the rig, so its pose relative to camera Cam_001 is undetermined (the value written is a placeholder)

-- what to fix --
 1. [MUST FIX] camera Cam_005 shares 0 frame(s) with the rest of the rig, so its pose relative to camera Cam_001 is undetermined (the value written is a placeholder)
      -> capture at least 10 frames where camera Cam_005 and a neighbouring camera whose view overlaps it see the same board at the same time, tilting the board 20-40 degrees between frames; fill its empty image regions (top-left, left, bottom-left)
```

</div>

The lens of `Cam_005` still fits well (0.015 px median in the per-camera table), but nothing ties it to the rest of the rig. The fix asks for at least 10 shared frames with a neighbouring camera.

**Do not use the poses of a `DO NOT USE` run.** The file holds a pose for `Cam_005`, but it is a placeholder.

<span id="next"></span>

## Continue with a second capture

[7. Validate](07-validate.md)
