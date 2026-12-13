---
description: "Recover the transform between synchronized cameras from shared board observations and compare it with a published reference."
---

# Recover the transform between two cameras

The two TUM-VI cameras stay fixed to each other while a printed board moves. Use synchronized photographs to recover the rotation and translation between the cameras, together called **stereo extrinsics**.

<details class="field-guide" markdown="1" open>
<summary>Does the baseline change when the board moves?</summary>

Switch between the three pairs. The board moves, but the distance between camera centers, called the **baseline**, stays fixed. Each camera estimates the position of the same board origin. The viewer expresses both estimates in the right camera’s coordinates so you can measure the gap between them.

<div data-field="extrinsics"></div>

</details>


## Prepare synchronized board images { #before-you-start }

Complete [the repository and TUM-VI setup](README.md#setup-once), including `[calib]`, and the [single-camera lesson](capstone_calibrating_a_real_camera.md). Run commands from the repository root.

Sample every eighth frame of the TUM-VI calibration sequence. Compare the result with the published transform. For your own captures, follow the [stereo rig tutorial](../rig/tutorial/03-stereo-pair.md).

<span id="1-the-minimal-working-example"></span>

## 1. Run the stereo example

Run the companion script. It detects the board in both sets of images, fits one lens model per camera,
and uses the paired board poses to estimate how to transform points from the left camera into the right.

<div class="termy">

```console
$ python examples/06_stereo_extrinsics_tumvi.py --stride 8
Detecting AprilGrid in 55 synced stereo pairs ...
  55 frames with >=6 tags in both cameras
Calibrating each camera ...
  cam0 fx,fy,cx,cy = [190.99 190.98 254.96 256.85]
  cam1 fx,fy,cx,cy = [190.4  190.37 252.64 254.98]

Stereo extrinsics  T_cam1_cam0  (from 55 frames)
  mine       baseline  101.23 mm   t = [-101.2    -1.92   -1.02]
  published  baseline  101.09 mm   t = [-101.06   -1.98   -1.18]

  rotation error      : 0.062 deg
  translation error   : 0.22 mm
  per-frame spread     : rot RMS 0.10 deg, t std [0.8 0.8 0.7] mm
```

</div>

Compare the final block with the published calibration. The rotation differs by 0.062° and the translation vector by 0.22 mm.
The baseline measures only the length of that vector. The estimate is 101.23 mm
and the reference is 101.09 mm, a difference of about 0.2%.

Why are the translation and baseline errors different? A change in translation direction can move the estimated camera center even when its distance from the other camera stays fixed.

The command keeps every eighth synchronized pair, giving 55 pairs in this run. Runtime depends on the machine and settings.

Keeping every fourth pair, the default, gives 109 pairs and differences of 0.066° and 0.23 mm.
Keeping every second pair gives 218 pairs and differences of 0.072° and 0.25 mm.

The worked example below uses every eighth pair. Record the sampling interval
when comparing a run with the published transform.

<span id="2-the-mental-model-the-shared-board-cancels-out"></span>

## 2. Relate the cameras through the shared board

Choose one pair of images and identify a corner visible in both.
The cameras share a hardware trigger, so the corner occupies the same physical position
in both exposures even though its coordinates differ between the cameras.

For each exposure, calibration estimates a **board pose**, the rotation and translation
that map a point from board coordinates to camera coordinates.

- `T_cam0_board[i]` — where the board sits, seen from cam0.
- `T_cam1_board[i]` — the same physical board, seen from cam1.

A different pair may show the board in a new position. The rigid mounting keeps
the transform from one camera to the other fixed across all pairs.

### The cancellation formula

To find the camera transform, express a point in the board’s coordinates as an intermediate step.

```
T_cam1_cam0  =  T_cam1_board[i]  ∘  (T_cam0_board[i])⁻¹
```

Read the expression from right to left. Invert the left board pose to take a point from cam0 into board coordinates.
Then apply the right board pose to express the same point in cam1.

Both steps refer to one board at the same instant. If you accidentally pair photographs taken before
and after the board moved, the result also includes the board’s motion.

```mermaid
graph LR
    C0["cam0 frame"] -->|"(T_cam0_board)⁻¹"| B["shared board<br/>(same for both,<br/>cancels)"]
    B -->|"T_cam1_board"| C1["cam1 frame"]
    C0 -.->|"T_cam1_cam0 (what we want)"| C1
```

### Why you average across frames

One synchronized pair gives one estimate of the camera transform. Small changes in detected
corner positions make the 55 estimates differ. Combine them to estimate one fixed transform.

The spread across frames measures consistency. Shared systematic errors can affect every frame, so small spread alone does not establish physical accuracy.

Use the **Pair** control above to compare the two estimates of the board origin. The left pose places the grid in 3D. Transform that origin into the right camera and compare it with the right pose fitted from its own observations. The reported gap tests their agreement at one point. It does not measure the entire rig transform error.

## 3. Get the per-frame board poses

`estimate_relative_pose` needs the board pose, per frame, from *each* camera. Those come
straight out of the per-camera calibration: `calibrate` returns a `"poses"` list alongside the
intrinsics.

The excerpts below follow
[`examples/06_stereo_extrinsics_tumvi.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/06_stereo_extrinsics_tumvi.py#L43-L48),
which estimates the board poses for one camera at a time. The shorter helper below omits the script’s unused image-path argument. Prepare the TUM-VI dataset using the [example setup](README.md#setup-once).

> The snippets below continue from this setup:
> ```python
> import os, glob
> import numpy as np
> from ds_msp.calib import (AprilGridTarget, calibrate, detect_aprilgrid,
>                           estimate_relative_pose, relative_pose_error)
> from ds_msp.io import load_kalibr_extrinsics
> from ds_msp.models import KannalaBrandtModel
>
> SEQ = "datasets/tumvi/dataset-calib-cam1_512_16/mav0"
> CAMCHAIN = "datasets/tumvi/dataset-calib-cam1_512_16/dso/camchain.yaml"
> target = AprilGridTarget(tag_rows=6, tag_cols=6, tag_size=0.088, tag_spacing=0.3)
> ```

```python
def calibrate_camera(detections, target):
    """One camera -> (intrinsics, per-frame board poses)."""
    Xs, UVs, VIs = target.build_correspondences(detections, min_corners=8)
    seed = KannalaBrandtModel(fx=190, fy=190, cx=256, cy=256)   # rough fisheye guess
    out = calibrate(seed, Xs, UVs, VIs, max_nfev=120, loss="cauchy", f_scale=0.5)
    return out["model"], out["poses"]   # poses[i] = (rvec(3,), tvec(3,)) board->cam, metres
```

Each pose maps board coordinates into camera coordinates. The first vector encodes the rotation as an axis scaled by its angle in radians. The second locates the board origin in the camera frame, in metres. Keep this direction when combining the two estimates as in section 2.


The board description gives the tag side length as 0.088 metres
(88 mm). That measurement sets the scale of the fitted translation.

If you enter the wrong tag size, all board distances scale together. Rotation depends on angles and has no corresponding length scale.

## 4. Frame alignment: same index, same timestamp

`estimate_relative_pose(poses_from, poses_to)` assumes `poses_from[i]` and `poses_to[i]` are
the same frame seen by the two cameras. Keep those lists aligned. Mix in board poses
from *different* moments and the §2 cancellation breaks.

TUM-VI makes alignment easy: cam0 and cam1 store synced frames under the *same filename* (the
timestamp). This excerpt (from
[`main()`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/06_stereo_extrinsics_tumvi.py#L58-L72))
builds matched path lists, then keeps only frames where *both* cameras detected enough of the
board:

```python
names = sorted(os.path.basename(p) for p in
               glob.glob(os.path.join(SEQ, "cam0", "data", "*.png")))[::8]   # stride 8
cam0_paths = [os.path.join(SEQ, "cam0", "data", n) for n in names]
cam1_paths = [os.path.join(SEQ, "cam1", "data", n) for n in names]

det0 = detect_aprilgrid(cam0_paths, family="t36h11", min_tags=0, refine=True)
det1 = detect_aprilgrid(cam1_paths, family="t36h11", min_tags=0, refine=True)
keep = [i for i in range(len(names)) if len(det0[i]) >= 6 and len(det1[i]) >= 6]
det0 = [det0[i] for i in keep]
det1 = [det1[i] for i in keep]
print(f"{len(keep)} frames with >=6 tags in both cameras")   # -> 55 frames with >=6 tags in both cameras
```

The `keep` filter is important: it drops any frame one camera saw poorly, so the
two pose lists stay index-aligned. After it, `poses0[i]` and `poses1[i]` are guaranteed to be
the same physical board pose.

## 5. Compose and average into one rig transform

Hand the two aligned pose lists to `estimate_relative_pose`. Pass cam0 first and cam1 second to
get `T_cam1_cam0` (Kalibr's `T_cn_cnm1` for cam1 — "this camera from the previous one"):

```python
cam0, poses0 = calibrate_camera(det0, target)
cam1, poses1 = calibrate_camera(det1, target)

rig = estimate_relative_pose(poses0, poses1)   # poses_from=cam0, poses_to=cam1
print(rig["n"])                                # -> 55  (frames averaged)
print(np.round(rig["t"] * 1000, 2))            # -> [-101.25  -1.93  -1.02]  (mm)
print(f"{rig['rot_rms_deg']:.2f}")             # -> 0.10  per-frame rotation spread, deg
```

The function composes the transforms from §2, then combines the estimates:

- Rotation — it averages the 55 rotation matrices element-wise, then projects the result
  back onto a valid rotation with an
  <abbr title="Singular Value Decomposition">SVD</abbr> with a determinant correction to keep a proper rotation. Averaging matrices then
  re-orthonormalizing is the standard chordal mean on SO(3); a plain element-wise average
  isn't a rotation, the SVD fixes that.
- Translation — it takes the component-wise median of the 55 translation vectors, which reduces the influence of isolated extreme translation estimates.

The returned dict also reports the spread: `rot_rms_deg` (0.10°) and `t_std_mm`
(`[0.8 0.8 0.7]` mm). These are *consistency* numbers — how much the per-frame estimates
disagree among themselves.

Small spread is evidence of repeatability across these frames. Check the reference comparison and independent captures for errors shared by all frames.

## 6. Score it against the published reference

Use the published transform in the TUM-VI calibration file as a reference. The following
excerpt from
[`main()`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/06_stereo_extrinsics_tumvi.py#L82-L92)
loads that transform and computes the rotation and translation differences.

```python
published = load_kalibr_extrinsics(CAMCHAIN, cam="cam1")   # 4x4 T_cn_cnm1 = T_cam1_cam0
err = relative_pose_error(rig["T"], published)
print(round(err["rot_deg"], 3))    # -> 0.062   rotation angle between the two, deg
print(round(err["trans_mm"], 2))   # -> 0.22    translation difference, mm

print(round(np.linalg.norm(rig["t"]) * 1000, 2))            # -> 101.23  my baseline, mm
print(round(np.linalg.norm(published[:3, 3]) * 1000, 2))    # -> 101.09  published baseline, mm
```

`relative_pose_error` returns two numbers: `rot_deg`, the geodesic angle between the two
rotations (how far you'd have to rotate one to match the other), and `trans_mm`, the Euclidean
distance between the two translation vectors.

0.062° and 0.22 mm — recovered from raw footage, matching a published reference to a
sixteenth of a degree.

### Rotation vs. translation: the scale trade-off

The board dimensions set the translation scale:

| Quantity | Source | Why it matters |
|---|---|---|
| Rotation (0.062°) | Comes from *directions* only; never needs metric size. | Uniform board scaling does not set rotation scale, but detection, intrinsics and pose-estimation errors still affect the result. |
| Translation (0.22 mm / ~0.2%) | Carries the scale you assumed (`tag_size=0.088`). Get that wrong by 1% and every distance scales by 1%. | Agreement with the reference is conditional on the assumed board scale and the other calibration errors; it does not independently prove the tag size. |

Report rotation and translation separately, with the board dimensions and reference used. Agreement with a published calibration is not an independent measurement of board size.

## Test transform direction, scale, and frame count { #try-it-yourself }

Change one input at a time. Record both the angle error and the translation error after each change.

1. Swap the argument order. Call `estimate_relative_pose(poses1, poses0)` instead.
   - You've asked for `T_cam0_cam1`, the *inverse* rig transform. Predict the inverse translation using `t_inverse = -R.T @ t`; the baseline length stays unchanged.
   - Does `rot_deg` against `published` change? It should jump: you're now comparing inverse to forward.
2. Break the scale on purpose. Re-run with `tag_size=0.066` in the `AprilGridTarget`.
   Predict what happens to `rot_deg` vs `trans_mm` before you look.

   The baseline scales by 66/88. The translation error increases
   while the rotation should remain nearly unchanged.

   If you followed the snippets rather than the full script, redefine `target` with the new
   `tag_size`. Then re-call `calibrate_camera` on both cameras before re-running §5.
3. Use more frames. Drop `--stride` to 4. Does the per-frame spread (`rot_rms_deg`) shrink,
   and does the agreement with the reference improve? Compare both measurements; adding frames does not guarantee a more accurate estimate.

## Where this connects

With `T_cam1_cam0` in hand, the two cameras define an epipolar geometry, the constraint on where
a point in one image can land in the other.

Where to go next:

- [Estimate depth with sphere sweep](stereo_depth.md) uses calibrated views and explains range, validity, and ambiguous matches.
- Recovering pose without a board, from feature matches alone, is [Chapter 8, two-view geometry on rays](08_two_view_geometry_on_rays.md).

The two functions used here live in
[`ds_msp/calib/stereo.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/calib/stereo.py), and the camchain I/O in
[`ds_msp/io/kalibr.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/io/kalibr.py).
