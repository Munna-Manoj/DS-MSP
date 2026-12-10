---
description: "Recover the transform between synchronized cameras from shared board observations and compare it with a published reference."
---

# Recover the transform between two cameras

Estimate the rigid transform between synchronized cameras that observe the same calibration board. Use this lesson after calibrating one camera to understand how board poses become stereo extrinsics.

<figure markdown="span">
![Synchronized views of one AprilGrid. Each paired frame provides two observations of the same board pose.](../assets/learn/stereo_pair.gif)
<figcaption>Synchronized views of one AprilGrid. Each paired frame provides two observations of the same board pose.</figcaption>
</figure>

## Prepare synchronized board images { #before-you-start }

Complete [the repository and TUM-VI setup](README.md#setup-once), including `[calib]`, and the [single-camera lesson](capstone_calibrating_a_real_camera.md). Run commands from the repository root.

The command `python examples/06_stereo_extrinsics_tumvi.py --stride 8` uses the TUM-VI calibration sequence. The recorded comparison below is against that dataset’s published transform. For your own captures, follow the [stereo rig tutorial](../rig/tutorial/03-stereo-pair.md).

<span id="1-the-minimal-working-example"></span>

## 1. Run the stereo example

Run the companion script. It detects the board in both cameras, calibrates each, composes the
extrinsic, and compares to the reference — the whole pipeline in one command:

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

That last block is the result. Starting from raw footage, the recovered `T_cam1_cam0` matches
the published reference to 0.062° in rotation and 0.22 mm in translation — baseline
101.23 mm vs 101.09 mm, about 0.2% off.

The rest of the chapter walks through how those numbers appear, one step at a time.

`--stride 8` keeps every 8th synced pair (55 frames here), reducing the number of views used in calibration. Runtime depends on your computer and settings.

The result depends on the stride: `--stride 4` (the script default, 109 frames) gives 0.066°
and 0.23 mm, and `--stride 2` (218 frames) gives 0.072° and 0.25 mm.

Every number on this page is from the `--stride 8` run. If you quote a number, quote the
stride that produced it.

<span id="2-the-mental-model-the-shared-board-cancels-out"></span>

## 2. Relate the cameras through the shared board

A shared board provides a coordinate frame observed by both cameras.
Both cameras are hardware-synced, so at each timestamp `i` they photograph the board in the
*exact same position*.

Calibrating each camera gives you, per frame, the board's pose in that camera's coordinate
frame:

- `T_cam0_board[i]` — where the board sits, seen from cam0.
- `T_cam1_board[i]` — the same physical board, seen from cam1.

The board's pose is *unknown and different every frame* (someone is waving it around). But the
two cameras are bolted together, so the transform *between* them never changes.

### The cancellation formula

Compose one board pose with the inverse of the other and the moving board cancels:

```
T_cam1_cam0  =  T_cam1_board[i]  ∘  (T_cam0_board[i])⁻¹
```

Read it right to left: take a point in cam0's frame, go *back* to the board, then *forward*
into cam1. The board is the bridge.

Because both cameras saw the *same* board at frame `i`, that bridge is identical on both sides
and drops out, leaving the fixed rig transform.

```mermaid
graph LR
    C0["cam0 frame"] -->|"(T_cam0_board)⁻¹"| B["shared board<br/>(same for both,<br/>cancels)"]
    B -->|"T_cam1_board"| C1["cam1 frame"]
    C0 -.->|"T_cam1_cam0 (what we want)"| C1
```

### Why you average across frames

Every frame gives one estimate of `T_cam1_cam0`. With 55 frames you get 55 estimates of the
same fixed quantity — so you average them.

The spread across frames measures consistency. Shared systematic errors can affect every frame, so small spread alone does not establish physical accuracy.

![AprilGrid board sweeping through diverse poses while the two camera frusta and the T_cam1_cam0 rig arrow stay fixed (top-down view).](../assets/learn/stereo_extrinsics_invariance.gif)
*Cameras bolted in place (blue = cam0, orange = cam1); an AprilGrid board sweeps through ten
positions. Each frame recovers `T_cam1_cam0` via `estimate_relative_pose` — the rig arrow stays
pinned while the board moves, the §2 cancellation in action.*

The illustration uses a top-down X–Z view.

## 3. Get the per-frame board poses

`estimate_relative_pose` needs the board pose, per frame, from *each* camera. Those come
straight out of the per-camera calibration: `calibrate` returns a `"poses"` list alongside the
intrinsics.

The excerpts below follow
[`examples/06_stereo_extrinsics_tumvi.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/06_stereo_extrinsics_tumvi.py#L43-L48),
which wraps this step in `calibrate_camera`. They need the TUM-VI dataset from the
[example setup](README.md#setup-once), so they don't run standalone:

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

Each entry of `poses` is a `(rvec, tvec)` pair encoding `T_camN_board` for that frame:

- `rvec`: a Rodrigues rotation vector.
- `tvec`: a translation in metres.
- The pair is exactly the `Pose` type `estimate_relative_pose` expects.

Each `tvec` is the board origin's position in the camera frame: it points from the
camera origin to the board origin. It is the translation in `T_camN_board`, which
maps board coordinates into camera coordinates; keep the §2 composition order.

The translation unit is metres because the board's metric size is set by `tag_size=0.088`
(88 mm tags). Hold that thought.

The translation comparison in §6 depends on the 88 mm board-size assumption. Uniform board scaling does not set rotation scale, although other calibration errors still affect rotation.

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

The payoff: compare the recovered transform to the value TUM-VI's authors published. This
excerpt (from
[`main()`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/06_stereo_extrinsics_tumvi.py#L82-L92))
loads the extrinsic from the camchain and diffs the two transforms with `relative_pose_error`:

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

Deepen your understanding by modifying the code. Each of the following exercises isolates one part of the method:

1. Swap the argument order. Call `estimate_relative_pose(poses1, poses0)` instead.
   - You've asked for `T_cam0_cam1`, the *inverse* rig transform. Predict the inverse translation using `t_inverse = -R.T @ t`; the baseline length stays unchanged.
   - Does `rot_deg` against `published` change? It should jump: you're now comparing inverse to forward.
2. Break the scale on purpose. Re-run with `tag_size=0.066` in the `AprilGridTarget`.
   Predict what happens to `rot_deg` vs `trans_mm` before you look.

   The baseline scales by 66/88, so the translation error blows up while rotation stays
   put — the §6 lesson, measured.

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
