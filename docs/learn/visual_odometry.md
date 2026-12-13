---
description: Estimate a monocular trajectory from tracked pixel correspondences and evaluate aligned position error on a synthetic example.
---

# Estimate a trajectory from tracked points

A camera in the TUM Visual-Inertial dataset (TUM-VI) moves through a room for four seconds and ends near its starting point. How far did it travel?

<details class="field-guide" markdown="1" open>
<summary>How far did the camera move?</summary>

Press **Play**. The first photograph stays fixed while the right photograph shows the view from the moving gold camera. Switch to **From the side** to see the change in height.

<div data-field="trajectory"></div>

At the end, the camera has traveled **3.96 m** and sits just **15 cm** from the start. The first number adds the distances between consecutive camera centers. The second measures the straight line between the first and last centers.

</details>

### Where the path comes from

The gold path comes from the dataset’s reference poses for the inertial measurement unit (IMU). The calibrated offset from that sensor to the left camera gives the camera path. Each of the 81 photographs has a reference measurement within 6 ms.

The preview opens at the two-second mark. The grid sits 25 cm below the starting camera height to give a sense of scale. Its position does not measure the height of the floor.

The marks on the photographs come from a separate calculation. A tracker follows corners across consecutive frames by matching small patches at several resolutions. This method is called **pyramidal Lucas–Kanade optical flow**.

To check a match, follow a corner forward one frame and then back. Discard failed tracks, points outside the image and returns that miss by a pixel or more. A surviving track can still drift.

Choose **Turn and cross** and scrub to the end. All the original tracks disappear while the reference camera keeps moving. To estimate a path from images alone, you would need fresh features along the way and enough shared points between consecutive frames. Estimating motion from images is called **visual odometry**.

## Prepare the point tracks

[Install DS-MSP](install.md) and use Python 3.10 or later. The program below uses exact synthetic tracks so you can isolate the pose calculation.

Supply one dictionary per frame. Each entry maps a landmark ID to its pixel coordinates. Reuse an ID only for the same scene point. The default estimator needs at least eight shared points between consecutive frames.

## Run a known four-frame trajectory

The example projects 80 synthetic scene points into four camera positions with equal translation increments. The landmark IDs provide exact correspondences, isolating the pose calculation from feature-tracking errors.

{* docs_src/learn/visual_odometry/tutorial_py310.py hl[17,18] *}

Save the program under the filename shown below and run it.

~~~bash
python trajectory.py
~~~

Expect one pose per frame and a successful consistency check.

```text
camera poses: (4, 4, 4)
aligned ATE below 1e-6: True
```

Each output pose maps camera coordinates into the world frame defined by the first camera. The translation column gives the camera center. Invert the poses before sending them to [reconstruction exporters](../how-to/export_reconstruction.md) that expect world-to-camera transforms.

## Interpret the position error

**Absolute trajectory error** measures the separation between estimated and reference camera centers at matching times. The example aligns the paths in position, orientation and scale first. A path with the right shape but the wrong length in metres can therefore score well.

The synthetic check uses exact tracks and equal motion increments. On real frames, inspect drift and correspondence failures separately. See the [VO reference](../reference/vo.md) for alignment options.

## Supply real tracks carefully

The current API consumes correspondences; it does not detect or track image features for you. Provide a calibrated model, correctly associated tracks, and usable pixels before calling it. The implementation unprojects observations internally, so filter invalid observations when preparing your track dictionaries.

One camera observing two views can recover the direction of travel but lacks a distance measurement. DS-MSP assigns the first step a length of 1. To keep later steps on that scale, it uses scene points already located in 3D that appear again in the next pair.

For each shared point, compare its established distance with the distance from triangulating the new pair at unit scale. The median of those ratios sets the scale for the new step.

Scale propagation needs overlapping, correctly matched landmarks. If no usable known landmarks connect a pair to the existing map, its scale falls back to 1; the new step may then have the wrong length relative to earlier steps. Even with overlap, noisy geometry can cause drift. The trajectory remains subject to a global scale ambiguity and does not include loop-closure optimization.

## Connect trajectory estimation to loop closure

Try adding small pixel perturbations to the generated observations and compare the aligned error with the noise-free run. Keep the same random seed so the comparison changes only the observation noise.

Continue to [verify loop closures](loop_closure_on_fisheye.md) to understand how candidate revisits are checked. Use the [multi-view reference](../reference/mvg.md) when you need the lower-level relative-pose and triangulation functions.
