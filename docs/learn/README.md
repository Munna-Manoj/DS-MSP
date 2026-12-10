---
description: "Choose a DS-MSP learning path for camera geometry, terminal calibration, or Studio, with setup instructions and ordered lessons."
---

# Tutorials

Learn DS-MSP by running a small example, checking its output, and building on it. Start with pixels and rays, then choose a calibration or geometry track.

For a continuous reading sequence, follow [the DS-MSP book](book.md). For a specific feature, use [find a guide for your task](features.md).

## Start without a dataset

These three lessons need Python 3.10 or later. You do not need photos or camera hardware.

1. [Install DS-MSP](install.md) — create an environment and check the import.
2. [First steps](first-steps.md) — project three points and recover their directions.
3. [Work with valid pixels](validity-masks.md) — filter invalid results before using them.

Each lesson contains a complete program, its expected output, and a small change to try yourself.

## Learn camera geometry

Continue here when you want to connect the Python API to real fisheye images. The first lesson starts without a dataset. Later real-image experiments use TUM-VI; complete the optional download only when you reach one.

1. [Fisheye and camera models](01_fisheye_and_camera_models.md): load a published calibration and rectify an image.
2. [The Double Sphere model](02_double_sphere_model.md): follow the projection and unprojection calculations.
3. [Projection validity](03_projection_validity.md): find the directions a particular model accepts.
4. [Calibrate a real camera](capstone_calibrating_a_real_camera.md): detect a calibration board and fit the camera parameters.
5. [Two-view geometry on rays](08_two_view_geometry_on_rays.md): recover relative pose from corresponding observations.

### Setup (once)

The geometry examples live in the source repository. Use the environment from [Install DS-MSP](install.md), then clone the examples and install the calibration extras. Git is required for the clone command:

<div class="termy">

```console
$ git clone https://github.com/Munna-Manoj/DS-MSP.git
$ cd DS-MSP
$ python -m pip install -e ".[calib]"
```

</div>

Download TUM-VI only when a lesson explicitly uses it. From the repository root, run the following in Bash (on Windows, use Git Bash or WSL):

```bash
bash scripts/download_datasets.sh tumvi
```

The download is only needed for lessons that use TUM-VI. Check the [dataset guide](https://github.com/Munna-Manoj/DS-MSP/blob/main/datasets/README.md) for download details and disk requirements.

### Go deeper after calibration

Read these in any order when the corresponding question comes up:

- [AprilGrid detection](robust_aprilgrid_detection.md): recover board observations near the image edge.
- [Robust losses and evaluation](robust_losses_and_evaluation.md): interpret residuals when some observations are wrong.
- [Rig intrinsics and pose recovery](rig_intrinsics_and_pose_recovery.md): connect lens fitting to board poses.
- [Stereo extrinsics](stereo_extrinsics_calibration.md): estimate the transform between two cameras.
- [Spherical and cylindrical reprojection](spherical_and_cylindrical_reprojection.md): map one camera into different image charts.
- [Loop closure](loop_closure_on_fisheye.md): retrieve and geometrically check a previously seen view.

## Calibrate in the terminal

The [rig tutorial](../rig/tutorial/index.md) is a separate, complete sequence. Work from one camera to a stereo pair and a full rig, then read the report, investigate weak links, validate, and export.

The tutorial uses a public synthetic rig so its results can be compared with known camera poses. Its [first page](../rig/tutorial/01-install-and-data.md) explains the data and installation.

## Calibrate in Studio

The [Studio walkthroughs](../studio-tutorial/index.md) show what to click and what to check. Start with [one camera](../studio-tutorial/02-one-camera.md), or use [live capture](../studio-tutorial/01-live.md) if you are taking photos now.

## Continue learning

Use [How-to](../how-to/README.md) for a specific task, [Explanation](../explain/README.md) for derivations, and [Reference](../reference/index.md) for signatures and file formats. Future lessons are listed in the [roadmap](../ROADMAP.md); the sequences above contain existing pages only.
