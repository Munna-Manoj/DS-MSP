---
description: Export camera intrinsics and poses to COLMAP or nerfstudio and verify pose conventions with a complete Python round-trip example.
---

# Export cameras to COLMAP or nerfstudio

Write calibrated camera parameters and image poses in formats used by reconstruction tools. Use this guide when you already have a calibration and poses and need to transfer them without confusing coordinate conventions.

## Prepare the camera and poses

[Install DS-MSP](../learn/install.md). The complete example below creates a synthetic KB camera and two poses; it needs no images, external dataset, COLMAP installation, or nerfstudio installation.

For real data, supply the image width and height, one pose per image, and matching image names. A pose is the camera’s position and orientation; these exporters expect it as a matrix. Both exporters accept world-to-camera matrices: `X_camera = R @ X_world + t`. A camera center is not the same as the translation column; its world position is `-R.T @ t`.

| Input | Shape or format | Meaning |
|---|---|---|
| `model` | Kannala–Brandt (KB) or RadTan camera | Shared focal, principal-point, and distortion parameters for the images |
| `poses` | `(N, 4, 4)` | World-to-camera transforms in OpenCV axes |
| `image_names` | `N` strings | Image paths recorded in the exported model |
| `width`, `height` | Integer pixels | Resolution of those images |

## Write and read back a small example

Save this program as `export_cameras.py` and run `python export_cameras.py`. It writes temporary files, reads them back, and removes the temporary directory when finished.

{* docs_src/how_to/export_reconstruction/tutorial_py310.py hl[20,21] *}

Expected output:

```text
COLMAP camera: OPENCV_FISHEYE
images: 2
COLMAP poses match: True
nerfstudio poses match: True
```

The checks confirm that DS-MSP can read back the two exported poses in its input convention. They do not test whether a particular downstream training pipeline supports the chosen camera model.

## Keep the files for your reconstruction

Replace the temporary-directory block with a persistent output directory when exporting your own data. COLMAP export writes `cameras.txt`, `images.txt`, and `points3D.txt`. You can pass optional world-frame `points3d` and RGB `point_colors` arrays when a downstream consumer needs sparse points.

The nerfstudio exporter writes `transforms.json`. It converts each input world-to-camera pose into a camera-to-world matrix with OpenGL camera axes. The input OpenCV axes point right, down, and forward; the output camera axes point right, up, and backward. Do not invert the poses or flip axes yourself before passing them in.

Neither exporter copies image files or estimates poses. Place the images where the consuming application expects the recorded paths to resolve. The example names `images/000.png` and `images/001.png` are illustrative; no image files are created.

## Check model compatibility before exporting

KB exports as `OPENCV_FISHEYE`. RadTan exports as `OPENCV`, whose parameter layout omits DS-MSP's `k3`; the exporter warns when dropping a nonzero `k3`. That change can alter peripheral projection accuracy.

Double Sphere, EUCM, and UCM require an explicit [conversion to a supported model](convert_between_models.md) before export. Inspect the conversion error over your intended field of view. For full signatures and accepted inputs, use the [camera I/O reference](../reference/io.md).
