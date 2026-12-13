---
description: Export camera intrinsics and poses to COLMAP or nerfstudio and verify pose conventions with a complete Python round-trip example.
---

# Export cameras to COLMAP or nerfstudio

Export an existing calibration and one pose per image to COLMAP or nerfstudio. Read the poses back to check that the coordinate conventions survived the transfer.

## Prepare the camera and poses

[Install DS-MSP](../learn/install.md). The example builds a synthetic Kannala–Brandt (KB) camera and two poses. It runs without photos, COLMAP or nerfstudio.

For real data, pair each image name with a matrix that maps points from world coordinates into camera coordinates. Supply the image dimensions as well.

Write R for the rotation from world axes to camera axes and t for the location of the world origin in camera coordinates. A point X has two descriptions related by

$$
X_{\mathrm{camera}}=R X_{\mathrm{world}}+t.
$$

The camera center has zero coordinates in the camera frame. To find its position C in the world frame, undo the translation and then the rotation.

$$
C=-R^{\mathsf T}t.
$$

Keep the translations and the world points in the same length unit. Both exporters expect the following inputs.

| Input | Shape or format | Meaning |
|---|---|---|
| `model` | Kannala–Brandt (KB) or RadTan camera | Shared focal, principal-point, and distortion parameters for the images |
| `poses` | `(N, 4, 4)` | World-to-camera transforms in OpenCV axes |
| `image_names` | `N` strings | Image paths recorded in the exported model |
| `width`, `height` | Integer pixels | Resolution of those images |

## Write and read back a small example

Save the program as **export_cameras.py**. It writes the files in a temporary folder, reads them back and removes the folder when finished.

{* docs_src/how_to/export_reconstruction/tutorial_py310.py hl[20,21] *}

Run the program from the folder where you saved it.

```bash
python export_cameras.py
```

Check for two images and two successful pose comparisons.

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
