---
name: ds-msp-python-api
description: Use the DS-MSP Python API to load a calibrated camera, project 3D points to pixels, unproject pixels to rays, build a model from parameters, and pick among the five models kb, ds, eucm, ucm and radtan. Use when the user writes code that needs a camera model.
---

# Use the Python API

## Inputs from the user

A calibrated camera (a result folder's `calibrated_cameras_data.yml`, a Kalibr camchain, a
converted model JSON) or lens values. Needs `ds-msp` installed (the `ds-msp-install` skill).

## With the DS-MSP tools

`lookup` with topic `api` and a name (for example `load_camera`, `KannalaBrandtModel`) returns
the installed release's signature, docstring and methods; with words it lists matching names.
Topic `models` gives each model's parameter order. Use it before reading source files.

## The five models

| Name | Class (`ds_msp.models`) | Parameters in order | Typical use |
|---|---|---|---|
| `kb` | `KannalaBrandtModel` | fx fy cx cy k1 k2 k3 k4 | fisheye |
| `ds` | `DoubleSphereModel` | fx fy cx cy xi alpha | wide fisheye (designed and validated to 195 degrees) |
| `eucm` | `EUCMModel` | fx fy cx cy alpha beta | wide fisheye |
| `ucm` | `UCMModel` | fx fy cx cy alpha | omnidirectional and fisheye |
| `radtan` | `RadTanModel` | fx fy cx cy k1 k2 p1 p2 k3 | ordinary lens (OpenCV model) |

`ds_msp.models.registry.model_class("kb")` returns the class from the name and accepts aliases
such as `double_sphere` and `kannala_brandt`. Every class has the same methods: `project`,
`unproject`, `project_jacobian`, `from_params`, `to_dict`, `from_dict`, and the attributes `name`,
`param_names`, `params`, `K`, `distortion`. Choosing a model: `https://munna-manoj.github.io/DS-MSP/explain/choosing_a_camera_model/`.

## Load, project, unproject

```python
import numpy as np
from ds_msp.rig import load_camera
from ds_msp.models import DoubleSphereModel
from ds_msp.models.registry import model_class

cam = load_camera("out_one/calibrated_cameras_data.yml", 0)   # index counts from 0
print(cam.name, cam.param_names)
pts = np.array([[0.0, 0.0, 1.0], [0.5, 0.2, 1.0], [1.0, 0.0, 0.3]])  # camera frame, z forward, shape (N, 3)
uv, valid = cam.project(pts)        # uv (N, 2) pixels, valid (N,) bool
rays, ok = cam.unproject(uv)        # unit rays (N, 3)
print(uv.round(2).tolist(), valid.tolist())
print(np.abs(rays - pts / np.linalg.norm(pts, axis=1, keepdims=True)).max())

ds = DoubleSphereModel(fx=350, fy=350, cx=640, cy=480, xi=-0.2, alpha=0.6)
print(ds.project(np.array([[0.1, 0.0, 1.0]])))
m = model_class("kb").from_params(np.array(cam.params))      # parameters in param_names order
```

Real output:

```console
kb ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'k3', 'k4')
[[1276.42, 875.21], [1758.35, 1067.98], [2717.7, 875.21]] [True, True, True]
1.1102230246251565e-16
(array([[683.6005..., 480.]]), array([ True]))
```

`valid` means the point is inside the projection's valid cone, not inside the image: the third
point lands at u = 2717.7, outside a 2592-pixel-wide image, and is still `valid`. Test the image
bounds yourself. The round trip `unproject(project(x))` returns the unit ray of `x` (error 1e-16).

For several cameras of a rig, call `load_camera(path, i)` per index. The pose of camera `i` is in
`camera_pose_matrix` (the `ds-msp-read-results` skill).

## Other loaders and conversion

```python
from ds_msp import convert, DoubleSphereModel
from ds_msp.io.kalibr import load_kalibr_with_resolution

model, (w, h) = load_kalibr_with_resolution("out_calib/camchain.yaml", cam="cam0")  # KannalaBrandtModel 2592 1800
ds, rep = convert(model, DoubleSphereModel, width=w, height=h, max_fov_deg=100)
print(type(ds).__name__, round(rep["rms_px"], 3))                 # DoubleSphereModel 3.072
```

`convert` fits the target to the source over the image grid and returns `(model, report)`. It is
a different procedure from `ds-msp convert --lensinfo`, which uses the stored board views, so
the two numbers differ (on the `out_one` lens, ds at 100 degrees: 3.066 px from `convert`, 2.306 px from the CLI). Prefer the
lensinfo route when a lens file exists (the `ds-msp-convert-lens` skill). Other helpers
exported by `ds_msp`: `solve_pnp`, `solve_pnp_robust`, `solve_pnp_ransac`, `Undistorter`,
`undistortImage`, `relative_pose`, `triangulate_rays`. API reference: `https://munna-manoj.github.io/DS-MSP/reference/`.

## Check success

The snippet prints the model name and pixel values without an exception, and the round-trip
error is below 1e-9.

## Common errors

- `KeyError: unknown camera model 'foo'`: use one of the five names.
- Points behind the camera or outside the valid cone: `valid` is `False` for them, and their
  `uv` should not be used.
- `ModuleNotFoundError: cv2` or `scipy`: reinstall `ds-msp`; the math layer itself is NumPy-only.
- Passing parameters in the wrong order to `from_params`: use `param_names` order from the table.
