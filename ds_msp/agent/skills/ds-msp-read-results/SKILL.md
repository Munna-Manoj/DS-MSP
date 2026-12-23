---
name: ds-msp-read-results
description: Find intrinsics, extrinsics, uncertainty, reprojection error and the verdict in the files a DS-MSP calibration writes (calibrated_cameras_data.yml, calibration_report.json, calibration_acceptance.json, lensinfo). Use when the user asks for the calibrated values or wants to read them from code.
---

# Read the result files

## Inputs from the user

The result folder (the `save_path` of the run, for example `out_rig/`). Reports name each camera
after its photo folder (or its entry in `camera_names`). Data keys count cameras from 0 in folder
order: `camera_0` in the YAML and `"0"` in the JSON are the first folder, `Cam_001` for example.

## With the DS-MSP tools

`read_result` with the result folder returns the decision, reasons with fixes, each camera's
position, turn, 1-sigma and fit, and which file holds what, in a few kB. Add `camera` for one
camera's lens parameters, errors, worst frames and error pattern. Prefer it to opening
`calibration_report.json` (tens of kB) or `calibration_acceptance.json` (hundreds of kB). The
table below is for reading the files from code.

## Where each thing is

| You want | File | Key or path |
|---|---|---|
| Camera names | `calibration_report.json` | `camera_names` (`{"0": "Cam_001", ...}`: camera number to the name every report uses) |
| Verdict | `calibration_report.json` | `decision.decision` (`PROCEED`, `PROCEED_WITH_CAUTION`, `DO_NOT_USE`), `decision.exit_code`, `decision.headline`, `decision.reasons[]` (`code`, `level`, `cams`, `what`, `fix`), `decision.cameras` |
| Intrinsics (OpenCV YAML) | `calibrated_cameras_data.yml` | per camera `camera_<i>`: `camera_matrix` (3x3), `distortion_vector`, `camera_model`, `img_width`, `img_height` |
| Intrinsics (named) | `calibration_report.json` | `intrinsics[i].model`, `intrinsics[i].params[]` = `{name, value, sigma}` (names are the model's, for example fx fy cx cy k1 k2 k3 k4 for kb) |
| Extrinsics | `calibrated_cameras_data.yml` | `camera_<i>.camera_pose_matrix` (4x4, camera to reference, last column is the camera centre in the reference frame) |
| Extrinsics (readable) | `calibration_report.json` | `extrinsics[i]`: `T_ref_c`, `T_c_ref`, `center_in_ref`, `baseline`, `rot_deg`, `rot_axis` |
| Pose uncertainty | `calibration_report.json` | `decision.links[]`: `pair`, `shared_frames`, `rotation_sigma_deg`, `centre_sigma` (in the unit of `square_size`) |
| Pose uncertainty, full | `calibration_acceptance.json` | `extrinsic_uncertainty.pairs["0-1"]`: `rotation_sigma_deg`, `centre_sigma`, 6x6 `covariance` |
| Lens uncertainty | `calibration_report.json` | `lens.cameras["<i>"].sigma_median_widened_px` |
| Reprojection error | `calibration_report.json` | `overall_errors_px` and `per_camera_errors_px["<i>"]`: `n mean median p95 max rms n_gross` |
| Second-capture check | `calibration_report.json` | `validation` (`cameras[]` with `status`, `d2_rotation`, `d2_centre`; `threshold`) |
| Lens for conversion | `lensinfo/<camera>.dsl`, `.png` | input of `ds-msp convert`; named after the camera (`front_left.dsl`); folders `Cam_001`, `Cam_002` give `Cam_000.dsl`, `Cam_001.dsl` |
| Per-camera record | `intrinsics/Cam_001.intrinsics.json` | `model`, `parameter_names`, `parameters`, `stats` |
| One-page text | `evaluation.txt` | same as the terminal summary |
| Everything else | `https://munna-manoj.github.io/DS-MSP/rig/reference/output-files/` | full file list |

The first camera (`camera_0`) is the reference; its `camera_pose_matrix` is the identity. When the
cameras have names other than `Cam_001` ..., each `camera_<i>` also holds its `camera_name`. `intrinsics[].params[].sigma`
is `null` in the runs measured here; use the lens and pose uncertainty above.

## Read them in Python

```python
import json, cv2

fs = cv2.FileStorage("out_a/calibrated_cameras_data.yml", cv2.FILE_STORAGE_READ)
cam = fs.getNode("camera_1")
K = cam.getNode("camera_matrix").mat()
dist = cam.getNode("distortion_vector").mat().ravel()
T = cam.getNode("camera_pose_matrix").mat()
print(fs.getNode("nb_camera").real(), cam.getNode("camera_model").string(), K[0, 0])
print(dist.round(4), T[:3, 3].round(4))

rep = json.load(open("out_a/calibration_report.json"))
print(rep["decision"]["decision"], rep["decision"]["exit_code"], rep["overall_errors_px"]["median"])
```

Real output (5-camera rig):

```console
5.0 radtan 1579.474359572678
[-0.0005  0.0052 -0.0001 -0.     -0.0136] [ 9.918e-01  1.000e-04 -1.628e-01]
PROCEED 0 0.04060898365907382
```

For a ready camera object use `ds_msp.rig.load_camera(path, index)` (see the `ds-msp-python-api` skill).
The distortion vector order is the model's parameter order after `fx fy cx cy`: kb `k1 k2 k3 k4`,
radtan `k1 k2 p1 p2 k3`. The `camera_model` key names the model.

## Check success

`nb_camera` equals the camera count, `camera_model` is what you set, the report's `decision.decision`
is the verdict you saw in the terminal, and `overall_errors_px.median` matches "fit to the images".

## Common errors

- `calibration_refused.json` instead of `calibration_report.json`: a gate set to `refuse` fired.
  Only the `calibration_refused*` files are written; the exit code is 3.
- No `evaluation.txt` and no `decision` key: the run came from a release older than 0.30.0.
  Upgrade to 0.30.0 or later (the `ds-msp-install` skill).
- Units: lengths use the unit of `square_size`. Set `length_unit` so reports show millimetres.
- The pose is camera to reference, not reference to camera. Convention: `https://munna-manoj.github.io/DS-MSP/rig/reference/pose-convention/`.
