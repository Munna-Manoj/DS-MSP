---
description: "Understand the direction, coordinate frames, and matrix layout of rig calibration poses and transforms."
---

# Pose convention

Use this reference when loading camera poses into Python, a robot, or a viewer. A pose describes a camera’s position and orientation relative to a coordinate frame.

In DS-MSP’s notation, `T_destination_source` maps points **from the source frame into the destination frame**. Thus `T_c_ref` maps reference-camera coordinates into camera `c`; the saved YAML uses the inverse direction.

| Name | Maps | Where it appears |
|---|---|---|
| `T_c_g` (also `T_c_ref`) | reference -> camera: `X_cam = T_c_g @ X_ref` | `RigState.T_c_g` in code; `T_c_ref` in `calibration_report.json` -> `extrinsics[*]` |
| `T_ref_c = inv(T_c_ref)` | **camera -> reference**: `X_ref = T_ref_c @ X_cam` | `calibrated_cameras_data.yml` -> `camera_<i>/camera_pose_matrix`; `extrinsics[*].T_ref_c` |

The transforms are 4 × 4 matrices. In the equations above, `X` is a homogeneous point `[x, y, z, 1]`; for a three-component point, use `R @ X + t` with the matrix’s rotation and translation blocks.

Derived quantities in the report are all camera -> reference:

| Field (`extrinsics[*]` in `calibration_report.json`) | Definition |
|---|---|
| `center_in_ref` | Camera centre in the reference frame: translation of `T_ref_c` (`-R.T @ t` of `T_c_ref`). |
| `baseline` | Norm of `center_in_ref`. |
| `rot_deg`, `rot_axis` | Angle (degrees) and unit axis of the rotation of `T_ref_c` (`so3_log`). Zero axis for the reference camera. |
| `pose_convention` | The string "camera -> reference (orientation and centre of the camera in the reference camera frame)". |

The YAML pose is written as `inv(T_c_g[c])` (`io.mccalib.save_mccalib_cameras`). Four facts go with it:

- It equals `T_ref_c` because the reference camera's `T_c_g` is the identity (measured on a 3-camera run: maximum deviation 0.0).
- The reference camera is `RigState.ref_cam_id`: the first camera of the first camera group (`calibrate.py:613`).
- Lengths are in the unit of `square_size`.
- Report rotations are in degrees.

<span id="check-it"></span>

## Verify the saved transform

From [a source checkout](../../learn/README.md#setup-once), run this synthetic example; it needs no captured images. Build a two-camera rig, ask the report code for the extrinsics, write the camera YAML and read
`camera_pose_matrix` back:

{* docs_src/rig/reference/pose_convention.py *}

<div class="termy">

```console
$ python -m docs_src.rig.reference.pose_convention
T_ref_c == YAML camera_pose_matrix: True
T_ref_c == inv(T_c_ref): True
centre_in_ref == YAML translation: True
centre_in_ref = [0.2744, -0.0296, 0.1278]
```

</div>

`_extrinsics_data` is private to `ds_msp.rig.report`; the snippet uses it because it is exactly
the function that fills the report.
