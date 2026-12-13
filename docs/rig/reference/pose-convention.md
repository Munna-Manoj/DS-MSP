---
description: "Understand the direction, coordinate frames, and matrix layout of rig calibration poses and transforms."
---

# Pose convention

The saved camera pose maps a point from that camera’s coordinates into the reference camera’s coordinates. To project a point in the reference frame, first apply the inverse transform, then project with the destination camera’s lens model.

<details class="field-guide" markdown="1">
<summary>Check a transform against a visible target</summary>

Orbit the pair and find the left origin and gold right center. Compare the two estimates of the board origin in a common frame. Transform a point with translation and a direction with rotation alone.

<div data-field="extrinsics"></div>

</details>

Read the destination first and the source second in each matrix name. In the table, **ref** means the reference camera and **c** means the individual camera. The report includes both directions.

| Task | Matrix | Location |
|---|---|---|
| Place the camera in the rig | `T_ref_c` | Report `extrinsics[*].T_ref_c` or YAML `camera_<i>/camera_pose_matrix` |
| Express a rig point in the camera frame | `T_c_ref` | Report `extrinsics[*].T_c_ref` or Python `RigState.T_c_g` |

The two 4 × 4 matrices are inverses. Append a fourth coordinate of 1 to a point and multiply the resulting column by the matrix for the required direction. Applying the other matrix should return the original point.

For a direction, use a fourth coordinate of 0. Moving the origin changes a point’s coordinates but leaves a direction unchanged.

The report expresses the camera centre and orientation in the reference frame. The baseline is the distance from the reference camera’s centre.

| Field (`extrinsics[*]` in `calibration_report.json`) | Definition |
|---|---|
| `center_in_ref` | Camera centre in the reference frame, given by the first three entries in the last column of `T_ref_c`. |
| `baseline` | Distance between the two camera centres in the same units as the board square size. |
| `rot_deg`, `rot_axis` | Angle (degrees) and unit axis of the rotation of `T_ref_c` (`so3_log`). Zero axis for the reference camera. |
| `pose_convention` | The string "camera -> reference (orientation and centre of the camera in the reference camera frame)". |

The solver uses the first camera in its first camera group as the reference. Its transform is the identity. The saved pose is the inverse of the solver’s reference-to-camera transform. Lengths use the unit of the board square size, and the report lists rotations in degrees.

<span id="check-it"></span>

## Verify the saved transform

Run the synthetic two-camera example from [a source checkout](../../learn/README.md#setup-once). It compares the report with a saved and reloaded YAML pose. No images are required.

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

All three comparisons should return true. The example uses the report generator’s private helper to reproduce its output. In application code, read the saved report fields directly.
