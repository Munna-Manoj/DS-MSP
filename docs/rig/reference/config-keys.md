---
description: "Look up rig calibration configuration keys, defaults, accepted values, and per-run overrides."
---

# Config keys

Every key of the rig `calib_param.yml`. Set a key in the file, or override it for one run with `--set key=value`. A key that is absent takes the default shown.

Two notes on `--set`:

- It is repeatable.
- Only `camera_models` takes a comma-separated list: `--set camera_models=ds,ds,kb`.

*Level* is the section of the Studio form that shows the key: `basic` is on the first screen,
`expert` is behind "more options". It does not change behaviour.

The tables below are generated from the shipped schema, `ds_msp.rig.config_schema.PROPERTIES`
(the same schema the Studio forms use):

Generator (run `python -m docs_src.rig.reference.config_keys_table` to reprint):

{* docs_src/rig/reference/config_keys_table.py *}

### Boards

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `number_x_square` | integer | `5` | basic | Squares along X on each ChArUco board. |
| `number_y_square` | integer | `5` | basic | Squares along Y on each ChArUco board. |
| `length_square` | number | `0.04` | expert | Square length used to generate the board (sets the marker geometry). |
| `length_marker` | number | `0.03` | expert | Marker length used to generate the board; smaller than length_square. |
| `number_board` | integer | `1` | basic | Physical boards in the rigid target. |
| `boards_index` | list of integer | `[]` | expert | Marker-id offset of each board; empty means boards 0 to number_board - 1. |
| `square_size` | number | `1.0` | basic | Printed square size in your length unit; sets the metric scale of every output. |
| `length_unit` | m\|cm\|mm | `""` | basic | The unit square_size is written in (m, cm or mm); the evaluation then shows millimetres. Empty: lengths stay in that unit. |
| `number_x_square_per_board` | list of integer | `[]` | expert | Per-board squares along X when the boards differ; empty means all equal. |
| `number_y_square_per_board` | list of integer | `[]` | expert | Per-board squares along Y when the boards differ. |
| `square_size_per_board` | list of number | `[]` | expert | Per-board square size when the boards differ. |
| `charuco_detector` | standard\|refined\|edge | `refined` | expert | ChArUco corner detector: standard (OpenCV defaults), refined (re-finds missed markers and refines marker corners; more corners, same fit) or edge (refined, and accepts a corner next to a single marker to recover corners at the image border; it can add mis-detected corners on multi-camera rigs and is meant for a single wide lens with a robust fit). |
| `charuco_legacy` | boolean | true | expert | Detect the ChArUco corner pattern of boards generated before OpenCV 4.7; it only differs on boards with an even number of square rows. |

### Cameras

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `number_camera` | integer | required | basic | Cameras in the rig. Required. |
| `camera_models` | list of string | `[]` | basic | Lens model per camera; overrides distortion_model when given. |
| `distortion_model` | 0\|1 | `0` | expert | MC-Calib lens model for all cameras: 0 = radtan, 1 = kb. |
| `distortion_per_camera` | list of integer | `[]` | expert | MC-Calib lens model per camera (0 or 1). |
| `cam_params_path` | string/null | unset | basic | Initial intrinsics file; empty to estimate the lenses from the images. |
| `fix_intrinsic` | boolean | false | basic | Hold the intrinsics from cam_params_path fixed and solve only the extrinsics. |

### Images

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `root_path` | string/null | unset | basic | Folder that holds one subfolder of images per camera. |
| `cam_prefix` | string | `Cam_` | basic | Camera subfolder prefix; camera 0 is <prefix>001. |
| `keypoints_path` | string/null | unset | expert | Pre-detected keypoints file; empty to detect the boards in the images. |
| `exclude_views` | list of string | `[]` | expert | Views to leave out, as cam:frame or cam:frame:board (camera counted from 0; frame and board numbers as in the result files). |
| `frame_pattern` | string/null | unset | expert | Regex whose group 'frame' is the frame number in a file name. |
| `keypoints_pixel_convention` | string/null | unset | expert | Pixel convention of a keypoints file; empty to use the file's label. |
| `object_path` | string/null | unset | expert | Pre-built target file; empty to build the target from the detections. |

### Solver

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `ransac_threshold` | number | `10.0` | expert | Pixel threshold for dropping a board observation when reject_outliers is on. |
| `reject_outliers` | boolean | false | expert | Hard-drop board observations above ransac_threshold. |
| `number_iterations` | integer | `1000` | expert | Iteration cap of the bundle adjustment. |
| `he_approach` | 0\|1 | `0` | expert | Hand-eye method: 0 = bootstrapped, 1 = traditional. |
| `noise_bound` | number/null | `1.0` | expert | Expected corner noise in pixels; also the default lens limit. |
| `structure_mode` | rigid\|bend\|free\|off | `rigid` | expert | Target refinement: rigid, bend, free or off. bend measures each board's bow; free moves every corner (any number of boards; opt-in, can absorb detector bias, see structure_prior_sigma). |
| `refine_structure` | boolean | false | expert | Legacy: true means structure_mode free. |
| `structure_prior_sigma` | number/null | unset | expert | Prior on target shape in target units (free mode). |

### Checks

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `profile` | default\|production | `default` | basic | production sets the strict gates and refuses unknown keys. |
| `audit_gate` | off\|warn\|refuse | `warn` | expert | Observability audit: weakly determined directions. |
| `uncertainty_gate` | off\|warn\|refuse | `warn` | expert | Extrinsic 1-sigma limits. |
| `max_rotation_sigma_deg` | number/null | unset | expert | Rotation 1-sigma limit per pair, degrees. |
| `max_centre_sigma` | number/null | unset | expert | Centre 1-sigma limit per pair, square_size units. |
| `convergence_gate` | off\|warn\|refuse | `warn` | expert | Final bundle-adjustment stage converged. |
| `coverage_gate` | off\|warn\|refuse | `warn` | expert | Share of each camera's corners the fit explains. |
| `min_camera_coverage` | number | `0.75` | expert | Lowest allowed share of a camera's corners. |
| `lens_gate` | off\|warn\|refuse | `warn` | expert | Per-camera lens 1-sigma in pixels and parameters at a bound. |
| `max_lens_sigma_px` | number/null | unset | expert | Lens limit in pixels; empty to use noise_bound. |
| `validate_config` | string | `""` | basic | A second capture of the same rig (its calib_param.yml), solved with this run's lenses held fixed to check every camera pose. |
| `crossval_gate` | off\|warn\|refuse | `off` | expert | Split cross-validation of each lens on two halves of one capture. Opt-in; a second capture validates a lens better. |
| `accuracy_gate` | off\|refuse | `off` | expert | Refuse when independent ground truth exceeds the accuracy profile limits. |
| `accuracy_profile_path` | string/null | unset | expert | Accuracy profile: unit, region of interest, pairs and limits. |
| `report_covariance` | boolean | false | expert | Report the parameter covariance. |
| `certify` | boolean | false | expert | Compute the rotation certificate. |

### Output

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `save_path` | string/null | unset | basic | Results folder. |
| `camera_params_file_name` | string | `""` | expert | Cameras file name; empty for calibrated_cameras_data.yml. |
| `save_detection` | boolean | false | expert | Write images with the detected corners. |
| `save_reprojection` | boolean | false | expert | Write images with detected and reprojected corners. |
| `verbose` | boolean | true | expert | Print progress while calibrating. |
| `webviewer` | boolean | false | expert | Deprecated and ignored: the live 3D view was removed. `true` prints a warning. |

### Exports

| Key | Type | Default | Level | Meaning |
|---|---|---|---|---|
| `export_ldc` | boolean | false | basic | Write a TI LDC mesh for each camera into <save_path>/ldc. |
| `ldc_output_size` | list of integer | `[]` | expert | Width and height of the corrected image the board outputs; empty uses each camera's size. |
| `ldc_downsample_factor` | integer | `4` | expert | Mesh node every 2^n output pixels; smaller is more accurate and larger. |
| `ldc_balance` | number | `0.5` | expert | 0 keeps the widest view, 1 crops tightest. |
| `export_isaac_lut` | boolean | false | basic | Write an Isaac Sim lens LUT for each camera into <save_path>/isaac_lut. |
| `isaac_lut_texture_size` | list of integer | `[]` | expert | LUT texture width and height; empty uses each camera's size. |

## Image folders and file names

`root_path` holds one folder per camera, named `<cam_prefix><camera + 1, 3 digits>`: with the
default prefix, camera 0 is `Cam_001`. Cameras are counted from 0 in every result, folders from 1.
The folder numbering is the MC-Calib convention (`reconstruct.detect_board_obs_images`).

| Rule | Detail |
|---|---|
| Image formats | `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff` (`reconstruct._IMG_EXT`). |
| Frame number | The digits at the end of the file name: `cam1_frame000007.png` and `cam2_frame000007.png` are both frame 7. Photos of one moment must carry the same number in every camera folder; numbers need not be contiguous. |
| `frame_pattern` | Regex searched in the file name without extension; its group `frame` is the number. `frame_pattern: "img_(?P<frame>\\d+)_cam"` reads 7 from `img_7_cam1.png`. |
| Rejected names | No trailing number, a timestamp such as `1697551234.123456.png`, a name ending in a camera id (`img_7_cam1.png` without `frame_pattern`), or two files with one frame number in a camera. Each stops the run before detection (`detect.charuco._frame_id_from_name`). |
| Shared frames | If no two cameras share a frame number the run stops (`_validate_frame_association`). A camera need not see every frame, but cameras that never see the board together cannot be linked. |
| Image size | One size per camera; sizes may differ between cameras. Mixed sizes inside one camera stop the run. |

The names fix the frame association only; they do not make the exposures simultaneous.

Relative paths in the config resolve against the folder of the config file, not the working
directory (`calib_param.load_config`).

## Reusing detections

Detection is the slow step. Any run with a `save_path` writes `detected_keypoints_data.yml` and
`calibrated_objects_data.yml`; a later run can read them instead of the images.

| Goal | Keys |
|---|---|
| Skip detection | `keypoints_path` = the saved `detected_keypoints_data.yml`, `root_path: "None"`. |
| Keep the target identical (multi-board) | also `object_path` = the saved `calibrated_objects_data.yml`. |
| Both unset | The run stops with `config has neither keypoints_path nor root_path`. |

A `calibrated_objects_data.yml` in the same folder as `keypoints_path` is loaded even without `object_path`. The run then prints a warning and does not rebuild the target (`calib_param._try_load_object`).

Three practical points:

- To compare settings that change the target, copy the keypoints file to an empty folder first.
- The file schema is MC-Calib's, so files from either tool are read by the other.
- `ds_msp/rig/configs/calib_param.keypoints.template.yml` is a ready config.

**Pixel convention.** Corners are stored with integer coordinates at pixel centres (`pixel_center`). OpenCV 4.x ChArUco corners come out 0.5 px high, so DS-MSP shifts them by -0.5 px.

A keypoints file without a `pixel_convention` label is read unchanged, with a warning. If it was written by an earlier release from OpenCV 4.x, do one of these (`io.mccalib.keypoint_pixel_shift`):

- Set `keypoints_pixel_convention: "opencv4_charuco"`.
- Re-detect the corners.

## Initial intrinsics

`cam_params_path` names a file in the schema of `calibrated_cameras_data.yml`, with a `camera_model` per camera. `--init-intrinsics` writes a template.

What happens per camera (`calib_param._resolve_init_intrinsics`):

| `cam_params_path` | `fix_intrinsic` | Result |
|---|---|---|
| unset | `false` | Every camera starts from scratch. |
| unset | `true` | Error: nothing to hold fixed. |
| camera missing from the file | `false` | That camera starts from scratch (warning). |
| camera missing from the file | `true` | Error. |
| model equals the chosen model | either | Used as given; held if `fix_intrinsic` is `true`. |
| model differs from the chosen model | `false` | Warning; the same lens is converted into the chosen model, then refined. |
| model differs from the chosen model | `true` | Error: set `camera_models` to the model in the file. |

Fixed intrinsics keep every parameter, so the bundle adjustment changes only poses; the lens must
already be good. See [lens information and frame-pose recovery](../../learn/rig_intrinsics_and_pose_recovery.md).

## Target structure

`structure_mode` sets how far the target may differ from the printed board.

| Mode | Effect |
|---|---|
| `rigid` | Each board keeps its printed shape; board poses inside the target are refined with the cameras. |
| `bend` | Adds a three-parameter bow per board. The only mode that acts on a one-board target; the measured bow is reported under `diagnostics.board_flatness` in `calibration_acceptance.json`. |
| `free` | Moves every target point; can absorb detector bias. `structure_prior_sigma` adds a Gaussian prior in target length units (`0.1` is 0.1 mm when `square_size` is in mm), weighted at the corner noise. |
| `off` | Keeps the averaged PnP inter-board poses. |

`refine_structure: true` is the old spelling of `free`.

## Notes on defaults

| Key | Note | Source |
|---|---|---|
| `camera_models` | When empty, every camera uses `radtan` (`distortion_model: 0`). | `calib_param.load_config` |
| `profile: production` | Replaces the defaults of five keys (see [Gates and profiles](gates-profiles.md)) unless the file or `--set` names that key, and turns an unknown key into an error. | `calib_param._PRODUCTION`, `_config_key_warnings` |
| `noise_bound` | Pixel noise assumed for a corner. It sets the coverage band (3.03 x `noise_bound`) and, when `max_lens_sigma_px` is unset, the lens limit. | `pipeline.calibrate_scenario` |

## Values the loader rejects

`load_config` raises `ValueError` (the run does not start) for:

| Condition | Message starts with |
|---|---|
| `profile` not `default` or `production` | `profile must be default or production` |
| a gate not `off`/`warn`/`refuse` (`accuracy_gate`: `off`/`refuse`) | `<gate> must be off, warn or refuse` |
| `max_rotation_sigma_deg`, `max_centre_sigma`, `max_lens_sigma_px` set and not a positive finite number | `<key> must be positive` |
| `uncertainty_gate: refuse` (also implied by `profile: production`) without both `max_rotation_sigma_deg` and `max_centre_sigma` | `uncertainty_gate: refuse (and profile: production) needs ...` |
| `min_camera_coverage` outside 0..1 | `min_camera_coverage must be between 0 and 1` |
| `structure_prior_sigma` not a positive finite number | `structure_prior_sigma must be positive ...` |
| `ldc_downsample_factor` outside 0..7 | `ldc_downsample_factor must be between 0 and 7` |
| `ldc_balance` outside 0..1 | `ldc_balance must be between 0 and 1` |
| `export_ldc` or `export_isaac_lut` true with no `save_path` | `export_ldc and export_isaac_lut write into save_path; set save_path` |
| `boards_index` length differs from `number_board` | `boards_index has N entries but number_board is M` |
| unknown key with `profile: production` | `unknown config key ... (profile: production refuses unknown keys)` |

Unknown keys under `profile: default` only produce a warning, and a `config_warning` reason in the [decision](decision.md). So do these MC-Calib keys under either profile (`calib_param._IGNORED_MCCALIB_KEYS`):

- `refine_corner`
- `min_perc_pts`
- `quaternion_averaging`
- `camera_board_poses_index`
- `board_poses_file_name`
- `enable_rigidity_check`
- `rigidity_threshold`
- `fix_intrinsic_per_camera`
- `resolution_x`, `resolution_y`
- `resolution_x_per_board`, `resolution_y_per_board`

## `validate_config`

Path to the `calib_param.yml` of a second capture of the same rig. After the main solve is
accepted, DS-MSP solves the second capture with this run's lenses held fixed
(`<save_path>/calibrated_cameras_data.yml`) and compares every camera pose with the main
solution (`calib_param._validate_on_second_session`).

| Rule | Value |
|---|---|
| Needs | `save_path` set (`ValueError` otherwise) |
| Skipped | when the main run was refused |
| Second-run overrides | `fix_intrinsic: true`, `audit_gate: off`, `lens_gate: off`, `crossval_gate: off`, `uncertainty_gate: warn`, `profile: default`, `save_path: <save_path>/validation/` |
| Recorded in | `calibration_acceptance.json` -> `validation` |

`validate.compare_sessions` compares each non-reference camera's rotation and centre
separately, using the Mahalanobis distance squared under the sum of both sessions'
covariances. Either distance exceeding the threshold makes that camera's result `fail`.

`validate.pose_threshold` uses Hotelling T² with the smaller session's frame count and
Bonferroni correction over both tests per expected camera (`FAMILY_ALPHA = 0.01`). If the
frame count is unknown, it uses chi-square with 3 degrees of freedom instead.

The threshold therefore depends on the capture and camera count; it is not a fixed 16.266.
The comparison records `unknown` when either covariance is unavailable or unusable, or too
few frames are available to calculate the threshold.

| Comparison result | Decision reason (`decision._validation_reasons`) |
|---|---|
| Any camera has `fail` | `validation_disagrees` (block). |
| Any camera is `unknown`, or `missing` from one solution | `validation_incomplete` (caution). |
| Every expected camera is checked and passes | `validated` (info). |
| Second capture's own decision is `DO_NOT_USE` | Adds `validation_session_unusable` (caution), even if the compared poses agree. |
| `validate_config` is unset | `not_validated` (info). |

These behaviors are covered by the validation tests in `tests/rig/test_decision.py`
(FR-RIG-039). See [Decision and reasons](decision.md) for how the reasons determine the
overall decision.
