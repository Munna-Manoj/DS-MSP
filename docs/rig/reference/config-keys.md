---
description: "Look up rig calibration configuration keys, defaults, accepted values, and per-run overrides."
---

# Config keys

Use a rig configuration to tell the solver where the images are, what the cameras saw and how large the board is. The [image preparation guide](../tutorial/01-install-and-data.md) includes a complete example.

A setting in the file overrides the profile default. A command-line override takes precedence for one run and leaves the file unchanged.

| Override | Syntax |
|---|---|
| One setting | `--set key=value` |
| Several settings | Repeat `--set` for each key. |
| One model per camera | `--set camera_models=ds,ds,kb` for a three-camera rig. Only this setting accepts a comma-separated list. |

The **Studio** label in each row identifies where Studio displays the setting. Basic settings appear on the first screen and expert settings under “more options”. Both use the same solver.

Studio and the tables below use the same configuration schema.

## Settings by task

Begin with **Boards**, **Cameras** and **Images**. The solver jointly adjusts lens parameters (intrinsics), relative camera poses (extrinsics) and board poses unless you fix some of them. This joint fit is called bundle adjustment. A gate specifies how to respond when a check fails.

<details markdown="1">
<summary>Regenerate these tables from the schema</summary>

Use [a source checkout](../../learn/README.md#setup-once) and run `python -m docs_src.rig.reference.config_keys_table` from its root.

{* docs_src/rig/reference/config_keys_table.py *}

</details>

### Boards

| Key | Default | Meaning and accepted values |
|---|---|---|
| `number_x_square` | `5` | Squares along X on each ChArUco board. **Values:** integer. **Studio:** basic. |
| `number_y_square` | `5` | Squares along Y on each ChArUco board. **Values:** integer. **Studio:** basic. |
| `length_square` | `0.04` | Square length used to generate the board (sets the marker geometry). **Values:** number. **Studio:** expert. |
| `length_marker` | `0.03` | Marker length used to generate the board; smaller than length_square. **Values:** number. **Studio:** expert. |
| `number_board` | `1` | Physical boards in the rigid target. **Values:** integer. **Studio:** basic. |
| `boards_index` | `[]` | Marker-id offset of each board; empty means boards 0 to number_board - 1. **Values:** list of integer. **Studio:** expert. |
| `square_size` | `1.0` | Printed square size in your length unit; sets the metric scale of every output. **Values:** number. **Studio:** basic. |
| `length_unit` | `""` | The unit square_size is written in (m, cm or mm); the evaluation then shows millimetres. Empty: lengths stay in that unit. **Values:** \|m\|cm\|mm. **Studio:** basic. |
| `number_x_square_per_board` | `[]` | Per-board squares along X when the boards differ; empty means all equal. **Values:** list of integer. **Studio:** expert. |
| `number_y_square_per_board` | `[]` | Per-board squares along Y when the boards differ. **Values:** list of integer. **Studio:** expert. |
| `square_size_per_board` | `[]` | Per-board square size when the boards differ. **Values:** list of number. **Studio:** expert. |
| `charuco_detector` | `refined` | ChArUco corner detector: standard (OpenCV defaults), refined (re-finds missed markers and refines marker corners; more corners, same fit) or edge (refined, and accepts a corner next to a single marker to recover corners at the image border; it can add mis-detected corners on multi-camera rigs and is meant for a single wide lens with a robust fit). **Values:** standard\|refined\|edge. **Studio:** expert. |
| `charuco_legacy` | true | Detect the ChArUco corner pattern of boards generated before OpenCV 4.7; it only differs on boards with an even number of square rows. **Values:** boolean. **Studio:** expert. |
| `board_file` | `""` | A board.yml written by ds-msp board or Studio's board designer, relative to this file; its rig section sets the board keys. **Values:** string. **Studio:** basic. |
| `charuco_dictionary` | `DICT_6X6_1000` | OpenCV marker dictionary of the ChArUco boards. MC-Calib boards use DICT_6X6_1000; a board printed by ds-msp board names its dictionary on the sheet. **Values:** DICT_4X4_50\|DICT_4X4_100\|DICT_4X4_250\|DICT_4X4_1000\|DICT_5X5_50\|DICT_5X5_100\|DICT_5X5_250\|DICT_5X5_1000\|DICT_6X6_50\|DICT_6X6_100\|DICT_6X6_250\|DICT_6X6_1000\|DICT_7X7_50\|DICT_7X7_100\|DICT_7X7_250\|DICT_7X7_1000\|DICT_ARUCO_ORIGINAL\|DICT_ARUCO_MIP_36h12\|DICT_APRILTAG_16h5\|DICT_APRILTAG_25h9\|DICT_APRILTAG_36h10\|DICT_APRILTAG_36h11. **Studio:** basic. |
| `charuco_dictionary_per_board` | `[]` | Marker dictionary of each board when the boards differ; empty means all use charuco_dictionary. **Values:** list of string. **Studio:** expert. |

### Cameras

| Key | Default | Meaning and accepted values |
|---|---|---|
| `number_camera` | required | Cameras in the rig. Required. **Values:** integer. **Studio:** basic. |
| `camera_models` | `[]` | Lens model per camera; overrides distortion_model when given. **Values:** list of string. **Studio:** basic. |
| `distortion_model` | `0` | MC-Calib lens model for all cameras: 0 = radtan, 1 = kb. **Values:** 0\|1. **Studio:** expert. |
| `distortion_per_camera` | `[]` | MC-Calib lens model per camera (0 or 1). **Values:** list of integer. **Studio:** expert. |
| `camera_names` | `[]` | Your name for each camera, in camera order; every result, report and per-camera file uses it. Empty: the camera folders' names, or the folders a Studio or assistant lineup links. **Values:** list of string. **Studio:** basic. |
| `cam_params_path` | unset | Initial intrinsics file; empty to estimate the lenses from the images. **Values:** string/null. **Studio:** basic. |
| `fix_intrinsic` | false | Hold the intrinsics from cam_params_path fixed and solve only the extrinsics. **Values:** boolean. **Studio:** basic. |

### Images

| Key | Default | Meaning and accepted values |
|---|---|---|
| `root_path` | unset | Folder that holds one subfolder of images per camera. **Values:** string/null. **Studio:** basic. |
| `cam_prefix` | `Cam_` | Camera subfolder prefix; camera 0 is <prefix>001. **Values:** string. **Studio:** basic. |
| `keypoints_path` | unset | Pre-detected keypoints file; empty to detect the boards in the images. **Values:** string/null. **Studio:** expert. |
| `exclude_views` | `[]` | Views to leave out, as cam:frame or cam:frame:board. The camera by its name or its number from 0; the frame by its number as in the result files (`12` or `#12`) or by the name results show for it (`shot_0412 (#12)` or `shot_0412`); a number with leading zeros (`000013`) is a photo's name. Example: `front_left:#12`. **Values:** list of string. **Studio:** expert. |
| `frame_pattern` | unset | Regex whose group 'frame' is the frame number in a file name. **Values:** string/null. **Studio:** expert. |
| `keypoints_pixel_convention` | unset | Pixel convention of a keypoints file; empty to use the file's label. **Values:** string/null. **Studio:** expert. |
| `object_path` | unset | Pre-built target file; empty to build the target from the detections. **Values:** string/null. **Studio:** expert. |

### Solver

| Key | Default | Meaning and accepted values |
|---|---|---|
| `ransac_threshold` | `10.0` | Pixel threshold for dropping a board observation when reject_outliers is on. **Values:** number. **Studio:** expert. |
| `reject_outliers` | false | Hard-drop board observations above ransac_threshold. **Values:** boolean. **Studio:** expert. |
| `number_iterations` | `1000` | Iteration cap of the bundle adjustment. **Values:** integer. **Studio:** expert. |
| `he_approach` | `0` | Hand-eye method: 0 = bootstrapped, 1 = traditional. **Values:** 0\|1. **Studio:** expert. |
| `noise_bound` | `1.0` | Expected corner noise in pixels; also the default lens limit. **Values:** number/null. **Studio:** expert. |
| `structure_mode` | `rigid` | Target refinement: rigid, bend, free or off. bend measures each board's bow; free moves every corner (any number of boards; opt-in, can absorb detector bias, see structure_prior_sigma). **Values:** rigid\|bend\|free\|off. **Studio:** expert. |
| `refine_structure` | false | Legacy: true means structure_mode free. **Values:** boolean. **Studio:** expert. |
| `structure_prior_sigma` | unset | Prior on target shape in target units (free mode). **Values:** number/null. **Studio:** expert. |

### Checks

| Key | Default | Meaning and accepted values |
|---|---|---|
| `profile` | `default` | production sets the strict gates and refuses unknown keys. **Values:** default\|production. **Studio:** basic. |
| `audit_gate` | `warn` | Observability audit: weakly determined directions. **Values:** off\|warn\|refuse. **Studio:** expert. |
| `uncertainty_gate` | `warn` | Extrinsic 1-sigma limits. **Values:** off\|warn\|refuse. **Studio:** expert. |
| `max_rotation_sigma_deg` | unset | Rotation 1-sigma limit per pair, degrees. **Values:** number/null. **Studio:** expert. |
| `max_centre_sigma` | unset | Centre 1-sigma limit per pair, square_size units. **Values:** number/null. **Studio:** expert. |
| `convergence_gate` | `warn` | Final bundle-adjustment stage converged. **Values:** off\|warn\|refuse. **Studio:** expert. |
| `coverage_gate` | `warn` | Share of each camera's corners the fit explains. **Values:** off\|warn\|refuse. **Studio:** expert. |
| `min_camera_coverage` | `0.75` | Lowest allowed share of a camera's corners. **Values:** number. **Studio:** expert. |
| `lens_gate` | `warn` | Per-camera lens 1-sigma in pixels and parameters at a bound. **Values:** off\|warn\|refuse. **Studio:** expert. |
| `max_lens_sigma_px` | unset | Lens limit in pixels; empty to use noise_bound. **Values:** number/null. **Studio:** expert. |
| `validate_config` | `""` | A second capture of the same rig (its calib_param.yml), solved with this run's lenses held fixed to check every camera pose. **Values:** string. **Studio:** basic. |
| `crossval_gate` | `off` | Split cross-validation of each lens on two halves of one capture. Opt-in; a second capture validates a lens better. **Values:** off\|warn\|refuse. **Studio:** expert. |
| `accuracy_gate` | `off` | Refuse when independent ground truth exceeds the accuracy profile limits. **Values:** off\|refuse. **Studio:** expert. |
| `accuracy_profile_path` | unset | Accuracy profile: unit, region of interest, pairs and limits. **Values:** string/null. **Studio:** expert. |
| `report_covariance` | false | Report the parameter covariance. **Values:** boolean. **Studio:** expert. |
| `certify` | false | Compute the rotation certificate. **Values:** boolean. **Studio:** expert. |

### Output

| Key | Default | Meaning and accepted values |
|---|---|---|
| `save_path` | unset | Results folder. **Values:** string/null. **Studio:** basic. |
| `camera_params_file_name` | `""` | Cameras file name; empty for calibrated_cameras_data.yml. **Values:** string. **Studio:** expert. |
| `save_detection` | false | Write images with the detected corners. **Values:** boolean. **Studio:** expert. |
| `save_reprojection` | false | Write images with detected and reprojected corners. **Values:** boolean. **Studio:** expert. |
| `verbose` | true | Print progress while calibrating. **Values:** boolean. **Studio:** expert. |
| `webviewer` | false | Deprecated and ignored: the live 3D view was removed. **Values:** boolean. **Studio:** expert. |

### Exports

| Key | Default | Meaning and accepted values |
|---|---|---|
| `export_ldc` | false | Write a TI LDC mesh for each camera into <save_path>/ldc. **Values:** boolean. **Studio:** basic. |
| `ldc_output_size` | `[]` | Width and height of the corrected image the board outputs; empty uses each camera's size. **Values:** list of integer. **Studio:** expert. |
| `ldc_downsample_factor` | `4` | Mesh node every 2^n output pixels; smaller is more accurate and larger. **Values:** integer. **Studio:** expert. |
| `ldc_balance` | `0.5` | 0 keeps the widest view, 1 crops tightest. **Values:** number. **Studio:** expert. |
| `export_isaac_lut` | false | Write an Isaac Sim lens LUT for each camera into <save_path>/isaac_lut. **Values:** boolean. **Studio:** basic. |
| `isaac_lut_texture_size` | `[]` | LUT texture width and height; empty uses each camera's size. **Values:** list of integer. **Studio:** expert. |


## Image folders and file names

`root_path` holds one folder per camera, named `<cam_prefix><camera + 1, 3 digits>`: with the
default prefix, camera 0 is `Cam_001`. Reports name each camera after its folder (or its entry in
`camera_names`); where a file keys cameras by number, such as `camera_0` in
`calibrated_cameras_data.yml`, the count starts at 0 and the folders at 1.
The folder numbering is the MC-Calib convention (`reconstruct.detect_board_obs_images`).

| Rule | Detail |
|---|---|
| Image files | Every file is judged by its content. PNG, JPEG, BMP and TIFF photos in 8 or 16 bits are used. Notes, cut-off photos and raw or depth data in 32 bits are left out and stated at the start of the run (`detect.photo_set.unreadable`). Files are never moved or changed. |
| Frame number | The digits at the end of the file name: `cam1_frame000007.png` and `cam2_frame000007.png` are both frame 7. Photos of one moment must carry the same number in every camera folder; numbers need not be contiguous. |
| `frame_pattern` | Regex searched in the file name without extension; its group `frame` is the number. `frame_pattern: "img_(?P<frame>\\d+)_cam"` reads 7 from `img_7_cam1.png`. |
| Names without a number | Photos are matched by a part of the names that is exactly the same in every camera, such as a shot number: `shot_4100_aa01.png` goes with `shot_4100_aa01_rgb.png` (`io.frame_keys`). Photos are never matched by their order in the folder, their extension or the nearest time. |
| Two kinds of images of the same moments | For a colour and a depth image in one folder, the kind that shows the board is used if only one does. Otherwise the run stops and names both. |
| Rejected names | Names that do not settle the matching, two photos of one moment in a camera, or a camera that shares no moment with the others. Each stops the run before detection. |
| Shared frames | If no two cameras share a frame number the run stops (`detect.charuco._validate_frame_association`). A camera need not see every frame, but cameras that never see the board together cannot be linked. |
| Image size | One size per camera; sizes may differ between cameras. Mixed sizes inside one camera stop the run. |

The names fix the frame association only; they do not make the exposures simultaneous.

Relative paths in the config resolve against the folder of the config file, not the working
directory (`calib_param.load_config`).

## Reusing detections

To compare solver settings on identical observations, reuse the detected corners and target geometry from a saved run.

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

**Check the pixel convention before reusing corners.** DS-MSP places pixel centres at integer coordinates. Raw OpenCV 4.x ChArUco detections use coordinates half a pixel larger on each axis. The loader subtracts 0.5 px from both coordinates when the file or configuration identifies that convention.

| Input | What to do |
|---|---|
| Labelled `pixel_center` | Read unchanged. |
| Labelled `opencv4_charuco` | Let the loader apply the shift once. |
| Unlabelled, known to contain raw OpenCV 4.x ChArUco coordinates | Set `keypoints_pixel_convention: "opencv4_charuco"`. |
| Unlabelled, origin unknown | The loader warns and reads the coordinates unchanged by default. Detect the corners again from the source images to establish the convention. |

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

### Hold some lenses, estimate the rest

`fix_intrinsic_per_camera` lists one `0` or `1` per camera, in camera order. A camera marked `1`
keeps its `cam_params_path` lens exactly; the rows marked `true` in the table above apply to it.
A camera marked `0` follows the `false` rows and is estimated with the rig in the same solve.
For example, `fix_intrinsic_per_camera: [1, 0, 0]` holds the first camera's lens and estimates
the other two. `--set fix_intrinsic_per_camera=1,0,0` and `--fix-intrinsics-cams front`
(camera names or numbers from 0) set it for one run.

| Condition | Result |
|---|---|
| The list length differs from `number_camera` | Error. |
| An entry other than `0` or `1` | Error. |
| `fix_intrinsic: true` and a `0` in the list | Error. `fix_intrinsic: true` already holds every lens. |
| Every entry `1` | The same as `fix_intrinsic: true`. |
| Every entry `0`, or the list empty | The same as `fix_intrinsic: false`. |
| Some lenses held | The lens and split checks judge the estimated lenses only. The lens consistency check frees the held lenses once. `calibration_acceptance.json` lists them as `fixed_intrinsics`. |

## Target structure

`structure_mode` sets how far the target may differ from the printed board.

| Mode | Effect |
|---|---|
| `rigid` | Each board keeps its printed shape; board poses inside the target are refined with the cameras. |
| `bend` | Adds a three-parameter bow per board. The fitted bow is reported under `diagnostics.board_flatness` in `calibration_acceptance.json`. |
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

The comparison asks whether each camera’s change is large relative to the estimated uncertainty of both captures. Agreement checks repeatability; it does not prove physical accuracy.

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

The validation behaviors are covered by the validation tests in `tests/rig/test_decision.py`
(FR-RIG-039). See [Decision and reasons](decision.md) for how the reasons determine the
overall decision.
