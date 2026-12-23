# External Interfaces `[IFC]`

> The public API surface and external file formats DS-MSP commits to (ISO/IEC/IEEE 29148 §9.4). These
> are the seams other software depends on; changes to them follow the change & release process
> ([../management/CHANGE_RELEASE_MGMT.md](../management/CHANGE_RELEASE_MGMT.md)) and Conventional
> Commits (a breaking change → major version).

| ID | Interface | Kind | Surface | Realized by | Reqs |
|----|-----------|------|---------|-------------|------|
| IFC-01 | `CameraModel` protocol | Python API | `project`, `unproject`, `project_jacobian`, (de)serialize | `ds_msp/core/contracts.py`, `ds_msp/models/*` | FR-MODEL-001..005 |
| IFC-02 | Single-camera calibration | Python API | `calibrate(model_cls, dataset, …) → params, poses, residuals` | `ds_msp/calib` | FR-CALIB-001..003 |
| IFC-03 | Rig calibration | Python API | rig scenario → intrinsics + extrinsics + object poses | `ds_msp/rig` | FR-RIG-001 |
| IFC-04 | Data containers | Python API | `Observation`, `BoardObs`, `Object3D`, `RigState`, `CalibDataset` | `ds_msp/data` | FR-CALIB-*, FR-RIG-001 |
| IFC-05 | Model conversion / autoselect | Python API | convert params between any two models; pick best-fitting | `ds_msp/adapt` | FR-ADAPT-001..002 |
| IFC-06 | Interop file formats | File I/O | Kalibr camchain YAML, COLMAP, nerfstudio `transforms.json`, MC-Calib; one reader that lists and loads the cameras of any of them | `ds_msp/io`, `ds_msp/io/camera_file.py` | FR-IO-001..005 |
| IFC-07 | OpenCV-compatible API | Python API | drop-in `cv`-style calls for wide-FOV models | `ds_msp/cv.py` | FR-INTEROP-001 |
| IFC-08 | TI Jacinto LDC export | File I/O + CLI | distortion-correction mesh for hardware rectification, from any `CameraModel`; mesh file and JSON record; `ds-msp ldc`, `ds-msp-ldc`, `ds-msp export` | `ds_msp/ldc.py`, `ds_msp/ldc_cli.py`, `ds_msp/exports.py`, `ds_msp/export_cli.py` | FR-INTEROP-002, FR-INTEROP-004, FR-INTEROP-005 |
| IFC-09 | Model-agnostic pose operations | Python API | `solve_pnp`, recommended `solve_pnp_robust`, compatibility `solve_pnp_ransac` over any central `CameraModel` | `ds_msp/ops/pose.py`, `ds_msp/model.py` | FR-OPS-003 |
| IFC-10 | Isaac Sim camera LUT export | File I/O + CLI | `OmniLensDistortionLutAPI` EXRs, manifest, Camera USDA | `ds_msp/isaac_sim`, `ds-msp lut`, `ds-msp export` | FR-INTEROP-003, FR-INTEROP-005 |
| IFC-11 | Rig run manifest | File I/O + CLI | strict-JSON `calibration_manifest.json`: hashes of the photos the run read, and the other files of the camera folders with the reason each was left out (`inputs.left_out`); immutable-input verification and replay into a new output directory | `ds_msp/rig/provenance.py`, `tools/replay_rig_manifest.py` | NFR-REPRO-002 |
| IFC-12 | Rig accuracy profile and report | File I/O + Python API + CLI | strict versioned profile JSON; schema-versioned all-pair SE(3), exact ROI displacement, and explicit evaluation status in `calibration_report.json` | `ds_msp/rig/accuracy.py`, `ds_msp/rig/report.py`, `ds-msp-calibrate-rig --init-accuracy-profile` | FR-RIG-024 |
| IFC-13 | DS-MSP Studio | CLI + HTTP JSON API | `ds-msp studio --root DIR` / `--open DIR`, `ds-msp-calibrate-rig --studio`; `GET /api/runs`, `/api/run?id=`, `/api/run/diagnostics?id=&cam=`, `/api/run/file?id=&name=`, `/api/schema/rig-config`; `POST /api/jobs` takes `again` and answers 409 with `already` (the earlier result) when the photos were already calibrated with these settings; run document schema `ds-msp-studio-run` v1 | `ds_msp/studio`, `ds_msp/rig/config_schema.py`, `ds_msp/rig/cli.py`, `web/` | FR-UI-001..006, FR-UI-029..032 |
| IFC-14 | Assistant interface | CLI + MCP (JSON-RPC 2.0 on stdio) | `ds-msp mcp` with the tools `inspect_photos`, `calibrate_rig`, `calibrate_camera`, `job_status`, `read_result`, `convert_lens`, `export`, `lookup`; the calibration tools take `again` and answer `state: already_calibrated`; `ds-msp agent install|uninstall claude|codex|gemini|all`; Agent Skills in `ds_msp/agent/skills` | `ds_msp/agent`, `ds_msp/cli.py` | FR-AGENT-001 |
| IFC-15 | Results ledger | File I/O + CLI | `capture_key.json` in each result folder (`key`, `folder`, `kind`, `exit_code`, `decision`, `created_utc`; the key hashes a key document of format 1); one JSON file per key in the ledger folder (`DS_MSP_LEDGER`, `off`); `--again` on `ds-msp-calibrate-rig --config` and `ds-msp-calibrate`; exit 1 with `ResultExists` for an output folder that holds a result | `ds_msp/io/results_ledger.py`, `ds_msp/rig/results_key.py`, `ds_msp/rig/cli.py`, `ds_msp/calib/cli.py` | FR-RIG-044 |
| IFC-16 | Printable boards | Python, CLI and Studio | Metric PDF, SVG and calibration settings | `ds_msp/boards`, `ds_msp/studio/printing.py` | FR-BOARDS-001 |
| IFC-17 | Rig run stages | Python API | `ds_msp.rig.engine`: `Stage` (`name`, `run(ctx)`), `RunContext`, `SolveOptions`, `register`, `get`, `swapped`, `replace_stage`, `insert_after`, `insert_before`, `run_stages`, `default_solve_stages`, `default_check_stages`, `default_output_stages`, `default_scenario_stages`; `calibrate_rig(..., stages=)` and `calibrate_scenario(..., stages=)` | `ds_msp/rig/engine`, `ds_msp/rig/calibrate.py`, `ds_msp/rig/pipeline.py` | NFR-ARCH-004 |

## Stability & conventions

- **Arrays:** NumPy `float64`; points `(N,3)`, pixels `(N,2)`, bearings unit-norm `(N,3)`; a boolean
  `valid`/visibility mask accompanies projections. Shapes and dtypes are part of the contract and are
  CI-checked (`tests/contract/test_camera_model_contract.py`).
- **The contract seam (IFC-01)** is the central interface: every capability and pipeline depends on
  the protocol, never on a concrete model class ([ADR-0002](../architecture/decisions/ADR-0002-protocol-camera-models.md)).
- **File formats (IFC-06, IFC-08, IFC-10, IFC-11, IFC-12)** are external contracts with third-party tools; their round-trip
  fidelity is verified by the `io` test suite. Treat any change as potentially breaking.
- **Versioning:** the public surface follows SemVer via Conventional Commits + release-please; a
  breaking change to any interface above requires a major bump and a note in `CHANGELOG.md`.

## Numeric frame IDs in MC-Calib exports (IFC-06)

Frame IDs identify observations; source filenames remain strings in `frame_paths`.
Reprojection `frame_list` matrices use int32 when every ID fits that type, and
float64 otherwise because OpenCV FileStorage matrices cannot store int64.
Numeric sequences likewise write larger IDs as explicit doubles. IDs within
`[-2**53, 2**53]` are preserved exactly; IDs outside that range raise `ValueError`
instead of silently rounding. Map larger capture identifiers to compact indices
before export. Third-party readers that require int32 also need compact indices.
Diagnostic residual arrays retain frame provenance as int64 (FR-RIG-031).

## Camera names in MC-Calib exports (IFC-06)

A rig run writes a `camera_name` string into each `camera_<i>` of
`calibrated_cameras_data.yml`: the user's name for the camera (FR-RIG-043). The key is
added; no key is renamed or removed, and a reader that looks keys up by name, as OpenCV
FileStorage does, is unaffected. `camera_<i>` keeps the number the run used. DS-MSP's readers
load a camera by this name or by its number; a file without names, such as MC-Calib's own,
loads by number as before.

## Internal (non-public) seams

`core`, `geometry`, `detect`, and the `*_math` modules are **internal**: useful to contributors but
not part of the stability promise. Depend on them at your own risk; they may change within a minor
release. The layering rules that keep these internal are enforced per
[ARCHITECTURE.md](../architecture/ARCHITECTURE.md) §5.

Calibration measurement extensions (FR-CALIB-009, FR-RIG-025): observation containers accept
optional finite symmetric positive-definite `(N,2,2)` pixel covariances. Solvers whiten both
residuals and Jacobians, while reports retain pixel units. MC-Calib keypoint caches carry these
in an optional parallel `pixel_covariances` sequence, and a top-level `pixel_convention`
(`pixel_center`; readers accept `keypoints_pixel_convention: opencv4_charuco` to migrate
unlabeled caches written by earlier DS-MSP on OpenCV 4.x). Rig configuration adds
`structure_mode` (`rigid` default, `bend`, `free`, `off`; legacy `refine_structure: true` means
`free`; `bend` is the one mode that also acts on a single-board target), `structure_prior_sigma` (target units, free mode), `frame_pattern` (regex with a
`frame` group), `accuracy_gate` (`off` or `refuse`), `uncertainty_gate` (`off`, `warn`, `refuse`)
with `max_rotation_sigma_deg` / `max_centre_sigma`, `convergence_gate` (`off`, `warn`,
`refuse`; judges the final BA stage), `coverage_gate` (`off`, `warn`, `refuse`) with
`min_camera_coverage` (default 0.75; the share of each camera's corners within the GNC-TLS inlier
band), `reject_outliers`, `exclude_views` (a list of `cam:frame` or `cam:frame:board` entries left
out before the target is built; `acceptance.json` records those that matched as `excluded_views`), `lens_gate` and `crossval_gate` (`off`, `warn`, `refuse`; `crossval_gate` is `off`
by default and under production) with
`max_lens_sigma_px` (default `noise_bound`, else 1 px), and `profile`
(`default` or `production`; production sets the audit, uncertainty, convergence and lens gates to
`refuse`). MC-Calib `boards_index` sets marker-id offsets. Unknown keys warn
(production refuses them). Refusal gates run before calibration export, and
`calibration_acceptance.json` records the physical acceptance status, per-pair extrinsic 1σ,
each BA stage's solver termination status, front-end fallbacks, hand-eye links, the rejection
ledger, config warnings, the observability audit's findings (`observability`), each camera's lens
1σ in pixels with the parameters left at an optimizer bound (`lens`), and the block-split
frame cross-validation of each lens (`crossval`), plus `diagnostics`: per-camera outlier shares (`outliers`), per-board flatness in target units (`board_flatness`) and the paths of `diagnostics/residuals.npz` (signed residual per observed corner) and `diagnostics/lens_sigma.npz` (each camera's 24x18 lens 1σ grid; FR-RIG-031). A numerical failure in any BA stage always refuses export. Filename-based rig ingestion first leaves out files the
detector cannot decode, judged by content (notes, cut-off photos, 32-bit raw or depth images), and states them on stderr. Photos get their frame
number from `frame_pattern`, else from the trailing frame number, else from a part of the names the
cameras share exactly, such as a shot number. It rejects two usable photos of one moment in a
camera, names that do not settle the pairing, and a camera that shares no moment with the others.


## Rig initialization and support diagnostics (IFC-03)

Complete `init_cameras` / `cam_params_path` models initialize PnP directly; only
missing cameras are calibrated from scratch. `fix_intrinsics=True` (configuration
`fix_intrinsic: true`) requires every observed camera and holds its full parameter
vector. `fix_intrinsics=[ids]` (configuration `fix_intrinsic_per_camera: [1, 0, ...]`, CLI
`--fix-intrinsics-cams`) holds only those cameras, each of which needs a supplied model, and
estimates the others in the same solve; naming every camera is `True` and naming none is
`False` (FR-RIG-045). Free mode initializes from the supplied models but may refine all their
parameters. A recognized explicit model label with a malformed parameter vector
raises `ValueError`; legacy unnamed files retain distortion-type/vector inference.
Unknown model strings still follow the importer's existing unnamed-model handling. Scenario CLI
`--fix-intrinsics` reads native models from `Results/calibrated_cameras_data.yml`
and refuses missing camera models.

`bridge_graph="strict"` (`ds-msp-calibrate-rig --bridge-graph strict`, FR-RIG-037, ADR-0041)
links camera groups only through validated bridges. A refusal raises `StrictBridgeRefusal`
(a `ValueError`) whose `diagnostic` follows schema `ds_msp.strict_bridge_refusal.v1`:
`status`, `stage`, `codes`, `camera_groups_of_concern`, `edges` (per cut edge: `camera_groups`,
`code`, `refused_pairs` with `target_ids`, `common_frames`, fit/validation frames, limits and
per-metric `violations`), `actions` and `extrinsic_error_measured: false`. A strict run that
finishes adds `solver.bridge_graph`, `solver.strict_retained_topology` and
`solver.strict_retained_observability`.

The additive acceptance-file fields below appear under `solver` (FR-RIG-029):

- `pose_recovery`: list of attempted object-frame replacements, with `stage`,
  integer `object_id` / `frame_id`, `threshold_px`, `before` / `after` summaries,
  boolean `accepted`, `reason`, candidate/failure counts and optional `source`.
  Reasons are `recovered`, `no_supported_candidate`, or `too_few_corners`.
  Summaries contain `n_observed`, `n_valid`, `n_supported`, `support_fraction`,
  and `truncated_cost` (sum of squared pixel errors capped at the squared band).
- `frame_support`: final-state audit of every nonempty observed object-frame,
  with IDs, the same summary fields, `threshold_px`, `min_support`, and boolean
  `supported`. Missing poses/models and invalid projections count as unsupported.

Support pools corners across cameras. The pipeline uses 75% and the existing
`3.03 * noise_bound` band (3.03 pixels by default). Recovery does not discard
observations; the separate optional rejection stage can do so, and its removals
remain in the rejection ledger. Final support describes the observations retained
at the end. Unresolved frames warn even if an earlier recovery succeeded; these
fields are diagnostic and do not replace physical acceptance or uncertainty gates.

## LDC mesh files and exports (IFC-08, IFC-10)

`write_ldc_mesh(result, folder, stem)` writes two files; `read_ldc_mesh(record)` reads them back
and refuses a mesh whose checksum or size does not match its record.

- `<stem>_ldc_mesh.bin`: the table TI's `tiovx_ldc_module` reads with `readImage`. One 32-bit
  word per node, two `int16` little-endian Q3 values, vertical then horizontal `(v, h)`, input
  minus output position. The table covers the output rounded up to whole cells (the table
  width and height are the output size rounded up to a multiple of `2**downsample_factor`):
  `(table_height >> downsample_factor) + 1` rows from the top-left, each of
  `(table_width >> downsample_factor) + 1` nodes padded with zeros to a multiple of 16. No
  header. `read_ldc_mesh` returns it as `(h, v)` without the padding, like `mesh_lut`.
- `<stem>_ldc.json`: `format` (`ds-msp ti-ldc mesh`), `format_version` (2; 1 is refused),
  `mesh_file`, `mesh_sha256`, `layout` (the sentence above), `layout_checked_on` (the board and
  software the layout was checked on), `mesh_width` and `mesh_height` (nodes in the table),
  `row_stride_nodes`, `tiovxldc` (`lut-file`, `ldc-ds-factor`, `ldc-table-width`,
  `ldc-table-height`, `out-block-width`, `out-block-height`, `pixel-pad`), `board_check`,
  `board_notes`, `output_width`, `output_height`, `downsample_factor`, `node_spacing_px`,
  `balance`, `K_new`, `camera_model`, `n_invalid_nodes`, `q3_overflow`, `accuracy` and `source`.
- `board_check` comes from `ldc_board_check`: `out_block_width` and `out_block_height` (the
  largest LDC output block whose input box fits `block_input_budget_px`, among the sizes the
  board can use for this output width and node spacing; `null` when none fits, and the record's
  `tiovxldc` then holds the smallest block), `max_block_input_px`, `block_input_budget_px`,
  `pixel_pad` and `folded_cells` (mesh cells where the camera model is not one-to-one).
  `board_notes` holds the warnings for either problem.
- `accuracy` comes from `mesh_accuracy`: `median_px`, `p99_px`, `max_px` (distance in input
  pixels between where the stored mesh and the camera model send each output pixel),
  `measured_fraction`, `in_view_fraction`, `stride` and `worst_output_px`.
- `source` holds the input file's name (no path), its format, the camera and the input size.

`ds-msp ldc` (also `ds-msp-ldc`) writes one mesh per camera; `ds-msp lut` one LUT bundle per
camera. Both take `--input FILE` with `--camera NAME` (repeatable, or `all`, the default),
`--list-cameras`, or one typed camera with `--model`, `--params` and `--resolution`.
`ds-msp lut` used to export only `cam0` when `--camera` was not given.

`ds-msp export --output-dir DIR` with `--ldc`, `--isaac-lut` or both writes the folder layout a
rig run writes with `export_ldc` or `export_isaac_lut` (`ds_msp.exports.write_exports`):
`ldc/`, `isaac_lut/` (files named after each camera) and `exports.json`. In `exports.json`,
`ldc` and `isaac_lut` are `null` or hold `folder`, `settings` and one row per camera: the files
written and the measured error, or `problem`. A camera that fails does not stop the others. The
command exits 1 when any camera failed, and refuses a folder that already holds an export
unless `--overwrite` is given.

The rig keys are `export_ldc`, `ldc_output_size` (`[w, h]`, default each camera's size),
`ldc_downsample_factor` (4), `ldc_balance` (0.5), `export_isaac_lut` and
`isaac_lut_texture_size`. Exports need `save_path`. `ds-msp-calibrate` takes `--ldc`,
`--ldc-output-dir` and an `ldc:` block in `calib_config.yml`.

## DS-MSP Studio (IFC-13)

`ds-msp studio` needs the `ui` extra (`pip install "ds-msp[ui]"`). Options: `--root DIR`
(repeatable; default the current folder), `--open DIR` (serve that result folder's parent and
link to its page), `--host` (default `127.0.0.1`), `--port` (default 8765; the next free port is
used when it is taken), `--token`, `--no-browser`, `--max-depth` (default 6). On any host other
than localhost a token is generated when none is given, and the printed URL carries it.

`ds-msp-calibrate-rig` ends a saved run with `view in DS-MSP Studio:  ds-msp studio --open
"<save_path>"`. With `--studio` (and `--studio-port`, default 8765) it then runs that command in
a child process until Ctrl+C and exits with the calibration's own code; without the `ui` extra it
prints the install command instead. The library never imports `ds_msp.studio`.

`--read-only` leaves out everything that writes: Studio then only shows results.

The API is versioned by `api_version` in `GET /api/health`, which also reports `can_run`
(false under `--read-only`). Reading results:

- `GET /api/runs`: one summary per result folder (`id`, `path`, `created_utc`, `n_cameras`,
  `models`, `fit_level`, `median_px`, `p95_px`, `solver_status`, `n_weak`, `lens_failed`).
  A run id is `<root index>:<folder path relative to that root>`.
- `GET /api/run?id=`: the run document, `{"schema": "ds-msp-studio-run", "schema_version": 1,
  "summary", "report", "acceptance", "manifest", "files"}`. `report` is
  `calibration_report.json` unchanged. `acceptance` is `calibration_acceptance.json` without
  `solver.frame_support` (replaced by `frame_support_count`) and without the per-pair covariance
  matrices. Non-finite numbers are `null`.
- The run document also carries `verdict` (FR-UI-004: `level` of `accept`, `check`, `improve`
  or `reject`, `headline`, per-camera `cameras`, `rig_reasons`, worst-first `actions` with
  `cams` and `evidence`) and `has_diagnostics`.
- `GET /api/run/diagnostics?id=&cam=`: one camera's evidence from the FR-RIG-031 files
  (FR-UI-005): `residuals` (at most 4000 arrows, every out-of-band corner kept), `worst_frames`,
  `pattern` (answer, error by distance from the centre, 6 x 4 region means), `lens` (the 24 x 18
  grid and its `zones`), `outliers`. Files outside the result folder are ignored.
- `GET /api/run/file?id=&name=`: one of the known result files, by name only.
- `GET /api/schema/rig-config`: the JSON Schema of `calib_param.yml` (FR-UI-002). `x-profiles`
  gives, per `profile` value, the defaults that profile uses in place of each property's own.
\n
A result on its own capture (FR-UI-009):

- `GET /api/run/scene?id=`: the target's boards (points, outline) and its 4x4 pose in every
  frame, in the reference camera's frame; `photos` says how photos are matched to frames.
- `GET /api/run/errors?id=`: how far the corners of a result lie from where its calibration
  expects them: `n`, `median_px`, `max_px`, `grid_px` (161 distances from 0.01 px to 100 px),
  `above` (corners further than each), and at most 400 error vectors `dx`, `dy` that include
  the 60 largest.
- `GET /api/run/frames?id=&cam=` and `GET /api/run/frame?id=&cam=&frame=`: per-photo error
  summaries, and one photo's corners with the step to their predicted position.
- `GET /api/run/photo?id=&cam=&frame=&w=`: that photo as a JPEG no wider than `w`; 404 unless
  it lies under a root.
- `GET /api/run/pair?id=&a=&b=`: distance, position and yaw, pitch, roll of camera `b` seen
  from `a`, with the recorded 1-sigma.
- `GET /api/run/precision?id=&rotation=&centre=`: the gap between the result's camera-pair
  uncertainty and the limits (FR-UI-022): `ok`, `limits` and `from_run`, `n_pairs`, `n_over`,
  `n_undetermined`, the worst pairs first in `rows` (at most 12), `worst_rotation`,
  `worst_centre`, and `frames_needed` and `times`, the frames of the same kind needed. A limit
  not given falls back to the run's own.
- `GET /api/run/task?id=&a=&b=&distance=&pixel_noise=`: 1-sigma uncertainty, sideways and in
  depth, of a point the two cameras triangulate. The point must project inside both images;
  missing or invalid image dimensions, an out-of-view point or degenerate geometry return
  `ok: false` with a reason and no accuracy values or curve. The route never substitutes
  coordinate-transfer uncertainty. A valid answer has `mode: triangulate` and a `curve`
  restricted to the contiguous valid sampled segment containing the selected distance.
  Image bounds check geometric visibility, not occlusion, sensor operating range or
  calibration-data coverage. The sampled curve does not certify unsampled distances.

Other starting points and repeats (FR-UI-010):

- `GET /api/source/config?path=`, `/api/source/keypoints?path=`, `/api/source/intrinsics?path=`:
  a `calib_param.yml` on disk as form values, and summaries of a saved-detections file and of
  a lens file. The path must lie under a root.
- `GET /api/run/fingerprint?id=`: what the run's manifest records. `GET
  /api/run/fingerprint/check?id=` re-hashes its inputs and lists those that changed.
- `POST /api/jobs/repeat` `{id, root, name}`: runs the recorded config and overrides into a new
  folder. The job's document then carries `repeat_of` and, once done, `repeat` (`same` and one
  row per compared digest or file).

Checks before a run (FR-UI-011):

- `POST /api/photos/lens-advice` `{values, cam}`: one camera's measured field of view and
  whether its chosen lens type fits (`verdict`: `ok`, `misfit`, `caution`, `unknown`).
- `POST /api/photos/lens-health` `{values, cam}`: whether the lens file's values for that
  camera explain its photos. Both lens routes read up to 12 board views of the camera from
  `keypoints_path` when `values` has no `root_path`; `source` says which was used
  (`sample photos` or `saved detections`).
- `POST /api/capture/history` `{values}`: earlier results made from the same photo folder and
  `reusable`, the newest whose detections fit. `POST /api/jobs` takes `reuse` (that id).

Exporting LDC meshes and Isaac LUTs (FR-UI-025; absent under `--read-only`):

- A source is `{"kind": "file", "path"}` (under a root), `{"kind": "result", "id"}` or
  `{"kind": "typed", "cameras": [...]}` (the entries `POST /api/lens/values` takes).
- `POST /api/export/cameras` `{source}`: `format`, `file` and one row per camera (`camera`,
  `model`, `width`, `height`, `problem`).
- `POST /api/export/check` `{spec}`: each chosen camera's LDC mesh measured every 4th pixel,
  without writing anything. A spec is `{source, cameras, ldc, lut}`; `ldc` is `null` or
  `{output_size, downsample_factor, balance}` and `lut` is `null` or `{texture_size}`.
- `POST /api/jobs/export` `{root, name, parent?, spec}`: checks the spec, then runs `ds-msp export`
  into a new folder. Typed values are written there first as `typed_cameras.yml`. The job
  document has `kind: "export"`, the command, and `exports` once written.
- `GET /api/run/exports?id=`: the `exports.json` of a result or an export folder, or `null`.
- `GET /api/run/export-file?id=&path=`: one file under that folder's `ldc/` or `isaac_lut/`.
- `POST /api/export/view` `{spec, camera, kind, photo?, frame?, overlay?, width?}` and
  `GET /api/run/export-view?id=&camera=&kind=&photo=&frame=&overlay=&width=` (FR-UI-026):
  pictures of one camera's mesh (`kind=ldc`: `images.camera` and `images.corrected`) or LUT
  (`kind=lut`: `images.render`) as JPEG data URLs no wider than `width` (160 to 1600), with
  `frames` (photos available), `frame`, `used_photo` and `from_files`. The second route draws
  from the written files.

Setting up and running a calibration (FR-UI-007, FR-UI-008; absent under `--read-only`):

- `GET /api/browse?ref=`: one folder, with its subfolders (image count, whether it is a result)
  and its `.yml`/`.yaml`/`.json` files; without `ref`, the roots and, as `places`, the home
  folder and the whole computer. `anywhere` says whether folders outside the roots can be opened
  (`ref` `abs:<full path>`): true when Studio is bound to this computer, not read-only and not
  started with `--only-roots`. A generated token then guards every request.
  A subfolder this account may not open is listed with `locked: true`. Any request for a path
  this account may not read answers 403 with that path, not 500.
- `POST /api/roots/add` `{path}`: serves one more folder for the session (only when `anywhere`):
  its results are listed and new results can be saved in it. Returns `index` and `path`.
- `POST /api/photos/scan` `{root_path, cam_prefix?, frame_pattern?}`: the cameras found in the
  layout the calibration reads, image sizes, shared frame count, `problems`, and `found`: the
  settings, lens and corner files directly in that folder (`name`, `path`, `kind`). `images` counts
  the photos the calibration would use; `notes` names the files left out and why.
- `POST /api/photos/find-board` `{values}`: reads the board size from the ArUco markers in about
  48 photos: `ok`, `number_x_square`, `number_y_square`, `boards_seen`, `markers`, `photos`,
  `message`. `ok` is false when no whole board is seen at least twice; the size is not guessed.
  `marker_fill` is the marker width over the square width measured in the same photos, from
  `marker_fill_pairs` pairs of markers that touch at a corner; it is `null` below 20 pairs or
  when the readings disagree, and is given whether or not the size was settled.
- `GET /api/photos/thumb?path=&cam=&photo=&prefix=`: one photo of one camera of a photo folder
  under a root, as a JPEG at most 640 pixels wide.
- `POST /api/photos/lineup` `{root_path, folders}`: links the subfolders `folders`, in that order,
  as `Cam_001`, `Cam_002`, ... and returns the linked folder as `{root_path}`. The subfolders are
  not changed. `POST /api/photos/scan` also returns `folders`, `needs_lineup`, `notes` and, for a
  linked folder, `lineup`. `GET /api/photos/folder-thumb?path=&folder=`: the first photo of one
  subfolder.
- `POST /api/lens/values` `{cameras}`: writes typed lens values, one entry per camera with `model`,
  `width`, `height` and that model's parameters, as a lens file, and returns it as
  `GET /api/source/intrinsics` does.
- `POST /api/photos/check-board` `{values}`: detects the configured board in up to 4 photos per
  camera. Each camera's `sample` names the tried photo with the most corners and gives their
  pixels, for drawing them on it.
- `POST /api/config/check` `{values}`: checks form values against the schema, the roots and
  the CLI's own loader; returns `ok`, `problems`, `warnings` and the `yaml` that would be written.
- `POST /api/config/import` `{text}` and `GET /api/config?id=`: the schema keys set in a
  `calib_param.yml` (uploaded text, or the one in a result folder), with `unknown` keys listed.
  For a result folder without one, the config its manifest records is read with the recorded
  `--set` values applied, only when it lies under a root; `changed` says that file no longer has
  the recorded SHA-256. `save_path` and the ignored `webviewer` key are left out.
- `POST /api/jobs` `{root, name, values}`: creates `<root>/<name>/`, writes `calib_param.yml`
  there and queues `python -m ds_msp.rig.cli --config <that file> --no-webviewer --progress-file
  ...` (`--no-webviewer` is accepted and ignored, ADR-0043). `GET /api/jobs`,
  `GET /api/job?id=` (state, progress summary, last output lines) and
  `POST /api/job/cancel` `{id}` follow and stop it. States: `queued`, `running`, `done`,
  `failed`, `cancelled`, `interrupted`. Jobs run one at a time.

`values` holds only the keys the user set; a key left out keeps the loader's default, so a
`profile` can still raise it. Path values must lie under a root. A POST must carry the header
`x-dsmsp-studio: 1` and, when the browser sends `Origin`, come from the server's own address;
when Studio is bound to a local address it answers only requests addressed to `127.0.0.1`,
`localhost` or `::1`.

### Live capture (ADR-0039, ADR-0040)

`ds-msp studio` takes `--live-replay DIR` (repeatable: a folder of images offered as a camera),
`--no-live-cameras` (offer no camera, folders of images only) and `--capture-profiles FILE`. All routes need the
token; POSTs need the write header; none exists in a read-only Studio.

- `GET /api/live/capability`: `available` (true in any Studio that can save), `v4l2`, `index`
  (cameras found by number), `folders`, `platform`, `v4l2_platform` (Linux), `scanned`, the
  replay sources, the profile file read and the saved sessions under `Intrinsics/`.
- `GET /api/live/devices`: each `/dev/videoN` with `name`, `modes`, `current`, `capture` (a
  capture node), `busy` (process ids holding it) and its matching `profile`, then the replay
  sources. `POST /api/live/probe` `{device}`: reads a listed, free capture device for up to 3 s
  and returns the frames, frame rate, mode and detected byte order. `POST /api/live/scan` opens
  cameras 0 to 5 one at a time through the platform's OpenCV backend (not on Linux) and returns
  the devices with each camera that sent a frame as `index:N`.
- `POST /api/live/start` `{device, name, values, model, mode?, pixel_order?, color?, auto?,
  size?, folder?}`: starts the one session (409 when one runs). `device` is a listed
  `/dev/videoN`, `index:N` (with optional `size` `[w, h]`; on Linux read as `/dev/videoN`),
  `replay:K`, or `folder` with `folder` a full path under the roots. `pixel_order` is `auto`,
  `YUYV` or `UYVY`.
  `POST /api/live/stop|auto|capture|delete|recheck` `{id, ...}` act on it.
- `GET /api/live/status?id=`: state, frame statistics, the byte order and how it was decided,
  the current frame's quality, the saved views, the provisional lens and the guidance (grid,
  angle, poses, audit, next view, `ready`, checks). `GET /api/live/preview?id=` is the latest
  frame as a JPEG with the corners drawn; `GET /api/live/frame?id=&name=` a saved view.
- `POST /api/live/calibrate` `{id, name, model?}`: stops the session and submits the
  one-camera rig job on `Intrinsics/<name>/frames/`; returns the job as `GET /api/job` does.

A session folder holds `frames/` and `manifest.json` (schema `ds_msp.live_capture.v1`: board,
detector, image size, source, model, and per photo the file, SHA-256, corner ids and pixels).

The capture profile file is local and untracked (`--capture-profiles`, else
`DSMSP_CAPTURE_PROFILES`, else `capture_profiles.json` in the user configuration folder). A
profile matches a device by `name` (glob), `path`, `fourcc` or size, and may set `pixel_order`,
`color` and `note`. Example, with made-up values:

```json
{"schema": "ds_msp.capture_profiles.v1",
 "profiles": [{"match": {"name": "Example Grabber*", "fourcc": "YUYV"},
               "pixel_order": "UYVY", "note": "driver reports YUYV, sends UYVY"}]}
```

## Studio HTTP security behavior

A valid `?token=` request receives a 303 redirect to the same path and remaining query parameters,
with the token stored in an HTTP-only, same-site cookie. Subsequent requests can use that cookie
or `x-dsmsp-token`. Empty explicit tokens fail at startup. Result HTML carries a sandbox policy;
result-file boundary violations return an error without serving the file. HTTP bodies above
24 MiB return 413, including when sent without Content-Length. See NFR-SEC-001 and the
[Studio reference](../../studio-tutorial/reference.md#security).

## Printable calibration boards (IFC-16)

The [board guide](../../how-to/prepare_calibration_board.md) covers printable output, mounting and measurement.

- **Python** — the boards package provides ChArUco, checkerboard and AprilGrid targets. Supply printed counts across and down and lengths in millimetres. Single-camera settings use metres. A ChArUco target takes any OpenCV dictionary by name (default `DICT_6X6_1000`), an AprilGrid the tag family `t36h11`, `t25h9` or `t16h5`.
- **Terminal** — the board command writes a new directory containing a PDF, an SVG and `board.yml`: the single-camera settings and, for a ChArUco board whose first marker starts a board of the set, a `rig` section. A4 to A0, Letter, a page fitted to the pattern or a custom page in millimetres. With the measured pattern width and height, the YAML carries the printed square size.
- **Rig** — `board_file` in `calib_param.yml` (or `ds-msp rig --board`) reads that `rig` section as the board keys; `charuco_dictionary` and `charuco_dictionary_per_board` name the marker dictionary.
- **Studio** — the local designer returns a selected SVG preview or a complete PDF, with the printed label, and compares a measured print with the design. ChArUco board settings use square counts and physical board indices. The saved settings omit camera count and photo paths.

```text
ds_msp.boards.Charuco / Checkerboard / AprilGrid
ds-msp board {charuco,checkerboard,aprilgrid} DIRECTORY [--dictionary NAME] [--family FAMILY]
ds-msp rig --config calib_param.yml --board board.yml
POST /api/boards/generate
```
