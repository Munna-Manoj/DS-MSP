---
description: "Configure rig diagnostic gates and profiles and understand which checks warn, refuse, or remain disabled."
---

# Gates and profiles

A gate determines how the solver responds when a diagnostic check fails. A profile sets defaults for several gates at once. Choose limits in the units your application uses before judging a result.

<details class="field-guide" markdown="1">
<summary>Which uncertainty is tested against the limit?</summary>

In the [weak links exercise](../tutorial/06-weak-links.md), `Cam_004` and `Cam_005` share only three frames. Their relative rotation uncertainty is 0.0424°. The uncertainty of `Cam_005` relative to the reference camera is 0.053°. The limit of 0.05° applies to the second quantity.

<div data-field="links"></div>

</details>

For a first calibration, use [the walkthrough](../tutorial/index.md), then return here when setting acceptance limits for your application.

| Value | Effect |
|---|---|
| `off` | The check is not run (and produces no reason). |
| `warn` | A failure normally adds a `caution` reason. Results are saved unless another gate refuses the run. |
| `refuse` | A failure adds a `block` reason and raises `CalibrationRefused`. The command exits with code 3 and writes [refusal records](output-files.md#refused-run) instead of new calibration results. |

The [most severe reason](decision.md) determines the overall result. Check the [exceptions](#reasons-that-ignore-the-gate-setting) before assuming a warning setting permits use.

## Defaults and the production profile

`profile: production` replaces the default of the keys in the last column below. It also:

- Keeps any key the config file or `--set` names (`calib_param.load_config`, `_PRODUCTION`).
- Rejects unknown config keys.
- Needs `max_rotation_sigma_deg` and `max_centre_sigma` set, because `uncertainty_gate: refuse` requires both.

| Key | Values | Default | `profile: production` |
|---|---|---|---|
| `audit_gate` | off / warn / refuse | `warn` | `refuse` |
| `uncertainty_gate` | off / warn / refuse | `warn` | `refuse` |
| `convergence_gate` | off / warn / refuse | `warn` | `refuse` |
| `coverage_gate` | off / warn / refuse | `warn` | `unchanged` |
| `lens_gate` | off / warn / refuse | `warn` | `refuse` |
| `crossval_gate` | off / warn / refuse | `off` | `unchanged` |
| `accuracy_gate` | off / refuse | `off` | `unchanged` |
| `reject_outliers` | true / false | `false` | `true` |

The production profile does not enable independent accuracy validation automatically. Set application-specific limits and supply independent reference measurements when you need that evidence.

<details markdown="1">
<summary>Regenerate the profile table from source</summary>

From [a source checkout](../../learn/README.md#setup-once), run `python -m docs_src.rig.reference.gates_table`.

{* docs_src/rig/reference/gates_table.py *}

</details>

## What each gate checks

**Observability** asks whether the capture constrains the parameters. **1-sigma** is an estimated standard deviation, not a guaranteed physical error bound. **Coverage** here means the share of detected corners explained within a pixel-error band, not the fraction of the image photographed.

### `audit_gate`

Observability audit: any parameter direction with relative eigenvalue < 1e-6 (`audit.audit_rig`, `tau_rel`), or a global gauge freedom.

- **Runs when:** gate is not `off` (always under `--bridge-graph strict`).
- **Limits:** none.
- **On failure:** One reason `audit_<kind>` per finding: `block` for every kind except `frame_weak`, which follows the gate (`warn`: caution, `refuse`: block). `refuse` also refuses the run.

### `uncertainty_gate`

Widened 1-sigma of each camera pair's rotation and centre against the limits (`pipeline.extrinsic_uncertainty`, small-sample factor t(0.975, frames-1)/z(0.975)).

- **Runs when:** gate is not `off`.
- **Limits:** `max_rotation_sigma_deg`, `max_centre_sigma` (unset = no limit).
- **On failure:** `link_uncertain` (gate level) for pairs that include the reference camera; `link_undetermined` (block) if such a pair is not identifiable; `link_limits_unset` (info) if both limits are unset. A refusal on a pair that excludes the reference camera becomes `gate_refused` (block).

### `convergence_gate`

Final bundle-adjustment stage ended `CONVERGED` (`pipeline._gate_solver`).

- **Runs when:** gate is not `off`.
- **Limits:** none.
- **On failure:** `not_converged` (gate level). A non-finite cost always aborts the run with an error, whatever the gate.

### `coverage_gate`

Share of each camera's observed corners that project within the band (3.03 x `noise_bound` px) is at least `min_camera_coverage` (`bundle.camera_coverage`, `pipeline._gate_coverage`).

- **Runs when:** gate is not `off`.
- **Limits:** `min_camera_coverage` (0.75), `noise_bound` (1.0).
- **On failure:** `camera_coverage_low` (gate level).

### `lens_gate`

Widened median lens 1-sigma (24 x 18 pixel grid) above the limit, or a lens parameter at an optimizer bound (`lens_check.lens_uncertainty`).

- **Runs when:** gate is not `off` and intrinsics are free.
- **Limits:** `max_lens_sigma_px` (default `noise_bound`, else 1 px).
- **On failure:** `lens_uncertain`, `lens_at_bound` (gate level); `lens_unbounded` (block, any gate but `off`); `lens_edge_uncertain` (caution).

### `crossval_gate`

Split cross-validation: re-solve on two halves of the frames (8 contiguous blocks, alternate blocks per half); half the median lens difference above the limit (`lens_check.crossval_lens`). Cameras with fewer than 3 frames in a half are skipped.

- **Runs when:** gate is not `off` and intrinsics are free.
- **Limits:** `max_lens_sigma_px`.
- **On failure:** `lens_crossval` (gate level).

### `accuracy_gate`

Independent ground truth must be evaluated on every required pair and pass every limit of the accuracy profile (`pipeline.calibrate_scenario`).

- **Runs when:** `accuracy_gate: refuse`; needs `accuracy_profile_path` (`ValueError` otherwise).
- **Limits:** accuracy profile file.
- **On failure:** `gate_refused` (block). Independent truth that fails its limits is `truth_failed` (block) even with the gate `off`.

`reject_outliers` is not a gate: when true it drops board observations whose reprojection
error exceeds `ransac_threshold` (default 10 px) before the final fit (`production` sets it to
true).

## Reasons that ignore the gate setting

The following reason codes fire at their own level whenever the check ran:

- `audit_<kind>`: block, except `frame_weak`.
- `lens_unbounded`: block.
- `lens_edge_uncertain`: caution.
- `link_undetermined`: block.
- `camera_fit_bad`: block.
- `camera_not_linked`: block.
- `truth_failed`: block.

## Accuracy profile

An accuracy profile defines the region of interest (ROI), the 3D volume where the cameras will be used, and the maximum acceptable errors. Supply independent reference poses separately.

| Task | Setting or command |
|---|---|
| Create a template | `ds-msp-calibrate-rig --init-accuracy-profile PATH` |
| Select the saved JSON file | `accuracy_profile_path` |

The example below declares the dimensions in metres.

```json
{
  "schema": "ds-msp-rig-accuracy-profile",
  "schema_version": 1,
  "name": "warehouse-10mm-zone",
  "length_unit": "m",
  "roi": {"frame": "pair_source_camera", "min": [-2.0, -1.0, 1.0], "max": [2.0, 1.0, 10.0],
          "grid_shape": [5, 3, 10]},
  "required_pairs": [[0, 1], [0, 2], [1, 2]],
  "limits": {"task_space_p95_max": 0.01}
}
```

| Field | Rule (`rig.accuracy`) |
|---|---|
| `length_unit` | Must match `square_size`, the reference poses and the ROI. With `m`, `0.01` is 10 mm. |
| `roi` | Points in each pair's source-camera frame: a box (`min`, `max`, `grid_shape`; the example samples 150 points) or an explicit `"points"` list of N x 3. |
| `required_pairs` | `[source, target]` pairs; order matters. `[]` means all common pairs. A missing pair makes the result `INCOMPLETE`. |
| `limits` | All optional: `rotation_error_deg_max`, `camera_center_error_max`, `relative_translation_error_max`, `relative_translation_error_pct_max`, `translation_direction_error_deg_max`, `baseline_length_error_pct_max` (auxiliary), `task_space_p95_max`, `task_space_max`. |

How the truth is found and what the status means:

- Ground truth (`GroundTruth.yml`) is found from the scenario folder above `root_path` (or `keypoints_path`).
- When reusing keypoints from another folder, keep `root_path` on the original `Images/`.
- Without truth the status is `NOT_EVALUATED`.
- `EVALUATED` means a comparison ran; `INCOMPLETE` means a required pair was absent.
- With `accuracy_gate: refuse`, missing truth, a missing pair, no configured limit or a failed limit refuses export.
- A comparison with MC-Calib is not ground truth.
- In a scenario run, pass `--accuracy-profile PATH` instead of the key.

The `metrics.accuracy` section of the report lists, per pair:

- Rotation error and camera-centre error.
- Translation-direction error and baseline-length error.
- The p50, p95 and max 3D displacement over the ROI.

## Strict camera-group bridge

Cameras that share board observations form groups. To connect separate groups, the solver can infer a fixed transform from their observed board motions; this is a hand-eye calibration problem. The default mode can use a weak connection as an initial estimate.

`--bridge-graph strict` (Python `bridge_graph="strict"`) refuses instead. It accepts a link only when (`rig.bridge_graph`):

- both groups see the same board, or two different boards move about two separate axes and one
  fixed board-to-board transform explains the fitting frames and every third shared frame held out;
- they share at least 6 frames;
- every loop of links agrees.

After the bundle adjustment, all of these must hold:

- The kept observations still join every camera to the reference.
- The solve has converged.
- The observability audit finds no weak direction.

The output folder must be new. A refusal raises `ds_msp.rig.bridge_refusal.StrictBridgeRefusal` (a `ValueError`):

- Its message names the groups, boards, worst frame and what to capture.
- `exc.diagnostic` holds the same as JSON, never a candidate transform.
- Residuals are in `square_size` units.

The limits are fixed (`bridge_graph._limits`):

- For a link between different boards, motion axes need an excitation of at least 0.035.
- On every frame, the rotation error must stay under 0.035 rad.
- On every frame, the translation error must stay under 0.5% of the typical board distance.

The profile thresholds are not estimated from the capture's noise. A refusal on a capture the default mode calibrates is therefore not proof that the default result is wrong; check the named frames first (ADR-0041).
