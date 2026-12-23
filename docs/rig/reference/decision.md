---
description: "Interpret rig calibration decisions and reason codes, including incomplete validation and corrective actions."
---

# Decision and reasons

Read the calibration decision before using any saved camera poses. A reason identifies a finding, the cameras it affects and the recommended action. The most severe reason determines the decision.

<details class="field-guide" markdown="1">
<summary>What separates caution from a disconnected camera?</summary>

With only three shared frames, `Cam_005` is still connected to the rig but its uncertainty exceeds the selected limit. Removing every shared frame disconnects the camera. Compare the actions the report recommends for each case.

<div data-field="links"></div>

</details>

For scripts, read the [process exit code](cli.md#exit-codes). To explain it, look up the decision record in the [saved results](output-files.md).

| File | Field |
|---|---|
| `calibration_acceptance.json` | `decision` |
| `calibration_report.json` | `decision` |

If a check refused the run, read the [refusal files](output-files.md#refused-run) before inspecting any results left by an earlier calibration.

<span id="rule"></span>

## How reasons determine the decision

Use the highest severity present in the record, starting at the top of the table.

| Worst level | Decision | Exit code | Meaning |
|---|---|---|---|
| `block` | `DO_NOT_USE` | 3 | The result must not be used for the cameras or links named. |
| `caution` | `PROCEED_WITH_CAUTION` | 2 | Inspect the named weakness before deciding whether the result suits your task. |
| `info` or none | `PROCEED` | 0 | Enabled checks passed; read notes about checks not performed. |

For checks controlled by a [gate](gates-profiles.md), the selected setting normally determines the severity of a failure. Some findings [always block use](gates-profiles.md#reasons-that-ignore-the-gate-setting).

- `refuse` -> `block`.
- `warn` -> `caution`.
- `off` -> the check is not run.

Reasons appear in order of severity, then by camera and code. The headline shows the first blocking reason, otherwise the first caution. If neither is present, the headline reads “every check passed”.

## Decision record

| Field | Content |
|---|---|
| `decision` | `PROCEED`, `PROCEED_WITH_CAUTION` or `DO_NOT_USE` |
| `exit_code` | 0, 2 or 3 |
| `headline` | One sentence: the first block, else caution, reason |
| `reasons[]` | `code`, `level`, `cams` (sorted camera ids), `pair` (`"a-b"` or null), `what`, `fix`; some reasons add fields |
| `cameras` | `{camera: "ok" \| "caution" \| "block"}`, the worst level of the reasons naming it |
| `links[]` | Per camera pair: `pair`, `shared_frames` (frames both cameras see the target), `rotation_sigma_deg`, `centre_sigma`, `identifiable` |
| `rule` | The rule text above |
| `fit_median_px`, `fit_p95_px` | Rig-wide reprojection median and 95th percentile |

## Grouped reasons

Reasons with the same code and level on several cameras are folded into one line (`decision.group_reasons`, codes in `decision._GROUPED`). A single camera keeps its own line, and other codes are never folded.

A folded reason has these fields:

- `what`: "cameras a, b: <summary>. Worst: <what of the worst camera>".
- `cams`: all the cameras.
- `pair`: null.
- `fix`: the group text below.
- `details`: the single per-camera reasons.

The worst camera is the one with the highest `score`, else the first. The score is:

- `fixed_lens_disagrees`: `z`.
- `camera_fit_weak`: median px.
- `camera_gross_corners`: share of gross corners.

| Code | Summary | Group fix text |
|---|---|---|
| `fixed_lens_disagrees` | freeing the lenses moves their poses beyond the free solve's uncertainty: the fixed lenses and this capture disagree (a wrong reference lens moves every camera) | "calibrate each camera's lens on its own (per-unit, not copied from a sibling camera), or calibrate with intrinsics free, and re-run" |
| `camera_fit_weak` | they fit loosely (median above the target) | "calibrate their lenses on their own and check their worst views" |
| `camera_gross_corners` | some of their corners are over 5 px off (down-weighted) | "inspect their detection overlays and exclude bad views (exclude_views)" |
| `lens_edge_uncertain` | their lenses are determined at the centre but not towards the edges | "add views with the board near the image corners and edges" |
| `lens_uncertain` | their lens 1-sigma exceeds the limit | "add views that cover the whole image, tilted 20-40 degrees" |
| `intrinsics_shared` | groups of cameras share one copied lens | "calibrate each camera's lens on its own and use those lenses" |

## Reason codes

Find the code from your report below, read its trigger, then follow its action. “Intrinsics” means lens parameters; “extrinsics” means camera position and orientation. Sigma is estimated uncertainty; a residual is the difference between predicted and detected image coordinates.

Source: `decision.decide`, the numbered step in brackets. Three terms in the table:

- Level `gate` means the level follows the gate named in the *Fires when* column: caution for a gate set to warn, block for refuse.
- `pass_px` is `--pass-px` (1.0).
- `warn_px` is `--warn-px` (3.0).

<details markdown="1">
<summary>solver_numerical_failure [1] — block</summary>

**Trigger:** a bundle-adjustment stage hit a non-finite cost. In `calibrate_scenario` this aborts the run first (error, nothing written), so the reason appears only when `decide` is called directly.

**Action:** "check the detections and camera models for NaN/inf or points outside the lens model"

</details>

<details markdown="1">
<summary>not_converged [1] — gate: convergence_gate</summary>

**Trigger:** final adjustment status is not `CONVERGED`

**Action:** "raise number_iterations, or remove the views the report lists as outliers"

</details>

<details markdown="1">
<summary>lens_seeded [1] — caution</summary>

**Trigger:** a camera's starting lens came from a fallback seed instead of a fit

**Action:** "give camera C a starting lens (cam_params_path) or more frames"

</details>

<details markdown="1">
<summary>frames_unsupported [1] — caution</summary>

**Trigger:** a board pose does not fit its corners: fewer than 75% of them lie within the support band (`solver.frame_support[*].supported` false). The reason names up to 5 frames with their supported and observed corner counts and counts the rest, for example "1 board pose(s) do not fit their corners: frame 44 (4 of 36 corners within 3.0 px); a mis-identified board or a wrong pose, down-weighted by the robust solve"

**Action:** "add exclude_views entries for these frames or capture them again"

</details>

<details markdown="1">
<summary>camera_not_linked [2] — block</summary>

**Trigger:** camera is outside the reference camera's group of shared views (`audit.camera_components`) or in `solver.unlinked_groups`; its pose is a placeholder

**Action:** "capture at least 10 frames where camera C and camera P see the same board at the same time, tilting the board 20-40 degrees between frames; fill its empty image regions (...)"

</details>

<details markdown="1">
<summary>audit_&lt;kind&gt; [3] — block; frame_weak: gate audit_gate</summary>

**Trigger:** an audit finding (relative eigenvalue < 1e-6) of that kind. Skipped: `disconnected_component`; `global_gauge` when any camera is `camera_not_linked`; `extrinsic_weak` for such a camera. Duplicates folded.

**Action:** per kind, see below

</details>

<details markdown="1">
<summary>camera_no_data [4] — block</summary>

**Trigger:** camera has 0 corners or a NaN median

**Action:** "check camera C's images and board detection"

</details>

<details markdown="1">
<summary>camera_fit_bad [4] — block</summary>

**Trigger:** median > `warn_px`, or more than 50% of the camera's corners are gross (>= 5 px, `report.GROSS_PX`). A camera whose shared-frame poses disagree from frame to frame (offset frame numbering) starts from its most consistent edge with a `RuntimeWarning` (`extrinsics.py`), and this reason then blocks it if the fit fails

**Action:** "check camera C's frame numbering against the other cameras ..., its lens model and starting intrinsics"

</details>

<details markdown="1">
<summary>camera_fit_weak [4] — caution</summary>

**Trigger:** not bad, and median > `pass_px`, or RMS over non-gross corners > 2 x `pass_px`

**Action:** "calibrate camera C's lens on its own and check its worst views"

</details>

<details markdown="1">
<summary>camera_gross_corners [4] — caution</summary>

**Trigger:** more than 2% of the camera's corners are gross (>= 5 px), or, below that share, at least one frame that passes the support check has a gross corner in this camera (`solver.frame_support[*].gross_by_cam`), as a partly mis-identified board does. The reason names up to 5 such frames, worst first, for example "8 of camera 0's corners (0.4%) are more than 5 px off, in frame 44 (8 of 36); the robust solve down-weights them". Frames already reported by `frames_unsupported` are not named again. Can accompany `camera_fit_weak`

**Action:** "inspect camera C's detection overlays for mis-detected corners or bad views and exclude them (exclude_views)"; with named frames, "inspect camera C's detection overlays of frame F for ..."

</details>

<details markdown="1">
<summary>camera_coverage_low [5] — gate: coverage_gate</summary>

**Trigger:** share of the camera's corners within 3.03 x `noise_bound` px is below `min_camera_coverage` (0.75)

**Action:** "check camera C's detections and lens model; its views may be from another board"

</details>

<details markdown="1">
<summary>intrinsics_shared [6] — caution</summary>

**Trigger:** intrinsics held fixed and two or more cameras have identical supplied lens parameters (same model, 9-decimal match)

**Action:** "calibrate each of these cameras on its own (intrinsics session) and use those lenses"

</details>

<details markdown="1">
<summary>lens_unbounded [7] — block</summary>

**Trigger:** `lens_gate` not `off`, intrinsics free, and the widened median lens 1-sigma is unbounded (a camera with one frame, or a singular lens block)

**Action:** "fill the empty image regions (...)", else "add views that put the board across the whole image, including corners"

</details>

<details markdown="1">
<summary>lens_uncertain [7] — gate: lens_gate</summary>

**Trigger:** widened median lens 1-sigma > limit (`max_lens_sigma_px`, else `noise_bound`, else 1 px); widening t(0.975, frames-1)/z(0.975)

**Action:** same "fill the empty image regions" text

</details>

<details markdown="1">
<summary>lens_edge_uncertain [7] — caution</summary>

**Trigger:** median passes but the 95th-percentile 1-sigma > 3 x limit

**Action:** same

</details>

<details markdown="1">
<summary>lens_at_bound [7] — gate: lens_gate</summary>

**Trigger:** a lens parameter sits at an optimizer bound (relative tolerance 1e-6)

**Action:** "check camera C's lens model choice"

</details>

<details markdown="1">
<summary>lens_crossval [8] — gate: crossval_gate</summary>

**Trigger:** half the median lens difference between the two half-data solves > limit (cameras with >= 3 frames per half)

**Action:** "add views of camera C across its whole image, or validate on a second capture"

</details>

<details markdown="1">
<summary>link_undetermined [9] — block</summary>

**Trigger:** uncertainty computed and a pair that includes the reference camera is not identifiable (singular information matrix)

**Action:** "fix the observability findings first; with free intrinsics, check the lens model's starting values"

</details>

<details markdown="1">
<summary>link_uncertain [9] — gate: uncertainty_gate</summary>

**Trigger:** a pair that includes the reference camera has widened rotation sigma > `max_rotation_sigma_deg` or centre sigma > `max_centre_sigma`

**Action:** "capture about N more frames where camera C and camera P both see the board" + axis advice; N = frames x (sigma/limit)^2 - frames

</details>

<details markdown="1">
<summary>link_limits_unset [9] — info</summary>

**Trigger:** uncertainty computed, both limits unset, and at least one pair has a rotation sigma

**Action:** "set max_rotation_sigma_deg and max_centre_sigma to what your application needs"

</details>

<details markdown="1">
<summary>sigma_assumes_exact_lens [9b] — info</summary>

**Trigger:** intrinsics held fixed and uncertainty computed

**Action:** "use per-unit lenses calibrated for each camera, and validate on a second capture"

</details>

<details markdown="1">
<summary>fixed_lens_disagrees [9b] — caution</summary>

**Trigger:** intrinsics fixed, then one joint re-solve with every lens free (`validate.lens_consistency`, a Hausman-type test): the Mahalanobis distance of camera C's pose shift under the free solve's covariance exceeds the threshold of `validate.pose_threshold`: Hotelling T^2 for a covariance from G frames (`3 nu / (nu - 2) F(3, nu - 2)`, `nu = G - 1`) with Bonferroni over the rig's tests at a family rate of 0.01 (`validate.FAMILY_ALPHA`); chi-square(3) when G is unknown, in rotation or in centre, tested separately. A wrong reference lens moves every camera. `z` = sqrt(max d^2 / 3), for display. Status `unknown` (no covariance) gives no reason. Message includes the focal change in percent.

**Action:** "calibrate camera C's lens on its own (per-unit, not copied from a sibling camera) and re-run"

</details>

<details markdown="1">
<summary>held_lens_rejected [9b] — caution</summary>

**Trigger:** some lenses held and the others estimated (`fix_intrinsic_per_camera`), then the same re-solve with every lens free: for held camera C, the Mahalanobis distance of its lens change (free minus held) under the free solve's frame-clustered lens covariance, on the identified directions (k of them), exceeds Hotelling T^2 for a covariance from G frames (`k nu / (nu - k + 1) F(k, nu - k + 1)`, `nu = G - 1`) with Bonferroni over the held lenses at a family rate of 0.01 (`validate.FAMILY_ALPHA`); chi-square(k) when G is unknown (`lens_check.held_lens_shift`). All rejected cameras form one item. The message gives the worst lens's projection shift and the free solve's lens 1-sigma in pixels (medians over the observed grid cells) and its focal change in percent. When a held lens is rejected, a `fixed_lens_disagrees` reason for any other camera points at the rejected lenses.

**Action:** "check or re-calibrate the lens of cameras C, ..., or estimate it here (fix_intrinsic_per_camera 0)"

</details>

<details markdown="1">
<summary>gate_refused [9c, 11] — block</summary>

**Trigger:** a refusal message not modelled by another reason (`accuracy_gate: refuse`, caller-supplied); also added for a fired `refuse` gate (`gate_refusals`) when no other reason is already `block`

**Action:** "see the reason above; the gate was configured to refuse"

</details>

<details markdown="1">
<summary>truth_failed [10] — block</summary>

**Trigger:** independent ground truth `EVALUATED` and `limit_checks.all_pass` is false (whatever `accuracy_gate` is)

**Action:** "see the reference comparison table; re-check the camera mounts"

</details>

<details markdown="1">
<summary>validation_disagrees [10] — block</summary>

**Trigger:** second-capture comparison: a camera's rotation or centre d^2 under the sum of both sessions' covariances exceeds the threshold of `validate.pose_threshold`: Hotelling T^2 for a covariance from G frames (`3 nu / (nu - 2) F(3, nu - 2)`, `nu = G - 1`) with Bonferroni over the rig's tests at a family rate of 0.01 (`validate.FAMILY_ALPHA`); chi-square(3) when G is unknown. All failing cameras form one item

**Action:** per camera: "the fixed lens is also flagged; calibrate it per unit and validate again" when its lens is flagged, else "check the mount (did it move between captures?), then the lens"

</details>

<details markdown="1">
<summary>validation_incomplete [10] — caution</summary>

**Trigger:** a camera could not be compared: missing from the second session, no covariance in one session, or too few frames

**Action:** "make sure every camera sees the board in the second capture and that uncertainty_gate is not off"

</details>

<details markdown="1">
<summary>validation_session_unusable [10] — caution</summary>

**Trigger:** the second capture's own decision is DO NOT USE

**Action:** "fix the second capture (see validation/calibration_report.txt) and validate again"

</details>

<details markdown="1">
<summary>validated [10] — info</summary>

**Trigger:** every camera was compared and agrees (`decision.add_validation`)

**Action:** "no action"

</details>

<details markdown="1">
<summary>not_validated [10] — info</summary>

**Trigger:** no second capture given (`validate_config` unset)

**Action:** "set validate_config to a second capture of the rig before relying on the poses"

</details>

<details markdown="1">
<summary>config_warning [11] — caution</summary>

**Trigger:** one per config warning: unknown key, or an MC-Calib key that is ignored

**Action:** "fix or remove the config key"

</details>

### Recorded statistical checks

The project records the following false-alarm checks on synthetic four-camera rigs with exact lenses and fixed camera mounts. These measurements describe the tested conditions, not a guarantee for real captures:

- The second-capture test flagged 0 of 300 cameras at each of 10, 20 and 40 frames.
- The lens test flagged at least one camera on 3 of 200 rigs at 10 frames, 2 of 200 at 20 and 2 of 200 at 40 (target: 1% per rig).

<details markdown="1">
<summary>Inspect the code-list generator and its output</summary>

From [a source checkout](../../learn/README.md#setup-once), the list of codes and levels is generated by this script (it parses
`decision.py`, so a new or renamed code appears here first):

{* docs_src/rig/reference/decision_codes.py *}

<div class="termy">

```console
$ python -m docs_src.rig.reference.decision_codes
audit_{...}                  'block' if kind != 'frame_weak' else lv
camera_coverage_low          lv
camera_fit_bad               block
camera_fit_weak              caution
camera_gross_corners         caution
camera_no_data               block
camera_not_linked            block
config_warning               caution
fixed_lens_disagrees         caution
frames_unsupported           caution
gate_refused                 block
intrinsics_shared            caution
lens_at_bound                lv
lens_crossval                lv
lens_edge_uncertain          caution
lens_seeded                  caution
lens_unbounded               block
lens_uncertain               lv
link_limits_unset            info
link_uncertain               lv
link_undetermined            block
not_converged                lv
not_validated                info
sigma_assumes_exact_lens     info
solver_numerical_failure     block
truth_failed                 block
validated                    info
validation_disagrees         block
validation_incomplete        caution
validation_session_unusable  caution

exit 0  PROCEED
exit 2  PROCEED_WITH_CAUTION
exit 3  DO_NOT_USE
```

</div>

`lv` is the gate-derived level (`decision._gate_level`).

</details>

<span id="audit_kind-fix-text"></span>

### `audit_&lt;kind&gt;` fix text

`kind` is one of these names (`audit._name_direction`):

- `reference_camera_weak`
- `intrinsic_weak`
- `extrinsic_chain_weak`
- `rig_weak`
- `global_gauge`
- `degenerate_motion`
- `focal_distortion_coupling`
- `periphery_underobserved`
- `frame_weak`
- `extrinsic_weak`
- `weak_direction`

The `what` text is the audit's own message. The fix text per kind:

| `kind` | Fix text |
|---|---|
| `focal_distortion_coupling` | "tilt the board 30-45 degrees towards the camera in several views" |
| `periphery_underobserved` | "place the board in the image corners and along the edges" |
| `degenerate_motion` | "move the board in all directions and rotate it about two axes" |
| `frame_weak` | "remove these frames (exclude_views) or re-capture them with the whole board visible" |
| `extrinsic_weak` | the link text of `camera_not_linked`, with the camera's nearest partner cameras by optical-axis angle |
| any other | "add views that constrain this parameter (see the explanation in the report)" |

### Behaviour to know

- Structural audit findings are `block` even with `audit_gate: warn`: the run writes its
  results and exits 3. Only `frame_weak` follows the gate.
- Any fired `refuse` gate forces `DO_NOT_USE` (exit 3).
- `link_uncertain` and `link_undetermined` are produced only for pairs that include the reference camera.
- `uncertainty_gate: refuse` refuses on any pair; such a refusal appears as `gate_refused`.
- Measured on a 4-camera synthetic rig: a limit exceeded only on a pair without camera 0 refused the run with decision `DO_NOT_USE`, exit 3, reasons `gate_refused` and `not_validated`.
- A second-capture row with status `unknown` (unavailable or unusable covariance, or too few
  frames) or `missing` produces `validation_incomplete` (caution). It does not count as a
  successful comparison.
