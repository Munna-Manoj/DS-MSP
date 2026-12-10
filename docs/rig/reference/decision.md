---
description: "Interpret rig calibration decisions and reason codes, including incomplete validation and corrective actions."
---

# Decision and reasons

Every check a run performs becomes a reason; the run's decision is derived from the reasons (`ds_msp.rig.decision.decide`). The decision is stored in three places:

- `calibration_acceptance.json` -> `decision`.
- `calibration_report.json` -> `decision`.
- The process exit code ([CLI](cli.md#exit-codes)).

## Rule

Each reason has a level. The decision is the worst level present (`decision.decide_level`):

| Worst level | Decision | Exit code | Meaning |
|---|---|---|---|
| `block` | `DO_NOT_USE` | 3 | The result must not be used for the cameras or links named. |
| `caution` | `PROCEED_WITH_CAUTION` | 2 | Usable; a named quantity is weaker than its limit. |
| `info` or none | `PROCEED` | 0 | Context only. |

Adding a reason never improves the decision. A gate's value decides the level of its own reasons ([Gates and profiles](gates-profiles.md)):

- `refuse` -> `block`.
- `warn` -> `caution`.
- `off` -> the check is not run.

Reasons are sorted block, caution, info, then by camera and code. `headline` is the first block reason, else the first caution, else "every check passed".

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

Source: `decision.decide`, the numbered step in brackets. Three terms in the table:

- Level `gate` means the level follows the gate named in the *Fires when* column: caution for a gate set to warn, block for refuse.
- `pass_px` is `--pass-px` (1.0).
- `warn_px` is `--warn-px` (3.0).

| Code | Level | Fires when | Fix text (pattern) |
|---|---|---|---|
| `solver_numerical_failure` [1] | block | a bundle-adjustment stage hit a non-finite cost. In `calibrate_scenario` this aborts the run first (error, nothing written), so the reason appears only when `decide` is called directly. | "check the detections and camera models for NaN/inf or points outside the lens model" |
| `not_converged` [1] | gate: `convergence_gate` | final adjustment status is not `CONVERGED` | "raise number_iterations, or remove the views the report lists as outliers" |
| `lens_seeded` [1] | caution | a camera's starting lens came from a fallback seed instead of a fit | "give camera C a starting lens (cam_params_path) or more frames" |
| `frames_unsupported` [1] | caution | a board pose does not fit its corners: fewer than 75% of them lie within the support band (`solver.frame_support[*].supported` false). The reason names up to 5 frames with their supported and observed corner counts and counts the rest, for example "1 board pose(s) do not fit their corners: frame 44 (4 of 36 corners within 3.0 px); a mis-identified board or a wrong pose, down-weighted by the robust solve" | "add exclude_views entries for these frames or capture them again" |
| `camera_not_linked` [2] | block | camera is outside the reference camera's group of shared views (`audit.camera_components`) or in `solver.unlinked_groups`; its pose is a placeholder | "capture at least 10 frames where camera C and camera P see the same board at the same time, tilting the board 20-40 degrees between frames; fill its empty image regions (...)" |
| `audit_<kind>` [3] | block; `frame_weak`: gate `audit_gate` | an audit finding (relative eigenvalue < 1e-6) of that kind. Skipped: `disconnected_component`; `global_gauge` when any camera is `camera_not_linked`; `extrinsic_weak` for such a camera. Duplicates folded. | per kind, see below |
| `camera_no_data` [4] | block | camera has 0 corners or a NaN median | "check camera C's images and board detection" |
| `camera_fit_bad` [4] | block | median > `warn_px`, or more than 50% of the camera's corners are gross (>= 5 px, `report.GROSS_PX`). A camera whose shared-frame poses disagree from frame to frame (offset frame numbering) starts from its most consistent edge with a `RuntimeWarning` (`extrinsics.py`), and this reason then blocks it if the fit fails | "check camera C's frame numbering against the other cameras ..., its lens model and starting intrinsics" |
| `camera_fit_weak` [4] | caution | not bad, and median > `pass_px`, or RMS over non-gross corners > 2 x `pass_px` | "calibrate camera C's lens on its own and check its worst views" |
| `camera_gross_corners` [4] | caution | more than 2% of the camera's corners are gross (>= 5 px), or, below that share, at least one frame that passes the support check has a gross corner in this camera (`solver.frame_support[*].gross_by_cam`), as a partly mis-identified board does. The reason names up to 5 such frames, worst first, for example "8 of camera 0's corners (0.4%) are more than 5 px off, in frame 44 (8 of 36); the robust solve down-weights them". Frames already reported by `frames_unsupported` are not named again. Can accompany `camera_fit_weak` | "inspect camera C's detection overlays for mis-detected corners or bad views and exclude them (exclude_views)"; with named frames, "inspect camera C's detection overlays of frame F for ..." |
| `camera_coverage_low` [5] | gate: `coverage_gate` | share of the camera's corners within 3.03 x `noise_bound` px is below `min_camera_coverage` (0.75) | "check camera C's detections and lens model; its views may be from another board" |
| `intrinsics_shared` [6] | caution | intrinsics held fixed and two or more cameras have identical supplied lens parameters (same model, 9-decimal match) | "calibrate each of these cameras on its own (intrinsics session) and use those lenses" |
| `lens_unbounded` [7] | block | `lens_gate` not `off`, intrinsics free, and the widened median lens 1-sigma is unbounded (a camera with one frame, or a singular lens block) | "fill the empty image regions (...)", else "add views that put the board across the whole image, including corners" |
| `lens_uncertain` [7] | gate: `lens_gate` | widened median lens 1-sigma > limit (`max_lens_sigma_px`, else `noise_bound`, else 1 px); widening t(0.975, frames-1)/z(0.975) | same "fill the empty image regions" text |
| `lens_edge_uncertain` [7] | caution | median passes but the 95th-percentile 1-sigma > 3 x limit | same |
| `lens_at_bound` [7] | gate: `lens_gate` | a lens parameter sits at an optimizer bound (relative tolerance 1e-6) | "check camera C's lens model choice" |
| `lens_crossval` [8] | gate: `crossval_gate` | half the median lens difference between the two half-data solves > limit (cameras with >= 3 frames per half) | "add views of camera C across its whole image, or validate on a second capture" |
| `link_undetermined` [9] | block | uncertainty computed and a pair that includes the reference camera is not identifiable (singular information matrix) | "fix the observability findings first; with free intrinsics, check the lens model's starting values" |
| `link_uncertain` [9] | gate: `uncertainty_gate` | a pair that includes the reference camera has widened rotation sigma > `max_rotation_sigma_deg` or centre sigma > `max_centre_sigma` | "capture about N more frames where camera C and camera P both see the board" + axis advice; N = frames x (sigma/limit)^2 - frames |
| `link_limits_unset` [9] | info | uncertainty computed, both limits unset, and at least one pair has a rotation sigma | "set max_rotation_sigma_deg and max_centre_sigma to what your application needs" |
| `sigma_assumes_exact_lens` [9b] | info | intrinsics held fixed and uncertainty computed | "use per-unit lenses calibrated for each camera, and validate on a second capture" |
| `fixed_lens_disagrees` [9b] | caution | intrinsics fixed, then one joint re-solve with every lens free (`validate.lens_consistency`, a Hausman-type test): the Mahalanobis distance of camera C's pose shift under the free solve's covariance exceeds the threshold of `validate.pose_threshold`: Hotelling T^2 for a covariance from G frames (`3 nu / (nu - 2) F(3, nu - 2)`, `nu = G - 1`) with Bonferroni over the rig's tests at a family rate of 0.01 (`validate.FAMILY_ALPHA`); chi-square(3) when G is unknown, in rotation or in centre, tested separately. A wrong reference lens moves every camera. `z` = sqrt(max d^2 / 3), for display. Status `unknown` (no covariance) gives no reason. Message includes the focal change in percent. | "calibrate camera C's lens on its own (per-unit, not copied from a sibling camera) and re-run" |
| `gate_refused` [9c, 11] | block | a refusal message not modelled by another reason (`accuracy_gate: refuse`, caller-supplied); also added for a fired `refuse` gate (`gate_refusals`) when no other reason is already `block` | "see the reason above; the gate was configured to refuse" |
| `truth_failed` [10] | block | independent ground truth `EVALUATED` and `limit_checks.all_pass` is false (whatever `accuracy_gate` is) | "see the reference comparison table; re-check the camera mounts" |
| `validation_disagrees` [10] | block | second-capture comparison: a camera's rotation or centre d^2 under the sum of both sessions' covariances exceeds the threshold of `validate.pose_threshold`: Hotelling T^2 for a covariance from G frames (`3 nu / (nu - 2) F(3, nu - 2)`, `nu = G - 1`) with Bonferroni over the rig's tests at a family rate of 0.01 (`validate.FAMILY_ALPHA`); chi-square(3) when G is unknown. All failing cameras form one item | per camera: "the fixed lens is also flagged; calibrate it per unit and validate again" when its lens is flagged, else "check the mount (did it move between captures?), then the lens" |
| `validation_incomplete` [10] | caution | a camera could not be compared: missing from the second session, no covariance in one session, or too few frames | "make sure every camera sees the board in the second capture and that uncertainty_gate is not off" |
| `validation_session_unusable` [10] | caution | the second capture's own decision is DO NOT USE | "fix the second capture (see validation/calibration_report.txt) and validate again" |
| `validated` [10] | info | every camera was compared and agrees (`decision.add_validation`) | "no action" |
| `not_validated` [10] | info | no second capture given (`validate_config` unset) | "set validate_config to a second capture of the rig before relying on the poses" |
| `config_warning` [11] | caution | one per config warning: unknown key, or an MC-Calib key that is ignored | "fix or remove the config key" |

Measured false-alarm rate of both tests, on 4-camera manufactured rigs with exact lenses that did not move (200 rigs per frame count):

- The second-capture test flagged 0 of 300 cameras at each of 10, 20 and 40 frames.
- The lens test flagged at least one camera on 3 of 200 rigs at 10 frames, 2 of 200 at 20 and 2 of 200 at 40 (target: 1% per rig).

The list of codes and levels is generated from the source by this script (it parses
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

### `audit_<kind>` fix text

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
