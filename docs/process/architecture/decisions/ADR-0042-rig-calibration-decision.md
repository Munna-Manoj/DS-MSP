# ADR-0042 — One decision per rig calibration, with what to fix

- **Status:** Accepted (recorded 2026-12-03)
- **Relates to:** ADR-0006, ADR-0012, ADR-0041, FR-RIG-021, FR-RIG-023, FR-RIG-027, FR-RIG-028,
  FR-RIG-038, FR-RIG-039, FR-RIG-040, FR-RIG-041, NFR-NUM-015

## Context

A rig calibration ran up to nine checks (solver status, camera coverage, observability audit,
lens sigma, lens cross-validation, extrinsic uncertainty, accuracy against independent truth,
certificate, reprojection fit). The command's verdict and exit code came from the reprojection
fit alone (`report.verdict`, exit 0 for PASS/WARN). Measured on the 20-sensor lab rig and its
subsets (2026-12-03):

- a camera with no shared view to the rest of the rig was written at an identity placeholder,
  about 3.7 m from its real position, and the run printed PASS with exit 0. The audit named the
  problem only in a warning;
- with free double-sphere lenses, every pair's uncertainty was unidentifiable while the
  acceptance file said `within_limits: true` and the verdict was PASS;
- scaling one camera's fixed focal length by 1.01 moved that camera 14-16 mm (14-68 times its
  reported 1-sigma). The verdict stayed PASS, and for one camera the reprojection error
  improved;
- with 10% of the corners displaced by 20 px, the robust solve moved the extrinsics by at most
  0.32 sigma, yet the verdict was FAIL (exit 1) and blamed the lens periphery;
- a gate set to `refuse` raised before anything was written, so the user got a stack trace
  instead of the reason and the fix.

The report's pose table also mixed conventions: the rotation axis was that of reference ->
camera, while the centre and the YAML pose are camera -> reference (stereo cam 1: report axis
[+0.99, +0.08, +0.10], YAML [-0.992, -0.081, -0.095], 39.454 deg).

## Decision

1. **One decision** (`rig/decision.py`, pure NumPy). Every check becomes a reason with a level
   (`block`, `caution` or `info`), the cameras or link it concerns, what was measured and a
   concrete fix. The decision is the worst level: `DO_NOT_USE` (exit 3), `PROCEED_WITH_CAUTION`
   (exit 2) or `PROCEED` (exit 0). Exit 1 stays reserved for errors. The rule is monotone:
   adding a reason never improves the decision.
2. **What blocks.** A camera with no chain of shared views to the reference; an unidentifiable
   pose uncertainty; a structural observability finding; a camera whose median exceeds the warn
   bar or with more than half of its corners beyond 5 px (wrong frame association or lens); a
   lens with no bound; an independent-truth or second-session disagreement; any gate configured
   to `refuse`.
3. **Robust fit judgement.** Per camera, judged on the median and the RMS of corners within 5 px.
   Gross corners are judged by their share, because the robust solve down-weights them; a share
   above 2% is a caution with the count.
4. **Capture guidance per link.** For a weak or missing link, the fix names the partner camera
   (smallest optical-axis angle among linked cameras), the empty image regions (3 x 3 grid, <1%
   of corners), the additional frames from `n (sigma / limit)^2` (1/sqrt(n) scaling), and the
   motion from the weakest direction of the pair's 6 x 6 covariance (depth: vary distance;
   lateral: spread across the image; roll about the axis: board off-centre; tilt: tilt the board).
5. **Validation.**
   - With fixed lenses, one extra joint solve with every lens free (`validate.lens_consistency`).
     Each camera's pose shift is tested like a Hausman test of nested estimators: if the fixed
     lens is right, the shift has covariance `P_free - P_fixed`, bounded by `P_free`, so its
     Mahalanobis distance under the free solve's covariance (rotation and centre separately)
     is a conservative test. A disagreement raises a caution naming the focal change. The fixed
     solve's sigma is not used: it assumes the lens is exact. One joint solve cannot attribute a
     shift to one lens: a wrong reference lens moves every camera, and the reason says so.
   - `validate_config` names a second capture of the same rig. It is solved with this run's
     lenses held fixed, and every camera's pose relative to the reference is compared by
     Mahalanobis distance under the sum of both sessions' covariances, rotation and centre
     separately. A camera missing from either session or without a covariance is a caution
     (`validation_incomplete`), never a pass; "validated" needs every camera checked. A second
     session whose own decision is DO NOT USE is a caution.
   - Thresholds (`validate.pose_threshold`): the clustered sandwich covariance comes from G
     frames, so d^2 is Hotelling T^2, `3 nu/(nu-2) F(3, nu-2)` with `nu = G - 1`, and every test
     of a rig is Bonferroni-corrected at a family rate of 0.01. Plain chi-square(3) per camera
     failed correct, unmoved rigs: with exact lenses at 20 frames, 3-4 of 45 cameras in the
     session test and 10-13 of 90 in the lens test (Monte Carlo simulation). After the change, on
     a manufactured 4-camera rig at 20 frames: session test 0 of 60 (was 1 of 60), lens test 2
     of 120 (was 4 of 120). At 60 frames: 0 for both. A larger run (4-camera manufactured
     rigs, exact lenses, rig unmoved, 200 rigs per frame count): session test 0 of 300 cameras
     at each of 10, 20 and 40 frames; lens test, rigs with any camera flagged, 3 of 200 at 10
     frames (95% interval about 0.3-4.3%), 2 of 200 at 20 and 2 of 200 at 40, against the 1%
     family rate.
   - A scalar `distance / worst-axis sigma` is not used. It mixes a 3-D norm with a 1-D sigma
     and missed a 0.29 deg rotation that had d^2 = 324.
6. **Refusal writes the reason, never the result.** A refusing gate no longer raises before
   anything is written. The calibration outputs are still not created or overwritten, so a
   previously accepted result in the folder stays. Only `calibration_refused.json`, and from the
   CLI `calibration_refused_report.*`, are written. Then `CalibrationRefused` (a `RuntimeError`)
   is raised. A numerical failure still raises at once and writes nothing, because no estimate
   exists.
7. **Configured cameras without data block.** A configured camera that found the board in no
   image is a `camera_no_data` block, not silently dropped from the result.
   **Audit: disconnected cameras from the view graph.** Each camera component without the
   reference adds exactly 6 null directions (residuals depend on `T_c T_k` only). These are
   named from the co-observation graph as one `disconnected_component` finding. Naming them one
   eigenvector at a time depended on the LAPACK basis of a repeated eigenvalue. Repeated
   findings are merged, with a direction count.
8. **One line per finding, root cause first.** Cameras with the same finding are folded into one
   item naming every camera and the worst case. Within a level, causes are listed before their
   consequences: a camera with no link to the reference is the headline, and the singular
   uncertainty it causes for every other link is not repeated (those cameras show
   `unverified`). Session disagreements form one item whose fix sends cameras with a flagged
   fixed lens to a per-unit lens calibration and the others to a mount check.
9. **Frame association at start-up.** Each camera-graph edge keeps only samples that agree (2 deg,
   1.5% of the median range); a camera with no consistent edge is named in a warning and starts
   from its best edge, and the decision blocks it if its fit fails (a camera whose frames were
   shifted by one: median 96.7 px, DO NOT USE). Refusing at start-up instead also refused
   correct cameras whose starting poses were noisy (free double-sphere lenses).
10. **Pose convention.** The report's rotation axis/angle is camera -> reference, like the centre
   and the YAML; `T_ref_c` is added next to `T_c_ref`.

## Consequences

- Scripts that treated any non-zero exit as failure now see 2 for usable-with-caution. Studio
  treats 0 and 2 as a usable result and 3 as "do not use".
- A fixed-lens run costs one extra joint solve (`lens_consistency_check`, default on).
  `validate_config` costs one solve of the second capture.
- `test_gauge_positive_control...` now counts the six gauge directions through `n_directions`
  of one merged finding.
- The extrinsic sigma remains conditional on the lenses and on independent frames. The
  decision says so when the lenses are fixed. Cross-session tests on the lab rig still show
  1.9-2.6x excess over the stated covariance with shared family lenses, which is why second-
  session validation exists.
