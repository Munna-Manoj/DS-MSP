# ADR-0044 — Keep the lower-median of the radial and pinhole seeds

- **Status:** Accepted (recorded 2026-12-05)
- **Partially supersedes:** ADR-0030 (the rule that the pinhole seed runs only as a fallback)
- **Relates to:** ARC-CALIB, ARC-RIG, FR-CALIB-001, FR-CALIB-010, FR-RIG-001

## Context

ADR-0030 seeds each camera from printed boards with the radial alignment constraint and keeps the
earlier pinhole seed as the fallback, used only when the radial fit is missing or its median is
above 5 px. The radial alignment constraint (Tsai 1987) assumes square pixels: the pixel offset
from the principal point points along the ray's azimuth only when `fx = fy`.

The MC-Calib Blender `Scenario_2` rig has five radial-tangential cameras with `fx` about 1579 and
`fy` about 2105 (`fy / fx = 1.33`) and a horizontal field of view of about 60 degrees. On the full
capture the radial seed fits cameras 0, 1 and 4 correctly and finds no lens for cameras 2 and 3.
On subsets of 4 to 8 board views it settled in lenses of 31 to 49 degrees at medians of 0.17 to
0.61 px. These pass the 5 px check, so they were kept, although the pinhole seed reaches about
0.04 px on the same views. A synthetic camera with the same `fy / fx` reproduces it: 2 of 10
four-view sets give a focal about twice the truth at 0.43 and 0.57 px. A later global bundle
adjustment can recover from a wrong seed, but a seed in the wrong basin is not something to rely on.

## Decision

Every camera runs both seeds, and the one with the lower median pixel error on the same views is
kept (`ds_msp.calib.camera_seed.fit_camera_views`).

1. **Candidates.** The radial seed on the single-board views, gated at 5 px as before, and the
   pinhole seed on the views with 6 or more points. Each counts only when it produced a fitted model.
2. **Score.** Each candidate keeps its lens fixed. Every single-board view is posed on its own by
   deterministic GNC-TLS on the bearings that lens gives, and every point is projected. The score is
   the median pixel error. The lens is not refined for the score, so a pinhole fitted on a fused
   multi-board target cannot win on a refit that the returned model never had.
3. **Selection.** The lower median wins. On a tie the radial seed is kept. The winning record is
   returned as fitted, with both scores in `fit["seed_median_px"]`.

The rig front end, single-camera calibration and the Studio lens check call the same functions.

## Consequences

- Seeding stays deterministic. Both seeds and the score use no random sampling.
- Seed cost rises, because the pinhole seed now always runs. Measured on one machine, per camera:
  +4.1 s for the one-camera guide sample (MC-Calib camera 0, Kannala-Brandt), +4.1 and +4.3 s for
  the stereo sample, +0.8 to +1.7 s for the three rig-sample cameras where the radial seed had
  applied, and no change where it had not.
- On the Studio guide samples and MC-Calib camera 0, every final intrinsic is unchanged and every
  reported error changes by less than 1e-7 relative. Where both seeds reach the same lens, which one
  is kept does not matter for the result.
- The 5 px check stays, so a radial fit far from the data is never a candidate.

The evaluation is in `tests/calib/test_camera_seed_selection.py` and
`tests/realdata/test_rig_sample_seed.py`.
