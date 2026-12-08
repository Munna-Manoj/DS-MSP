# ADR-0044 — Check the radial seed against the pinhole seed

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

Every camera with a radial seed also runs the pinhole seed as a check, and the pinhole seed
replaces the radial seed only when it is clearly better on the same views
(`ds_msp.calib.camera_seed.fit_camera_views`).

1. **No radial seed.** The pinhole seed on every view with 6 or more points is the camera's seed,
   as before.
2. **Check views.** With at most 12 single-board views, all of them are used and the pinhole seed
   is fitted on every 6+ point view. With more, 12 views spread evenly over them are used and the
   pinhole seed is fitted on those. The pinhole fit is most of a camera's seed time and is linear
   in the views.
3. **Score.** Each lens is held fixed. Every check view is posed on its own by deterministic
   GNC-TLS on the bearings that lens gives, and every point is projected. The score is the median
   pixel error. A lens is never refined for its score, so a pinhole fitted on a fused multi-board
   target cannot win on a refit the returned model never had.
4. **Selection.** The pinhole seed replaces the radial seed only when its median is below 0.9 times
   the radial median. Where both seeds reach the same lens their medians differ by 0 to 4% (25
   such cases in the evaluation); a wrong radial lens is several times worse (0.17 to 0.61 px
   against about 0.04 px on the sample rig). A tie keeps the radial seed.
5. **Confirmation.** A pinhole seed that wins on the 12-view subset is fitted again on every view
   and must win again, by the same rule, scored on every board view. A subset fit of a lens type
   that does not suit the lens can look better than it is on its own views (measured: RadTan on
   the 130 degree MC-Calib camera 0, 0.42 px on the subset against 0.92 px on all views).

The winning record is returned as fitted, with both scores in `fit["seed_median_px"]`. The rig
front end, single-camera calibration and the Studio lens check call the same function; the lens
check keeps any lower median, as it reports the lowest error a lens type reaches.

## Consequences

- Seeding stays deterministic. Both seeds and the score use no random sampling.
- Seed time per camera, measured on one machine: 0.29 to 1.32 s for the one-camera guide sample
  (MC-Calib camera 0, Kannala-Brandt), 0.69 to 1.26 s and 0.60 to 1.15 s for the stereo sample,
  0.21 to 0.79 s for the rig-sample cameras where the radial seed applies, and no change where
  it does not. A camera whose pinhole seed wins the check pays for the full pinhole fit as well
  (about 6 to 8 s on MC-Calib camera 0 with Double Sphere, UCM, EUCM and RadTan).
- On the Studio guide samples and MC-Calib camera 0 every final intrinsic and reported error is
  unchanged.
- The 5 px check stays, so a radial fit far from the data is never a candidate.

The evaluation is in `tests/calib/test_camera_seed_selection.py` and
`tests/realdata/test_rig_sample_seed.py`.
