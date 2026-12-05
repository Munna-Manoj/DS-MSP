# ADR-0045 — Pick a standard lens by its fit, not by width alone

- **Status:** Accepted (recorded 2026-12-05)
- **Partially supersedes:** ADR-0034 (the remaining limitation: Measure my lenses picks Fisheye at 100° or wider)
- **Relates to:** ARC-UI, FR-UI-011, ADR-0034

## Context

**Measure my lenses** in Studio set the lens type from the measured width alone. The standard
lens type was picked under 100 degrees across. At 100 degrees or wider, Fisheye (Kannala-Brandt)
was picked, unless the user had already chosen another fisheye type that fits. The rule was
coded twice, once in `ds_msp/studio/advisor.py` and once in the page (`chosenFor`).

On five rendered 25-camera rigs (S1b, S2, S3, S4 and S5) whose lens types are known, Studio
picked Fisheye for all 125 cameras. The rigs have 48 standard lenses 106 to 109 degrees wide,
plus Kannala-Brandt, Double Sphere, UCM and EUCM fisheyes. Measured on the current code, with
the worst camera after a best rigid fit to the truth:

| Rig | True types | All Fisheye |
|---|---|---|
| S1b | 0.40 mm, 0.017° | 2.36 mm, 0.169° |
| S2 | 0.67 mm, 0.017° | 10.06 mm, 0.209° |
| S3 | 0.23 mm, 0.004° | 1.62 mm, 0.124° |
| S4 | 0.31 mm, 0.010° | 1.38 mm, 0.088° |
| S5 | 3.05 mm, 0.025° | 3.13 mm, 0.025° |

S5 has only EUCM lenses, and Fisheye on them changes the result by 0.08 mm. Each candidate type
was fitted to the 12 sample views Studio uses per camera, and the median pixel error compared:

- On the Double Sphere, UCM and EUCM lenses, Kannala-Brandt, Double Sphere and EUCM came within
  about 5% of each other. The pixel error does not tell these types apart on these views.
- On the 48 standard lenses, the standard type's median was 0.65 to 0.98 times the Kannala-Brandt
  median.
- On the 77 fisheye lenses, it was 3.3 to 38 times.

On these 125 rendered cameras, the pixel error separates a wide standard lens from a fisheye
without overlap. Among fisheye types it does not separate them, and on these rigs that choice did
not move the extrinsics.

Ten rule variants were scored on picks (`percam` fits of the 125 cameras). The baseline and three
rules were also run through the rig calibration and scored against the truth (worst camera, mm):

| Rule | S1b | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| Width only (before) | 2.36 | 10.06 | 1.62 | 1.38 | 3.13 |
| Lowest median, 10% tie to Kannala-Brandt | 0.39 | 1.73 | 0.59 | 0.37 | 3.13 |
| BIC on the posed residuals | 0.39 | 0.62 | 0.41 | 0.30 | 3.42 |
| Standard type when within 1.1 times the fisheye reference (chosen) | 0.39 | 0.67 | 0.23 | 0.31 | 3.13 |

Standard lenses left at Kannala-Brandt, of 48, by each rule scored on picks:

- Width only (the baseline): all 48.
- Lowest median with a 10% tie margin, and held-out (3-fold) median with a 10% tie margin: 9 each,
  whether ties go to Kannala-Brandt or to the type with fewest parameters. On those 9 lenses the
  two medians fall within 10% of each other.
- Held-out median with no margin, and BIC on the posed residuals: 1 each (BIC's is on S3).
- Lowest median with no margin, and the chosen rule at a factor of 1.1 or 1.3: none.

The rules without a margin, and BIC, also switch among fisheye types on differences of a few
percent. On S5, BIC's switches among fisheye types gave 3.42 mm against 3.13 mm. The 10% margin
rule's picks on S5, and the chosen rule's picks on S3 and S5, equal either the true types or all
Fisheye, so those cells are the true-type and all-Fisheye runs.

## Decision

1. The advisor returns `pick`, the type Studio sets when asked to choose, and the page uses it
   unchanged. The rule now lives in one place.
2. `pick` is the standard type under 100 degrees, as before.
3. At 100 degrees or wider, `pick` is the standard type when its median error on the same views
   is at most 1.1 times the fisheye reference (`STANDARD_TIE_RATIO`).
4. Otherwise `pick` is Fisheye, or the fisheye type the user chose when it fits.
5. When Studio picks the type (Measure my lenses), the measurement fits the standard type to a
   wide lens whatever type the camera has at that moment, such as Fisheye from a loaded config or
   from an earlier measurement. The pick therefore never depends on the starting type. A camera
   still at the default standard type gets both medians from one measurement and needs no second
   one. When values are typed in, only the chosen type is judged, as before.

## Consequences

- On the five rigs the picks give the true-type extrinsics:
  - 0.23 to 0.67 mm on S1b to S4
  - 3.13 mm on S5, against 3.05 mm with the true types
- A wide fisheye lens is still picked as Fisheye, not as its exact type. Choosing among fisheye
  types by pixel error was not supported by these measurements, and was not needed for the
  extrinsics here.
- Time is unchanged for lenses under 100 degrees, and for wide lenses starting at the default
  standard type: a fisheye lens is still measured twice, and a wide standard lens now once instead
  of twice. A wide lens that starts at a fisheye type pays one extra fit of the standard type.
- The guide samples keep their picks:
  - the 130 degree one-camera sample: Fisheye at 0.30 px; the standard type reached 0.72 px, 2.4 times
  - the 58 to 60 degree stereo and rig samples: standard
- The factor 1.1 sits between the measured ratios of 0.98 and 3.3. It is not fitted to one rig.
  Standard lenses with stronger distortion than these were not measured.
- The evidence is rendered images with known lenses. It is not a real capture.
