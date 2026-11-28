# ADR-0037 — A calibration writes a 1 KB conversion-ready export, and a picture of it

- **Status:** Accepted (recorded 2026-11-28)
- **Relates to:** ARC-ADAPT, ARC-IO, FR-ADAPT-001, FR-ADAPT-003, FR-IO-006, NFR-NUM-007

## Context

`convert()` (FR-ADAPT-001) re-fits a target model to the source lens using only the lens and
the image size. A direct calibration of the target on the original images knows two more
things: where the board was seen, and that the corners of one view move together under one
rigid pose. On four real fisheye cameras (130–190°), lens-only conversion landed more than 1%
above a direct calibration of the target in 3 of 24 fair cases (worst +1.70%).

Two summaries of the data without poses fell short of the 1% goal on the hardest camera (a
190° lens, KB → DS): ray-density weights (+1.59%), and a pixel information matrix with the
poses marginalised (+4.51%; its linearisation over-predicts the refit cost by 22%, 61 873 vs
50 843). Keeping a small set of representative board views — the solved pose and the
detected-corner mask of each — and re-fitting the target with the poses free met it.

## Decision

1. **The export is `lensinfo.dsl`, format DSLI v2** (`ds_msp.io.lensinfo`): the model by name,
   its parameters, the image size, the planar board lattice, a robust scale, and about 95
   views chosen by k-medoids over the calibration's views, each an 8-bit pose, a 4-bit weight
   and the detected-corner mask. At most 1024 bytes by default; CRC32 over everything. No
   images, corner pixels or logs. An origin byte says whether the file is a calibration or a
   conversion (version 1, without it, is still read as a calibration).
2. **Conversion re-fits with the poses free** (`ds_msp.adapt.convert_from_lensinfo`): the
   stored corners are drawn through the source lens without noise and the target is fitted
   jointly with every view's pose, seeded by lens-only `convert()`. Only `project`,
   `from_params` and `param_bounds` of the target are used, so models added later work too.
3. **Calibrations write it by default.** `ds-msp-calibrate` writes `lensinfo.dsl` and
   `lens.png` into `save_path`; a rig calibration writes one pair per camera under
   `lensinfo/`. `--no-lensinfo` / `lensinfo: false` turns it off. A target whose corners do not
   lie on one planar lattice is skipped with a note; the calibration is never lost to it.
4. **`lens.png` is a picture first.** It draws the stored views through the lens over rings of
   constant incidence angle and carries the payload in a private PNG chunk (`dsLi`), exact
   through any byte copy. QR codes are added only on request (`lensinfo_png_qr`,
   `ds-msp convert --png PATH --qr`), for a picture that must survive a screenshot.
5. **Pixels are never trusted without the CRC.** Reading tries the chunk, then the QR codes,
   and returns bytes only when the CRC matches; otherwise it raises with the reason.
6. **A pinhole target is fitted over a field of view it can represent.** RadTan divides by
   depth, so corners at or beyond 90 deg off axis are never fitted. Unless a field of view is
   given, the widest one (10 deg steps) that RadTan fits within 1 px RMS is chosen, and the
   report lists the sweep and the corners left out. A fit with an RMS of a quarter of the image
   diagonal or more is not converged (the rule `convert()` already used), and the command
   writes nothing. On a 190 deg benchmark camera, fitting every corner gave 150,000 px RMS; the
   chosen 130 deg field of view gives 0.62 px.

7. **A converted file keeps the original calibration.** Converting writes a lensinfo that holds
   the original calibration unchanged plus the converted lens (its parameters, fit RMS, valid
   field of view and fit reach, 30-50 bytes). Converting that file again starts from the
   original, never from the converted lens: in a chain of conversions each generation equals
   one conversion of the original. Writing the converted lens as a calibration instead was
   measured on two benchmark cameras over five generations: the error never grew after a step,
   but it locked in at the worst model in the chain (a 140 deg camera: KB after an EUCM step
   scored 3.25 px on the photos against 0.35 px converted straight from the original; after a
   DS step, 5.29 px), and a RadTan step cut later generations to its field of view until no
   views were usable.

## Consequences

- Another model can be had later within about 1% of calibrating it directly: 0 of 174 fair
  real-camera runs above +1% (worst +0.52%, median −1.75%) at 1024 B, over 7 model pairs on 4
  cameras (78 of 252 runs excluded as unfair; see the how-to). Models added later use the same
  fit; the 1% result is measured on the tested pairs only, all with fisheye targets.
- A RadTan model converted from a wide fisheye is valid only inside the field of view in its
  report; using it outside that range is the user's call, and the report says so.
- A converted file is the original's size plus the converted lens (about 1.06 KB from a
  1 KB calibration); the calibration's own view budget, and so the measured accuracy, is
  unchanged.
- The export is not an input to `convert()`, whose contract stays lens + resolution only.
- The QR path depends on OpenCV's QR encoder and detector. The tested range and the measured
  behaviour of OpenCV 4.7 and 5.0 are recorded in `docs/process/quality/COMPATIBILITY.md`.
- View selection is deterministic per environment but not bit-identical across NumPy/OpenCV
  versions; conversions from the two files agree (same document).
- A new public command (`ds-msp convert`) and a new file format: a format change bumps the DSLI
  version byte, and readers refuse versions they do not know.
