---
description: "Read rig calibration evaluations on published MC-Calib image sequences, including dataset scope and diagnostic results."
---

<span id="ds-msprig-on-real-camera-rigs-evaluation-against-mc-calib"></span>

# Compare rig calibrations on real image sequences

DS-MSP and MC-Calib estimated the same rigs from seven public image sequences and one two-camera capture. The physical camera positions were not independently surveyed. Compare the two estimates to see where they disagree. Agreement alone cannot tell you how close either estimate is to the physical rig.

<details class="field-guide" markdown="1">
<summary>How do you compare two estimates without a physical survey?</summary>

Use this separate TUM-VI pair to compare the fitted board origins after applying a reference transform. Agreement is evidence of consistency. The MC-Calib studies below use their own captures.

<div data-field="extrinsics"></div>

</details>

Results 1 to 4 were measured with the code released as ds-msp 0.19.0.

The main comparisons use held-out real images. A separate synthetic uncertainty check is identified in Result 5. MC-Calib is a comparison reference, not independent physical ground truth.

## The rigs

| Sequence | Cameras / lens type | Boards / frames per camera |
|---|---|---|
| Seq00 stereo | 2 / pinhole | 6 / 1478 |
| Seq01 non-overlapping | 8 / pinhole | 8 / 1215 |
| Seq02 overlapping | 6 / pinhole | 1 / 916 |
| Seq03 hybrid | 2 / 1 pinhole + 1 fisheye | 1 / 1952 |
| Seq04 converging | 8 / pinhole | 6 / 1595 |
| Seq05 non-overlapping | 6 / pinhole | 2 / 1174 |
| Stereo fisheye | 2 / fisheye | 1 / 55 |
| Private RealSense rig | 2 / pinhole | 2 (faces of one double-sided board) / 35 |

"Non-overlapping" means some cameras never see the same board at the same time. Those rigs are
linked through boards rigidly fixed to one another.

The private rig's two cameras face each other about 1.19 m apart. Each sees only its own face of
the board. Its images are not published.

## How it was measured

```mermaid
flowchart LR
    A[Raw images] --> B[Split by frame number<br/>every 3rd frame held out]
    B --> C[Training frames]
    B --> D[Held-out frames]
    C --> E[DS-MSP calibration]
    C --> F[MC-Calib v1.5.0 calibration]
    E --> G[Held-out reprojection]
    F --> G
    E --> H[Held-out triangulation<br/>vs the printed board]
    F --> H
    E --> I[Extrinsics vs MC-Calib]
```

- **Held-out reprojection.** The calibrated cameras stay fixed, and only the board pose of each held-out frame is refit. This tests generalization to unused observations, but refitting board poses can absorb some calibration error.
- **Held-out triangulation.** Every board corner seen by two or more cameras is triangulated with the calibrated rig and compared with the printed board. The reference is the known board geometry, rather than the other tool’s output. The check still depends on detections, board dimensions, and the fitted cameras.
- **Extrinsics vs MC-Calib.** This is the rotation and camera-centre difference for every camera pair. MC-Calib is a reference, not ground truth.

MC-Calib ran with `refine_corner` set to 0, because setting it to 1 crashed intermittently in our build of v1.5.0 (OpenCV 5.0, Ceres 2.2). DS-MSP has no corresponding corner-refinement step.

Results 1 and 2 run the full CLI on the training images: detection, calibration, then the held-out checks. Results 3 and 4 reuse cached detections and estimate the intrinsics. Result 4 also varies the camera model.

<span id="result-1-accuracy-against-mc-calib"></span>

## Result 1: agreement with MC-Calib

DS-MSP used the same lens model as MC-Calib: `radtan` (Brown) for pinhole lenses and `kb`
(Kannala–Brandt) for fisheye lenses. On Seq03 that is radtan for the pinhole and kb for the
fisheye.

| Sequence | Held-out RMS MC / DS (px) | Rotation / center difference |
|---|---|---|
| Seq00 stereo | 0.567 px / 0.556 px | 0.148° / 0.23 mm |
| Seq01 non-overlapping | 0.340 px / 0.324 px | 0.128° / 1.55 mm |
| Seq02 overlapping | 0.391 px / 0.392 px | 0.012° / 0.10 mm |
| Seq03 hybrid | 0.119 px / 0.118 px | 0.024° / 0.20 mm |
| Seq04 converging | 0.411 px / 0.411 px | 0.053° / 1.15 mm |
| Seq05 non-overlapping | 0.333 px / 0.333 px | 0.137° / 0.94 mm |
| Stereo fisheye | 0.310 px / 0.270 px | 0.009° / 0.04 mm |

On all seven rigs, DS-MSP's extrinsics agree with MC-Calib's to within 0.15° and 1.6 mm per camera pair. Its held-out RMS values are close to MC-Calib’s. Seq02 is slightly higher (0.392 versus 0.391 px).

Three end-to-end runs per sequence on a pre-release build gave the same extrinsics to within 2×10⁻¹⁰° and 2×10⁻⁹ mm, and four of the seven sequences were bit-identical. 0.19.0 matches that build to within 10⁻⁴°.

For the repeatability check, compare the two rotation matrices directly. Subtract corresponding entries, square the differences, add them and take the square root. This gives the Frobenius norm in the numerator below. The angle between the rotations is in radians.

$$
\Delta\theta = 2\arcsin\left(\frac{\lVert R_1-R_2\rVert_F}{2\sqrt{2}}\right)
$$

Identical matrices give exactly zero by subtraction. Computing the angle from the trace of the relative rotation instead can lose precision near zero. In these runs that calculation reported differences of two to five millionths of a degree even for identical inputs.

## Result 2: a private two-camera rig

Both tools held the factory intrinsics fixed and solved only the extrinsics. Each fold holds out a different third of the frames, 12 per camera.

| Fold | Held-out RMS MC / DS (px) | Rotation / center difference |
|---|---|---|
| 0 | 0.983 px / 0.993 px | 0.028° / 0.74 mm |
| 1 | 0.838 px / 0.830 px | 0.028° / 0.47 mm |
| 2 | 0.890 px / 0.874 px | 0.031° / 0.85 mm |

| Fold | DS-MSP 1σ rotation / centre |
|---|---|
| 0 | 0.23° / 1.3 mm |
| 1 | 0.36° / 2.5 mm |
| 2 | 0.37° / 1.9 mm |

The tools agree to 0.03°, about a tenth of DS-MSP's reported 1σ. That 1σ is 5–8 times
Seq00's (0.046°), so 35 frames per camera cannot verify sub-0.1° accuracy on this rig. Two runs per fold
gave identical results.

Additional well-distributed board views can improve uncertainty. Inspect the reported standard deviation (1σ) in `calibration_acceptance.json`, and check independent observations; more frames alone do not guarantee improvement.

## Result 3: triangulated boards against the printed geometry

The scale error is the difference between the size of the triangulated board and the printed one.
The distance error is the RMS error over every corner-to-corner distance on a board.

| Sequence / boards | Scale error MC / DS (%) | Distance error MC / DS (mm) |
|---|---|---|
| Seq00 stereo / 440 | −0.028% / −0.034% | 0.319 mm / 0.319 mm |
| Seq01 non-overlapping / 221 | +0.013% / +0.018% | 1.541 mm / 1.544 mm |
| Seq02 overlapping / 295 | +0.009% / +0.010% | 0.765 mm / 0.764 mm |
| Seq03 hybrid / 301 | +0.014% / +0.014% | 0.414 mm / 0.413 mm |
| Seq04 converging / 1079 | +0.015% / +0.009% | 1.417 mm / 1.415 mm |
| Seq05 non-overlapping / 388 | +0.013% / +0.014% | 0.495 mm / 0.495 mm |
| Stereo fisheye / 19 | +0.416% / +0.260% | 1.179 mm / 0.933 mm |

The Seq03 DS-MSP row uses kb on both cameras. Both tools reproduce the printed boards equally well on the six large sequences. On the 55-frame
fisheye sequence, DS-MSP is closer to the printed geometry.

## Result 4: does the choice of camera model matter?

Each sequence was calibrated 20 times from scratch, with intrinsics estimated. The runs covered:

- every camera model on all cameras
- 13 random per-camera mixtures
- a radtan negative control on the fisheye rigs

All 140 recorded runs completed. The normal model-selection policy restricted `radtan` to pinhole lenses; the separately identified negative controls deliberately violated that policy. The study included models that have since been removed.

The table compares each run with DS-MSP's own reference fit with the MC-Calib lens models.

| Sequence | Plain models (radtan, kb, ucm, eucm, ds): median / max rotation difference | Runs including dsplus or ocam: median / max |
|---|---|---|
| Seq00 stereo | 0.25° / 0.52° | 0.32° / 0.69° |
| Seq01 non-overlapping | 0.22° / 0.32° | 2.4° / 12.3° |
| Seq02 overlapping | 0.16° / 0.20° | 2.7° / 26.4° |
| Seq03 hybrid | 0.19° / 1.42° | 0.13° / 11.1° |
| Seq04 converging | 0.40° / 0.96° | 5.0° / 29.9° |
| Seq05 non-overlapping | 0.27° / 0.32° | 8.6° / 22.5° |
| Stereo fisheye | 0.002° / 0.011° | 0.11° / 2.0° |

Three results stand out:

1. **Supported-model results were usually closer.** Most recorded differences were a few tenths of a degree, with larger maxima on Seq03 and Seq04. The stereo fisheye maximum was 0.011°. This is not an interchangeable-model guarantee.
2. **UCM is the exception on narrow pinhole lenses.** These UCM fits left larger differences, consistent with lens misfit affecting extrinsics: 1.42° on Seq03 and 0.96° on Seq04. DS-MSP does **not** warn about this yet.
3. **dsplus and ocam do not define a camera orientation.** Their extra intrinsic terms can trade off against camera rotation:
   - dsplus: the sensor tilt against rotation about x and y ([ADR-0027](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0027-dsplus-experimental.md)).
   - ocam: the affine stretch against roll ([ADR-0028](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0028-ocam-rig-roll.md)).

   The ray-based comparisons remained close: held-out reprojection and triangulation match MC-Calib in these runs. This result is why both models were later removed ([ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)).

A low reprojection error does not show that a model determines the rig. For a rig, use the simplest model that represents the lens (kb for fisheye, radtan for pinhole).

<span id="result-5-are-the-reported-uncertainties-honest"></span>

## Result 5: check the reported uncertainty

Every calibration reports a 1σ rotation and camera-centre uncertainty for each camera pair. Two checks on these real sequences test it:

- **Split-half.** Calibrate the even and the odd frames separately, then divide their difference by the combined 1σ. Over 8 datasets the pooled result has RMS 0.95 and 97% within 2σ, against 1.0 and 95% if the error bars are right.
- **Camera loops.** Calibrate every camera pair of Seq01 and Seq04 as its own rig, then chain three pairs around a triangle. The loop closes to within the propagated uncertainty: RMS 0.88 (Seq04) and 0.98 (Seq01).

On synthetic rigs with known truth, 94–97% of errors fall within 2σ across 13 test conditions.

The uncertainty covers random error only. On Seq00, the 0.148° difference from MC-Calib in Result 1 is 3.2 times DS-MSP's 1σ of 0.046°. This suggests systematic disagreement or limits in the random-error model; it does not identify the cause by itself.

Without ground truth, these sequences cannot say which tool is closer.

## Reproduce it

Results 1 and 2 drive the same held-out checks through `ds-msp-calibrate-rig --config`. That
driver is not part of this repository, and the private rig's images are not published.

`scripts/evaluate_rig_model_montecarlo.py` runs the camera-model study (Result 4) and the triangulation check (Result 3) end to end. It
needs the [source-example setup](learn/README.md#setup-once), MC-Calib’s `Real_Images` data, and its `configs/Real_images` directory. Use the active environment and run from the DS-MSP repository root. Adjust the two input paths to your local MC-Calib checkout.

Run the first four commands below, then run MC-Calib itself on `work/<sequence>/train` to create its reference output. Only after that, run `ref` with the resulting output directory, followed by `report`. The removed-model rows above cannot be reproduced with the current supported model set:

```console
$ python scripts/evaluate_rig_model_montecarlo.py split  Real_Images configs/Real_images work
$ python scripts/evaluate_rig_model_montecarlo.py detect work Seq03_hybrid
$ python scripts/evaluate_rig_model_montecarlo.py plan   work
$ python scripts/evaluate_rig_model_montecarlo.py run    work Seq03_hybrid all_kb
$ python scripts/evaluate_rig_model_montecarlo.py ref    work Seq03_hybrid <mc-calib output dir>
$ python scripts/evaluate_rig_model_montecarlo.py report work
```

MC-Calib ships no config for the stereo fisheye sequence. Use:

- `number_board: 1`
- `boards_index: [13]`
- 5×5 squares
- `distortion_model: 1`
