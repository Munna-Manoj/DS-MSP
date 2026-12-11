---
description: "Read the historical EUCM+, DS+, and Kannala–Brandt comparison, its measurement limits, and why the extended models were retired."
---

<span id="historical-case-study-eucm-vs-ds-vs-kannala-brandt"></span>

# Historical comparison of extended camera models

Review the measurements that informed the removal of EUCM⁺ and the later retirement of DS⁺. This case study is for readers of the [model-selection chapter](choosing_a_camera_model.md); neither extended model is part of the current API.

## What can be reproduced today

The current `examples/10_evaluating_camera_models.py` compares EUCM and Double Sphere against synthetic Kannala–Brandt (KB) references. Follow the [source setup](../learn/README.md#setup-once), then run it from the repository root. It does not reproduce the removed-model rows below.

The historical TUM-VI capture is public, but the extended-model implementations used here are no longer shipped. The two industrial captures are private and are not included in the repository. These results are preserved as a decision record, not a current benchmark to run verbatim.

EUCM⁺ and DS⁺ each had nine parameters, including division distortion and tilt. Their cores were EUCM and UCM respectively; DS⁺ should not be confused with the supported Double Sphere model.

## Compare the recorded lens fits

The study used these three captures:

| lens | FOV | character |
|---|---|---|
| **TUM-VI cam0** (public) | ~169° | benign, smooth profile |
| **Industrial fisheye, full-FOV capture** | ~158° | strong θ⁵ bend, periphery observed |
| **Same lens class, inner-field only** | ~158° | as seen by a multi-camera rig (limited FOV) |

The following values are median reprojection errors in pixels from recorded fits using multiple initial estimates. They measure agreement with fitting observations, not independently measured physical accuracy.

![Recorded median reprojection errors for the historical model comparison](../assets/guide/case-study-medians.webp){ .shot }

| lens | KB (8p) | EUCM (6p) | EUCM⁺ (9p) | DS⁺ (9p) | note |
|---|---|---|---|---|---|
| TUM-VI 169° (benign) | 0.082 | 0.083 | 0.082 | 0.082 | all tie |
| Industrial 158° full-FOV | 0.285 | 2.096 | 0.311 | 0.224 | DS⁺ best, EUCM 2.096 px |
| Industrial 158° inner-field | 0.366 | 0.659 | 0.607 | 0.365 | DS⁺ ties KB |

The same model can fit different captures differently. Results also depend on initialization and bounds: the current synthetic example records EUCM RMS values of 5.83, 2.18, and 2.61 px under three alpha bounds. Those values are separate from the historical median-error table above.

<span id="question-1-is-eucm-a-wrong-choice"></span>

## Why the initial redundancy claim changed

The investigation separated local parameter coupling from the fit attainable by a whole model family.

### A false start we corrected

An early interpretation called EUCM⁺ mathematically redundant after observing a condition number near 10¹⁸ on the inner-field fit. That conclusion was too broad: the fit was at a boundary, with alpha at its upper limit and beta near 0.001.

On the full-field capture, EUCM⁺ reduced the recorded median from EUCM's 2.096 px to 0.311 px. Historical bound-relaxation runs found an EUCM result near 1.2 px. These experiments challenged the initial redundancy claim, but did not establish either family's global minimum.

A local sensitivity calculation describes a particular parameter setting. Read it alongside fit results, parameter bounds, and initialization checks; it is not a proof about the entire model family.

<span id="why-the-study-recommended-removing-eucm"></span>

### Evidence supporting EUCM⁺ retirement

The study recorded four concerns:

- The added radial parameter's local effect overlapped strongly with existing parameters: only 0.45% and 1.19% remained outside their span on the two synthetic lenses, with cosine magnitude up to 0.9995.
- The benign example had a reported condition number of 5.9e6. This indicated sensitivity imbalance in that parameterization, not a universal failure threshold.
- DS⁺ had lower residuals on both demanding captures at the same parameter count: 0.224 versus 0.311 px, and 0.365 versus 0.607 px.
- The inner-field experiment reported 92% valid unprojection coverage for EUCM⁺, compared with 100% for KB and EUCM on the sampled pixels.

Together, these trade-offs supported removing EUCM⁺ from this library. They do not show that its additional parameter has no effect. The decision is recorded in [ADR-0010](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0010-mit-relicense-and-eucmplus-removal.md).

<span id="question-2-does-ds-have-any-edge-over-kannala-brandt"></span>

<span id="accuracy-a-small-but-consistent-edge"></span>

## What DS⁺ offered, and what it cost

DS⁺ approximately tied KB on two captures and reduced the recorded full-field median from 0.285 to 0.224 px, about 21%. Its second division parameter retained 4–13% of its local effect outside the other shape directions in the diagnostic. These observations do not establish globally identifiable parameters or better accuracy on unseen lenses.

<span id="compute-kb-wins-the-unproject-bound-operations"></span>

### Recorded operation measurements

The historical implementation used a quartic inverse when its second division coefficient was nonzero. A closed-form inverse was not automatically faster: these runs measured slower DS⁺ unprojection and image-map generation.

| operation (per the questions a 3D pipeline asks) | KB | DS⁺ | winner |
|---|---|---|---|
| 3D → image (project) | 10.6 ms | 9.8 ms | ~tie |
| 2D → bearing (unproject) | 10–16 ms / 160k | 22–32 ms | **KB ~2×** |
| 2D → 3D (= unproject × depth) | = unproject | = unproject | **KB** |
| full-frame undistortion map (1.05M px) | 105 ms | 194 ms | **KB** |
| round-trip exactness | **7e-15** (machine) | 5e-13 | **KB** |
| valid pixel coverage (demanding) | **100%** | 98% | **KB** |

Timings depend on hardware, batches, and implementation. The small round-trip errors are numerical consistency measurements on the tested inputs. Iterative KB inversion also reached near-round-off error here; “iterative” does not imply poor accuracy.

<span id="dss-genuine-edge-over-kb-closed-form-non-iterative-invertibility"></span>

### Limits of an algebraic inverse

A finite algebraic expression avoids an iterative convergence loop, but still needs branch selection, validity checks, and numerically stable evaluation. It does not by itself guarantee constant runtime, smooth derivatives everywhere, or valid output for every pixel. The historical test reported 0.4% invalid extreme-periphery KB samples on TUM-VI; that is a result for that fit and sampling domain.

The original study favored retaining DS⁺ for its fit and inverse-operation trade-offs. Later rig work found that its tilt parameters could absorb camera rotation, leading to removal in [ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md). A model that fits an individual lens well can still be unsuitable for jointly estimating rig geometry.

<span id="apply-the-method-with-current-models"></span>

<span id="what-the-historical-study-concluded"></span>

## Apply the method with supported models

1. Run the [current model-selection example](choosing_a_camera_model.md) on its synthetic references, then on a calibrated lens relevant to your task.
2. Report the domain, fit statistics, bounds, and initializations actually tested.
3. Check validity and runtime separately from residual size.
4. Validate the resulting calibration on independent observations and the intended downstream task.

For the underlying geometry, continue with [model equivalence](are_two_models_the_same_camera.md) or [Double Sphere](../learn/02_double_sphere_model.md).
