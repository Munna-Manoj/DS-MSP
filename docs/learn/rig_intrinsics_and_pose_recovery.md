---
description: "Diagnose weak lens coverage and bad board poses in a rig calibration using independent observations and recovery reports."
---

# Diagnose lens coverage and board-pose failures

Separate a poorly constrained lens from a bad board pose when reviewing a rig calibration. Use this guide after a rig run reports weak coverage or large residuals on particular frames.

## Prepare the rig report and observations { #before-you-start }

Complete [a rig calibration](../rig/tutorial/04-full-rig.md) and [read its report](../rig/tutorial/05-read-report.md). Keep the run’s configuration, observation data and report available. The code excerpts explain the pipeline; use the linked tutorial for a complete command sequence.

A small training residual does not establish lens accuracy at unobserved angles. A bad board pose can also produce large residuals even when the lens and corner detections are sound. Inspect those cases separately before discarding data or changing the model.

## Preserve independently measured lens information

For each camera, collect a separate calibration sequence that covers the intended
image region. Every pixel need not contain a detected corner. What matters is that
the measurements constrain the model's parameter combinations over the intended
operating domain.

Requirements for that sequence:

- Vary board tilt, distance and azimuth.
- Keep separate peripheral views for validation.
- Use the same resolution, crop, focus and optical configuration as the rig sequence.

Supply the complete calibrated camera models through `cam_params_path`. The
`fix_intrinsic` setting then decides what happens to them:

- `fix_intrinsic: true`: every observed camera needs a matching model, and all its parameters stay fixed through camera, frame and target refinement.
- `fix_intrinsic: false`: the supplied models initialize the fit, and missing cameras are calibrated from scratch.

In the second case, subsequent bundle adjustment may change all lens parameters,
including high-order distortion, not just focal length and centre.

Initialization alone does not retain the independent sequence's information.
If the rig observes only central image regions, freeing a well-calibrated lens can
again produce an inaccurate peripheral map.

Freeze a trusted calibration when its uncertainty is acceptable for the application.
For joint estimation with uncertain intrinsics, there are two principled alternatives:

- Retain the independent calibration observations in the optimization.
- Use their full correlated uncertainty as a prior.

The bundle API can retain observations as described below. DS-MSP does not currently expose a Gaussian intrinsic-prior solver.

Fixed-intrinsic rig uncertainty is conditional on those lens parameters. It does not
include the uncertainty of the independent lens calibration.

Do not fix the highest-order KB coefficient to zero solely because one synthetic
lens happens to have that coefficient zero. That restricts the camera family and
can bias other valid lenses. The implementation retains the full KB model.

## Retain the independent observations during joint refinement

To retain independent observations with the multi-object bundle solver, represent
the auxiliary metric board as a fixed-shape object.

Steps:

1. Assign a separate object-frame pose to every independent view, even when different cameras observed the same board.
2. Give each capture a unique frame ID, so unrelated captures do not become false synchronized constraints.
3. Initialize each pose by PnP through the estimated lens, using `T_group_board = inverse(T_camera_group) @ T_camera_board`.

Minimize the sum of rig and auxiliary reprojection objectives, with full lens
parameters and rig geometry free. Auxiliary board poses are **nuisance parameters**: quantities needed to explain the observations, although the lens and rig are the parameters of interest.

Two cautions:

- Do not rigidly attach that board to the rig target unless the physical acquisition actually guarantees the attachment.
- This requires explicit observation assembly through the bundle API; there is no auxiliary-calibration configuration option.

The following derivation is optional; the capture recommendations above do not require it. A **Jacobian** describes how predictions change with parameters, and **whitening** scales errors by their assumed uncertainty.

In a local whitened linear model, let `A` be an auxiliary view's intrinsic
Jacobian and `B` its pose Jacobian. Eliminating that view's pose contributes a
positive semidefinite intrinsic information matrix:

$$
A^\top \left(I - B B^{+}\right) A

$$

Here `B⁺` is the pseudoinverse and `I` is the identity matrix. The expression removes changes that can be explained by moving the board.

Independent views add such terms. This cannot increase the corresponding local
covariance, under these conditions:

- fixed weights;
- correct local linearization;
- appropriate gauge constraints;
- invertible total information.

The result does not prove lower realized error for every noise draw, or global
nonlinear convergence.

With adaptive robust weights or an automatically estimated loss scale, adding
observations also changes the objective's weights. The fixed-weight argument then
applies only conditionally, not directly to the full nonlinear fit.

The executable projector and covariance checks are in
`tests/calib/test_calibration_information.py`.

Two references frame this:

- [Calibration Wizard](https://arxiv.org/abs/1811.03264) motivates choosing views that reduce intrinsic uncertainty while accounting for geometric and corner uncertainty.
- [Hagemann et al.](https://arxiv.org/abs/2107.13484) distinguish calibration bias from variance. Neither local covariance nor a low training residual substitutes for independent model-accuracy checks.

## Why coverage matters mathematically

For known bearings, fixed centre and isotropic focal length, KB radial projection
is linear in `b = [f, f*k1, f*k2, f*k3, f*k4]`, with design row
`a(theta) = [theta, theta^3, theta^5, theta^7, theta^9]`.
If the design matrix `A` has full column rank and measurement error satisfies
`||e||2 <= epsilon`, ordinary least squares obeys

`|a(theta) (b_hat - b)| <= epsilon ||a(theta) A^+||2`.

The bound follows directly from `b_hat - b = A^+ e` and Cauchy-Schwarz. Large prediction
leverage outside the observed angular range means even bounded errors permit
large extrapolation errors. QR/SVD improves numerical stability but does not
supply missing measurements.

The bound is conditional on known bearings. It is not an exact confidence
certificate when board poses, centres and aspect ratio are estimated too.

For a local uncertainty calculation, marginalize those nuisance parameters and
retain the complete intrinsic covariance, including correlations.

Neither of these papers establishes that arbitrary central coverage guarantees a
full-image calibration:

- [Zhang (2000)](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) estimates intrinsics from a planar target at different unknown orientations.
- [Kannala and Brandt (2006)](https://oulu3dvision.github.io/calibgeneric/Kannala_Brandt_calibration.pdf) develop a model and calibration method suitable for fisheye lenses.

## Recover a bad pose before rejecting its observations

A **redescending robust loss** gives progressively less influence to very large residuals. If an entire frame starts
near a poor local solution, its correct corners can receive too little influence to
move that pose. Increasing the iteration cap alone need not escape that solution.

### How recovery works

After global bundle adjustment, and again after target refinement, the rig checks
each object-frame's supported-corner fraction.

- Frames below 75% support receive fresh per-camera PnP candidates.
- Support uses the existing pixel noise band (`3.03 * noise_bound`, or 3.03 pixels for the legacy API).
- Candidates are judged against all cameras observing that object-frame; invalid projections count as unsupported.
- A local pose polish holds the camera models, extrinsics and target fixed.

### When a replacement is accepted

A replacement must meet all four conditions:

- increase the supported-corner count;
- reach the support threshold;
- reduce the full-frame truncated squared error;
- retain every previously valid projection.

No observation is removed by recovery. An accepted replacement is followed by joint
refinement, with the original fixed/free intrinsic policy.

The first check occurs before optional hard rejection, so a bad pose does not
automatically cause correct detections to be discarded.

### What gets recorded

`calibration_acceptance.json` records attempted recoveries under
`solver.pose_recovery`: before/after counts, acceptance and unresolved frames.
Unresolved final-stage frames warn.

The recovery record is a diagnostic, not a new physical-accuracy certificate. Correct
detections cannot always be distinguished from coherent misdetections using
reprojection alone, so independent validation remains necessary. A frame with few
supported corners may legitimately remain unresolved.

The separate `solver.frame_support` audit measures every observed object-frame
after the last joint solve, so an accepted recovery does not hide a later regression.

- Missing poses or camera models count as unsupported.
- Support pools corners across cameras; it does not require a separate consensus from every camera.

<span id="coordinate-frame-correctness"></span>

## Check transform direction

For column-vector transforms, a camera graph edge from `current` to `next` stores
`T_next_current`. A path accumulated from the reference therefore updates as
`T_next_reference = T_next_current @ T_current_reference`.

Reversing this order can be invisible on direct neighbours or commuting translations,
but is wrong for a general rotated camera chain. The sparse-chain regression uses
independent absolute poses with noncommuting rotations and translations.

See the [run manifest and replay](../rig/reference/output-files.md#run-manifest-and-replay) for
configuration, provenance and acceptance gates.

Coverage study files:

- `benchmarks/kb_coverage_study.py` is self-contained.
- `tests/calib/test_kb_acquisition.py` is its requirement-linked statistical test.

Both exercise central versus peripheral acquisition with both signs of nonzero
fourth-order KB distortion. They measure a finite synthetic design, not a universal
numerical accuracy guarantee.
