---
description: "Diagnose weak lens coverage and bad board poses in a rig calibration using independent observations and recovery reports."
---

# Diagnose lens coverage and board-pose failures

Two cameras observing the same board may disagree about its position. Check whether the disagreement follows one photograph or persists across views that cover different parts of the lens.

<details class="field-guide" markdown="1">
<summary>Can you distinguish weak coverage from pose disagreement?</summary>

The left photo shows the pixel error for one camera’s fitted board pose. The two board origins in 3D show where each camera places the same physical corner. Can the left image fit well even when the cameras disagree? Compare the parts of the board each camera can see.

<div data-field="grid"></div>

</details>

## Prepare the rig report and observations { #before-you-start }

Complete [a rig calibration](../rig/tutorial/04-full-rig.md) and [read its report](../rig/tutorial/05-read-report.md). Keep the run’s configuration, observation data and report available. The code excerpts explain the pipeline; use the linked tutorial for a complete command sequence.

A **board pose** describes the board’s position and orientation in one exposure. The camera’s **intrinsics** describe how it maps directions to pixels across all exposures. If one photo disagrees with the others, check that pose. If errors recur near the same image edge across photos, check how many detections constrain that part of the lens.

## Preserve independently measured lens information

For each camera, take a separate sequence that includes the edges you intend to use.
A board near the center mostly tests directions close to the optical axis.
Moving it toward the border tests how distortion changes with viewing angle.
Use the following checks when you plan the sequence.

- Vary board tilt, distance and azimuth.
- Keep separate peripheral views for validation.
- Use the same resolution, crop, focus and optical configuration as the rig sequence.

Supply the complete calibrated camera models through `cam_params_path`. The
`fix_intrinsic` setting then decides what happens to them:

- `fix_intrinsic: true`: every observed camera needs a matching model, and all its parameters stay fixed through camera, frame and target refinement.
- `fix_intrinsic: false`: the supplied models initialize the fit, and missing cameras are calibrated from scratch.

With the second setting, the joint fit can adjust every lens parameter,
including the higher-order distortion coefficients.

An initial guess tells the optimizer where to start. It does not tell the optimizer how strongly to trust that guess.
If the rig images show corners only near the center, the fit can move away from a good solution
at the edge without increasing the measured error by much.

Freeze a trusted calibration when its uncertainty is acceptable for the application.
For joint estimation with uncertain intrinsics, there are two principled alternatives:

- Retain the independent calibration observations in the optimization.
- Use their full correlated uncertainty as a prior.

The bundle API can retain observations as described below. DS-MSP does not currently expose a Gaussian intrinsic-prior solver.

Fixed-intrinsic rig uncertainty is conditional on those lens parameters. It does not
include the uncertainty of the independent lens calibration.

For a Kannala–Brandt (KB) lens, a synthetic example with zero fourth-order distortion
does not justify setting that coefficient to zero for a physical lens.
Doing so can bias the fit. DS-MSP retains the full KB model.

## Retain the independent observations during joint refinement

To retain independent observations with the multi-object bundle solver, represent
the auxiliary metric board as a fixed-shape object.

Steps:

1. Assign a separate object-frame pose to every independent view, even when different cameras observed the same board.
2. Give each capture a unique frame ID, so unrelated captures do not become false synchronized constraints.
3. Use [Perspective-n-Point (PnP)](../how-to/solve_pnp_on_fisheye.md) to estimate the board pose in camera coordinates. Convert it to the common rig frame by inverting the transform from rig to camera. The letters B, C and G label the board, camera and rig frames. Each arrow points from the source frame to the destination.

    $$
    T_{G\leftarrow B}=T_{C\leftarrow G}^{-1}T_{C\leftarrow B}
    $$

Minimize the sum of rig and auxiliary reprojection objectives, with full lens
parameters and rig geometry free. Auxiliary board poses are **nuisance parameters**: quantities needed to explain the observations, although the lens and rig are the parameters of interest.

Two cautions:

- Do not rigidly attach that board to the rig target unless the physical acquisition actually guarantees the attachment.
- This requires explicit observation assembly through the bundle API; there is no auxiliary-calibration configuration option.

Why can an extra view help if the solver must also estimate a new board pose? Only part of the image motion caused by changing the lens can be explained by moving the board. The following optional calculation isolates what remains.

A **Jacobian** describes how predictions respond to small parameter changes. First scale the residuals by their assumed noise, a step called **whitening**. Let A describe changes in the lens parameters and B changes in the board pose. The superscript plus denotes the Moore–Penrose pseudoinverse.

Project out the changes that a board movement can explain. A view can add information about a lens parameter or leave it unchanged. If moving the board can reproduce the entire effect of changing that parameter, the view adds no information about it. This is why the remaining information matrix is positive semidefinite.

$$
A^\top (I-BB^+) A
$$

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

Near the optical axis the high powers of the viewing angle are tiny. A large change in a high-order coefficient can therefore have little effect on the central pixels. To see why that matters at the rim, assume known viewing directions, a fixed principal point and equal focal scales.

Group the focal scale and Kannala–Brandt distortion coefficients into the vector b. For each angle theta in radians, the row a contains the powers that multiply those coefficients.

$$
b=f(1,k_1,k_2,k_3,k_4)^\top
$$

$$
a(\theta)=(\theta,\theta^3,\theta^5,\theta^7,\theta^9)
$$

Stack those rows into A. Assume full column rank and bound the Euclidean norm of the radial measurement errors in pixels.

$$
\lVert e\rVert_2\leq\varepsilon
$$

Ordinary least squares maps measurement error into parameter error through the pseudoinverse.

$$
\hat b-b=A^+e
$$

Multiply by the row at the angle of interest and apply Cauchy–Schwarz. This bounds the radial prediction error in pixels.

$$
|a(\theta)(\hat b-b)|\leq\varepsilon\,\lVert a(\theta)A^+\rVert_2
$$

A large factor on the right permits substantial error at the rim even when the measured errors are small. Capture corners at those angles to constrain the fit. A more stable matrix factorization alone cannot provide the missing observations.

The bound is conditional on known bearings. It is not an exact confidence
certificate when board poses, centers and aspect ratio are estimated too.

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

After fitting the rig and again after refining the target, the solver counts how many
observed corners agree with the projected board in each frame. A corner within the tolerance supports the pose.

- Frames below 75% support receive fresh per-camera PnP candidates.
- The support band is 3.03 times the pixel noise bound. The legacy API uses 3.03 pixels.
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
A warning identifies frames that still lack support after the final stage.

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

Read a transform subscript from right to left. The right factor maps a point from the reference camera to the current camera. The new edge maps that result into the next camera. With column vectors, multiply the new edge on the left.

$$
T_{n\leftarrow r}=T_{n\leftarrow c}\,T_{c\leftarrow r}
$$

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
