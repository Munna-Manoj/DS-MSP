---
description: "Compare camera models using measured fit, parameter sensitivity, runtime, and coverage over the field your application uses."
---

<span id="is-this-camera-model-right-for-my-lens-and-task"></span>

# Choose a camera model for your lens

Compare candidate models over the image region your application needs. This chapter is for developers and researchers who already understand [camera models](../learn/01_fisheye_and_camera_models.md) and want to interpret model-selection measurements.

For a guided comparison using photographs, use Studio's [Measure my lenses](../studio-tutorial/02-one-camera.md) step first.

![Radius errors for two models fitted to a mild and a demanding synthetic lens](../assets/guide/choose-profile.webp){ .shot }

<span id="step-1-run-the-diagnostics"></span>

## Prepare the diagnostic example

Complete the [source-example setup](../learn/README.md#setup-once) and run commands from the repository root. No dataset download is needed: the program creates two synthetic Kannala–Brandt (KB) reference lenses, then fits Extended Unified Camera Model (EUCM) and Double Sphere (DS) candidates.

The transcripts below preserve a recorded experiment. Timings and fit results can vary; the current program calls diagnostic A **FIT RESIDUAL**, replacing the older **CAPACITY** label shown here. Optional output filters use `grep`, a Unix command. On other shells, run the unfiltered command and locate blocks A–F.

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py
Is this camera model right for *my* lens and task?  A measurable framework.

==========================================================================
LENS = BENIGN  (512x512, ~170° FOV, KB ground truth)
==========================================================================
A. CAPACITY  — convert KB ground truth -> model, in-FOV reprojection RMS (px)
     eucm      (6p)  RMS =   0.0878
     ds        (6p)  RMS =   0.0847
...
```

</div>

Read the following six diagnostics alongside the program's output. The mild lens spans about 170°; the demanding lens spans about 158° and has a stronger fifth-order radial term. Their different fit errors illustrate why parameter count alone cannot choose a model.

<span id="the-mental-model-a-camera-is-a-1-d-curve-a-fit-is-a-projection"></span>

## Understand the radial profile

For a central, radially symmetric camera, the **radial profile** `r(θ)` maps an angle from the optical axis to an image radius. This simplified comparison does not describe every optical effect: asymmetric distortion, unequal focal scales, and image processing can also matter.

Each model defines a family of profiles. A conversion searches that family for a fit to a reference camera over sampled rays. Read [model equivalence](are_two_models_the_same_camera.md) for the relationship between model parameters and the resulting map.

<span id="a-capacity-how-closely-can-the-model-follow-my-lens"></span>

## A. Measure the fit over your working field

The root mean square (**RMS**) residual summarizes pixel differences between the reference and the fitted candidate on the sampled field. It measures the fit found by this run, not the best fit mathematically possible for the entire model family.

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep -A2 "^A\."
A. CAPACITY  — convert KB ground truth -> model, in-FOV reprojection RMS (px)
     eucm      (6p)  RMS =   0.0878
     ds        (6p)  RMS =   0.0847
--
A. CAPACITY  — convert KB ground truth -> model, in-FOV reprojection RMS (px)
     eucm      (6p)  RMS =   5.8283
     ds        (6p)  RMS =  11.9114
```

</div>

The first two results describe the mild lens; the next two describe the demanding lens. Both candidates stay below 0.1 px on the mild example, while the demanding example leaves larger residuals.

Set an error budget for your application before comparing candidates. Sample the field of view (**FOV**) you will use, including its edges. A fit that follows central calibration observations closely may still disagree at the outer image. Use `convert`'s `max_fov_deg` to restrict the comparison, and inspect its validity counts as well as the residual.

<span id="b-identifiability-are-the-parameters-pinned-by-the-data"></span>

## B. Inspect local parameter sensitivity

The **shape Jacobian** `J` records how changing each shape parameter changes `r(θ)` at the sampled angles. Similar columns mean that two parameter changes can produce similar effects.

This example reports the condition number of **`JᵀJ`**, the Gram matrix. It is the ratio of that matrix's largest to smallest singular value, and equals the square of the condition number of `J` when `J` has full column rank.

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "cond ="
     eucm      cond = 9.20e+02   singular values = [11793002.98    12824.07]   [alpha,beta]
     ds        cond = 6.11e+01   singular values = [5321542.86   87077.17]   [xi,alpha]
     eucm      cond = 7.81e+02   singular values = [3.12e+08 3.99e+05]   [alpha,beta]
     ds        cond = 2.18e+01   singular values = [7.25e+08 3.32e+07]   [xi,alpha]
```

</div>

The first two lines again describe the mild lens. The larger EUCM ratios indicate less balanced local shape sensitivities in this particular parameterization and sampling.

Do not treat these values as universal pass/fail bands. They depend on parameter units, angular samples, and the fitted point. This diagnostic excludes focal parameters and board poses; it does not establish that a real calibration determines every parameter reliably. Use full calibration uncertainty, repeated captures, and independent observations for that assessment.

<span id="c-redundancy-does-an-added-parameter-add-a-new-direction"></span>

## C. Check what an extra parameter changes

Project one shape-Jacobian column onto the span of the others. The remaining **residual fraction** measures how much of its local effect cannot be reproduced by those columns. The printed cosine measures directional similarity; a magnitude near one indicates strong overlap.

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "cos with prev"
     eucm      beta : |cos with prev|=0.9940  residual outside span(others)=10.912%
     ds        alpha: |cos with prev|=0.9252  residual outside span(others)=37.941%
     eucm      beta : |cos with prev|=0.9962  residual outside span(others)=8.711%
     ds        alpha: |cos with prev|=0.9088  residual outside span(others)=41.732%
```

</div>

In these samples, DS's second shape parameter retains about 38–42% outside the other column's span; EUCM's retains about 9–11%. A small fraction is a reason to investigate parameter coupling, not proof that the model is globally redundant or cannot transfer to new data.

The [historical model-extension study](case_study_eucmplus_dsplus_kb.md) applies this diagnostic to experimental models. Check it together with actual fit error and calibration stability.

<span id="d-constraints-is-a-bound-or-the-start-hiding-the-real-story"></span>

## D. Check starts and parameter bounds

A fitted parameter at its allowed boundary deserves investigation. Try several valid initial values and compare the optimized objective as well as the reported pixel statistics.

The example temporarily expands EUCM's alpha bound to investigate sensitivity. Values outside its usual domain are an experiment, not a recommended production calibration: projection and inverse validity must remain consistent.

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "EUCM alpha<="
     EUCM alpha<=  1.0   RMS =   0.0878   (fitted alpha=0.601)
     EUCM alpha<=  3.0   RMS =   0.0878   (fitted alpha=0.601)
     EUCM alpha<=  8.0   RMS =   0.0878   (fitted alpha=0.601)
     EUCM alpha<=  1.0   RMS =   5.8283   (fitted alpha=1.000)
     EUCM alpha<=  3.0   RMS =   2.1779   (fitted alpha=3.000)
     EUCM alpha<=  8.0   RMS =   2.6137   (fitted alpha=5.717)
```

</div>

The mild lens changes little. For the demanding lens, a ceiling of 3 produces a smaller reported RMS than a ceiling of 1; increasing the ceiling to 8 does not improve that result.

Expanding the feasible set cannot worsen the global minimum of the *same objective*. In practice, local optimization, initialization, and differences between the robust fitting objective and reported RMS complicate that comparison. These numbers do not establish a model's representational limit. Keep the best valid result and test it on observations that were not used to fit it.

<span id="e-cost-what-does-project-unproject-actually-cost"></span>

## E. Measure projection and unprojection cost

Benchmark the operations your application actually performs, using representative batch sizes and hardware. **Unprojection** maps pixels to viewing rays; its runtime may matter when processing a whole image.

| Model | Inverse calculation | What to check |
|---|---|---|
| UCM / EUCM | Closed-form expressions | Validity domain and numerical behavior near its boundary |
| Double Sphere | Closed-form expressions | Validity domain and numerical behavior near its boundary |
| KB | Safeguarded numerical root finding | Convergence, validity, and runtime on your ray distribution |

The recorded benchmark used 160,000 pixels:

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep -A3 "model      project"
     model      project ms  unproject ms  roundtrip px  valid%
     kb                6.4          11.4       5.7e-14   100.0
     eucm              1.9           3.0       2.8e-14   100.0
     ds                2.4           4.0       2.8e-14   100.0
```

</div>

All three models round-trip these samples with very small numerical error. Both closed-form and iterative calculations use finite-precision arithmetic; this result does not guarantee the same error at every pixel or parameter setting. Runtime also depends on implementation and hardware, so repeat the measurement in your deployment environment.

<span id="f-task-weight-where-does-my-sampling-put-the-error"></span>

## F. Match sampling to the task

Uniform pixel sampling and uniform angular sampling emphasize different parts of a lens. For a monotonic radial profile and a complete circular image region, an annulus has area `2πr dr`; its weight per angular interval is therefore proportional to `r(θ) r′(θ)`. Image cropping and validity masks change this weighting.

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "inner half-FOV"
     inner half-FOV (θ< 40°) carries 24.2% of the fit weight;  outer half 75.8%
```

</div>

In this example, the outer half of the angular range carries most of the pixel-sampling weight. That can be appropriate for full-image rectification, but a tracking system using central features may need a different evaluation region.

Choose a sampling domain that matches the task, report it, and inspect error versus field angle. A single average can hide a large local discrepancy.

<span id="putting-it-together-a-decision-procedure"></span>

<span id="the-four-checks-in-order"></span>

<span id="what-a-defensible-answer-sounds-like"></span>

## Make and record the choice

1. Compare fit error and coverage against your application's tolerances.
2. Investigate poor fits using multiple valid starts and appropriate parameter bounds.
3. Check local sensitivity, then assess the full calibration with repeated or held-out observations.
4. Measure the runtime and numerical behavior of the operations you will deploy.

Record the model, sampling domain, error statistics, validity counts, parameter settings, and timing environment. For example, “EUCM fitted the mild synthetic reference at 0.0878 px RMS over this sampled domain” is supported by the recorded experiment. “Every parameter is identifiable” is not established by its shape-only condition number.

## Evaluate candidates for another lens { #try-it-yourself }

1. Replace the synthetic reference with your calibrated model. Which candidates meet your error budget over the field you use?
2. Sweep `max_fov_deg` and plot residual against coverage. Where does the fit exceed your tolerance?
3. Add UCM and compare its fit, local sensitivity, and runtime with EUCM and DS.

Continue with [the historical extension study](case_study_eucmplus_dsplus_kb.md), or review [robust losses and evaluation](../learn/robust_losses_and_evaluation.md) before interpreting calibration residuals.
