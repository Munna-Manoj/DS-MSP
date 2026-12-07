# Is this camera model right for *my* lens and task?

Pick a camera model from six measurements on your lens, not from reputation or parameter count.

![Radius error of the best EUCM and Double Sphere fits against a Kannala-Brandt lens, for a mild and a demanding lens](../assets/guide/choose-profile.webp){ .shot }

The figure is diagnostic A on two lenses. Both candidates fit the mild lens to under 0.1 px. On the demanding lens, the best fit `convert()` finds still has an error of tens of px in the outer field.

You need `pip install ds-msp` and the repo's `examples/` folder. No dataset is needed: the script builds two ground-truth lenses. To measure your own lens in the browser, Studio's **Measure my lenses** step fits each model type and reports the error ([guide](../studio-tutorial/02-one-camera.md)).

## Step 1: Run the diagnostics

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

The run takes 2 s. Read the six blocks below next to the printed numbers.

Almost everyone picks a camera model the wrong way: by **reputation** ("everyone uses
Kannala-Brandt") or by **parameter count** ("more parameters must be more accurate").

Both heuristics fail often enough to quietly ruin a calibration.

Measured, not assumed: fit the same 6-parameter EUCM model to two different lenses and the error
swings from 0.09 px RMS on a mild ~170° lens to 5.83 px on a ~158° lens with a strong θ⁵ bend
(diagnostic A, below).

The *same* model fits one lens closely and the other poorly.

This page gives you the alternative: **derive the choice from measurements.**

Six diagnostics, each a number you can compute and verify, together answer the only questions
that matter.

*Can this model represent my lens? Are its parameters actually pinned down by my data? What does
it cost, and where will it lie to me?*

None of them require you to trust a paper's marketing.

We'll demonstrate the framework on two deliberately different lenses (both Kannala-Brandt
ground truth, so the "right answer" is known exactly):

| lens | what it is | the catch |
|---|---|---|
| **BENIGN** | mild ~170° lens, smooth radial profile | 2 shape <abbr title="Degrees Of Freedom — independent numbers that can vary to reshape the fit; more DOF means more ways the curve family can bend.">DOF</abbr> are plenty |
| **DEMANDING** | ~158° industrial lens, strong θ⁵ bend | needs ≥3 radial DOF |

and score two candidates against each — **EUCM** and **Double Sphere** (6 params each) — with
**KB** itself as the reference.

The headline result, which no rule-of-thumb predicts: *the same model fits one lens closely and
the other poorly.*

Only the diagnostics tell you which.

---

## The mental model: a camera is a 1-D curve, a fit is a projection

Before the diagnostics, two facts make all of them simple.

For a central, radially-symmetric camera (`fx≈fy`, principal point stable — almost every real
lens), *all* the optics live in one curve, the **radial profile** `r(θ)`: a ray at angle `θ`
off-axis lands `r` pixels from the principal point
([why](are_two_models_the_same_camera.md)).

A "camera model" is just a *parametric family* of such curves; **calibration / conversion is
choosing the curve in that family closest to your lens's curve**, in a least-squares sense,
over the angles your data covers.

Every diagnostic below is a property of that family of curves and that projection.

---

## A. CAPACITY — how closely can the model follow my lens?

**Question.** How close does the best curve in the candidate's family come to my lens's `r(θ)`?
The residual of the best fit found is the measurement. A large residual says the fit has not
reached the lens; whether the family could get closer from another start is a separate question
(diagnostic D shows why it matters).

**How.** Fit the candidate to a known-good reference of the same lens over your
<abbr title="Field Of View — the angular extent of the scene a lens captures.">FOV</abbr> and
read the residual. In the library this is exactly what `adapt.convert` does (reference model →
candidate, least squares on a pixel grid). The example converts the KB ground truth into each
candidate, bounded to the lens FOV, and prints in-FOV
<abbr title="Root Mean Square">RMS</abbr>:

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

**Read it.** The first pair is the benign lens, the second the demanding one. On the benign lens
both sphere models stay within 0.1 px of KB. On the demanding lens the fits end at 5.8 and 11.9 px.
These are the errors of the best fits this run found, not a limit of either model.

**The subtlety that bites everyone — measure capacity over *your* FOV.** On real calibration
corners, which mostly land in the inner field (TUM-VI corners: median 35°, 88% within 55°), the
models are much closer than these numbers suggest.

The differences above are measured over the *full* FOV. So diagnostic A must sample the field
**your task actually uses** (`convert`'s `max_fov_deg`). A model can be "enough" for
calibration and still wrong for full-frame undistortion.

---

## B. IDENTIFIABILITY — are the parameters pinned by the data?

**Question.** Even if a curve fits, are its parameters *determined*?

An over-parameterized model has directions in parameter space the data can't see — it'll fit,
but the parameters are noise, won't transfer, and make the optimizer wander.

**How.** Build the **shape Jacobian** `J` — columns are `∂r(θ)/∂pᵢ` sampled across the FOV for
each shape parameter — and look at the spectrum of the Gram matrix `JᵀJ` (its eigenvalues are
the squared sensitivities). The **condition number** `σ_max/σ_min` is the headline:

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "cond ="
     eucm      cond = 9.20e+02   singular values = [11793002.98    12824.07]   [alpha,beta]
     ds        cond = 6.11e+01   singular values = [5321542.86   87077.17]   [xi,alpha]
     eucm      cond = 7.81e+02   singular values = [3.12e+08 3.99e+05]   [alpha,beta]
     ds        cond = 2.18e+01   singular values = [7.25e+08 3.32e+07]   [xi,alpha]
```

</div>

**Read it.** Three condition-number bands tell you what you're looking at:

- **cond ~10²–10³ = healthy** — every parameter independently visible.
- **cond ~10⁶⁺ = a near-null direction** — one parameter barely affects the curve, practically
  unidentifiable.
- **cond ~10¹⁵⁺ = numerically rank-deficient** — a true redundancy.

The first two lines are the benign lens, the last two the demanding one. All four are in the
healthy band. Double Sphere's two shape parameters are close to independent (cond 61 and 22);
EUCM's are well pinned too (cond 920 and 781), but its β moves the curve much like α does
(diagnostic C).

**The smallest singular value, not the parameter count, tells you the effective DOF.** Good
conditioning says nothing about the fit error: both models are well conditioned, and both end
far from KB in diagnostic A on the demanding lens.

---

## C. REDUNDANCY — does an *added* parameter add a new direction?

**Question.** When you bolt an extra term onto a model, does it open a genuinely new way for
the curve to bend, or just re-describe a wiggle the existing parameters already had?

**How.** Take the new parameter's Jacobian column and project it onto the span of the existing
shape columns. The **residual fraction** left outside that span is how much *new* DOF it adds;
`|cos|` against the nearest existing column shows the overlap directly:

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "cos with prev"
     eucm      beta : |cos with prev|=0.9940  residual outside span(others)=10.912%
     ds        alpha: |cos with prev|=0.9252  residual outside span(others)=37.941%
     eucm      beta : |cos with prev|=0.9962  residual outside span(others)=8.711%
     ds        alpha: |cos with prev|=0.9088  residual outside span(others)=41.732%
```

</div>

**Read it.** Residual < 1% ⇒ the parameter is *nearly redundant* (collinear with one it
already has) — it adds conditioning trouble (diagnostic B) for almost no capacity.

Neither second parameter is redundant. Double Sphere's α keeps 38% to 42% of its signal outside
the span of ξ. EUCM's β keeps 9% to 11%: a real contribution, but it overlaps strongly with α,
which is why EUCM's conditioning (B) is about 15 to 35 times worse than Double Sphere's.

A poorly-designed extra parameter shows up here as <1% residual, collinear with what the
model already has. The [EUCM⁺ case study](case_study_eucmplus_dsplus_kb.md) is a real, measured
example of exactly that failure mode — and why it led to EUCM⁺ being dropped from the shipped
library.

**This is how you tell a well-designed extension from a padded one, before you ever fit real
data.**

---

## D. CONSTRAINTS — is a bound or the start hiding the real story?

**Question.** When a model fits poorly, is it the *bound* you imposed (e.g. EUCM's conventional
`α ≤ 1`) clipping a parameter that wants to run free, or something else, such as the start of the
fit?

**How.** Relax the bound and refit. If the residual drops, the bound was part of the problem.
A family with a larger bound contains the smaller one, so the error can only go down as the bound
grows, if the fit finds the best curve. The example raises EUCM's α ceiling:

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

**Read it.** The first three lines are the benign lens: the bound does not matter, the fit sits
at α = 0.601. The last three are the demanding lens. Raising the ceiling from 1 to 3 cuts the
error from 5.83 to 2.18 px, so the α ≤ 1 clip was part of the problem. Raising it to 8 gives
**2.61 px, worse than at 3**, although the α ≤ 8 family contains the α ≤ 3 one. So the α ≤ 8 fit
did not reach the best curve of its family: the numbers here are upper bounds on what EUCM can
reach, set by the start and the optimizer, and they do not measure the model's limit.

KB fits exactly here only because the ground truth is itself a KB lens.

This is the diagnostic that keeps you *honest*: it's tempting to explain a poor fit by the model
("not enough parameters") before checking the bound and the start. A fit that gets worse when
its search space grows is the sign to look at the start first.

---

## E. COST — what does project / unproject actually cost?

**Question.** Per frame you may unproject a million pixels (undistortion), project for every
bundle-adjustment residual, and round-trip for triangulation. The model's *operation class*,
not its parameter count, sets the bill.

**How.** Time `project` / `unproject` on large batches and check the round-trip error. But the
*why* matters more than the milliseconds, because it generalizes across hardware:

| model | unproject is… | consequence |
|---|---|---|
| UCM / EUCM | one square root (closed form) | fastest; branchless; trivially differentiable |
| Double Sphere | two square roots (closed form) | about as fast as EUCM; valid beyond 180° |
| KB | **Newton iteration** (no closed form) | exact to machine precision, data-dependent latency, can fail to converge at the rim |

Measured on this machine (160k-px unproject; timings vary by machine and load):

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep -A3 "model      project"
     model      project ms  unproject ms  roundtrip px  valid%
     kb                6.4          11.4       5.7e-14   100.0
     eucm              1.9           3.0       2.8e-14   100.0
     ds                2.4           4.0       2.8e-14   100.0
```

</div>

**Correction worth internalizing:** KB's Newton converges to *machine precision* (5.7e-14 here), so
"iterative" does **not** mean "approximate" — it means *variable-latency and occasionally
non-convergent*, which is the real reason to prefer a closed form on a GPU or in an autodiff
graph, not accuracy.

---

## F. TASK WEIGHT — where does my sampling put the error?

**Question.** A least-squares fit minimizes *average* error under whatever sampling you chose.
Uniform pixels? Uniform angles? They are **not** the same, and the difference decides which
part of the lens your model gets right.

**How.** For pixel-uniform sampling the implicit angular weight is `w(θ) = r(θ)·r'(θ)` (the
image area per unit field angle — derivation in
[the conversion deep-dive](are_two_models_the_same_camera.md)). For a fisheye that's
periphery-heavy:

<div class="termy">

```console
$ python examples/10_evaluating_camera_models.py | grep "inner half-FOV"
     inner half-FOV (θ< 40°) carries 24.2% of the fit weight;  outer half 75.8%
```

</div>

**Read it.** Sample where your *task* lives. Calibrating for
<abbr title="Simultaneous Localization And Mapping — real-time pose and map estimation from a camera feed.">SLAM</abbr>
that tracks features near the center? An unweighted full-image fit will sacrifice the center
to chase the rim.

Match the sampling FOV to the working FOV (`convert`'s `max_fov_deg`) — this single knob is
the difference between a model that's "1–2 px off centrally" and one that's 0.005 px on the
data you care about.

---

## Putting it together: a decision procedure

Run the six in order; each one's answer tells you whether the next even matters:

#### The four checks, in order

1. **A (fit error, over *your* FOV).** RMS ≫ 0.1 px → this candidate does not follow your
   lens with this fit. (EUCM on the demanding lens: 5.83 px.)
2. **D (constraints and start).** A large error? Relax the bounds and refit from other starts
   before blaming the family.
3. **B (identifiability) + C (redundancy).** Among models that fit, prefer the one whose
   parameters are *all* pinned (low cond, no near-null singular value) and whose every term
   adds real DOF (high residual-outside-span). A model that ties on capacity but has a near-
   null parameter is **over-parameterized** — it won't transfer and it slows the solver.
4. **E (cost) + F (task weight).** Tie-break on the operations your pipeline runs most, and
   make sure your fit's sampling matches your working FOV.

#### What a defensible answer sounds like

The output you should be able to defend is not "I used model X because it's standard."

It's this: "on *my* lens over *my* FOV, X fits to 0.09 px (A), all parameters are
identifiable (B: cond 9.2e2), no term is redundant (C: 10.9% residual outside the span), and its
unproject costs 3.0 ms per 160k pixels (E)." Those are the numbers of the benign lens above.

That sentence is a *measurement*, and it's the whole point of this curriculum.

## Try it yourself
1. Add **your** lens: build a KB (or any) model from your calibration and pass it as the
   ground truth. Which candidates clear diagnostic A over your real working FOV?
2. In diagnostic A, sweep `max_fov_deg` from your inner field out to the full FOV and watch
   EUCM's RMS climb. At what angle does it cross your error budget? That angle is the honest
   edge of "EUCM is enough."
3. Add **UCM** (1 shape param) to the candidate list and read A and B for it. Compare its
   conditioning with its fit error on both lenses.

**See it applied, with an honest good-and-bad verdict:**
[A fair fight — EUCM⁺ vs DS⁺ vs Kannala-Brandt](case_study_eucmplus_dsplus_kb.md) (historical —
the measured finding that got EUCM⁺ removed; DS⁺ was later removed for a rig reason,
[ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)).
**Related:** [Are two models the same camera?](are_two_models_the_same_camera.md) ·
[Robust losses & honest evaluation](../learn/robust_losses_and_evaluation.md).
