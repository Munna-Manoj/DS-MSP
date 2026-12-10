---
description: "Read the historical comparison of EUCM+, DS+, and Kannala–Brandt that informed model retirement; the plus models are no longer shipped."
---

# Historical case study: EUCM⁺ vs DS⁺ vs Kannala-Brandt

The recorded comparisons favored other models over EUCM⁺ (Question 1 below). These
measurements informed its removal from the shipped library (see [ADR-0010](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0010-mit-relicense-and-eucmplus-removal.md)).

The numbers and analysis below are kept as the real, reproducible-at-the-time record that led
to that decision. DS⁺ was removed later for a different reason: its tilt absorbs camera rotation
in a rig ([ADR-0031](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0031-remove-dsplus-and-ocam.md)).

`examples/10_evaluating_camera_models.py` now compares **EUCM vs
Double Sphere**, so the EUCM⁺ and DS⁺ rows here can no longer be reproduced verbatim — they were
captured from earlier versions of the script.

This page applies the [model-evaluation framework](choosing_a_camera_model.md) to a real
question that was live at the time: should we ship EUCM⁺ as a default, and does DS⁺ beat the
standard model? `python examples/10_evaluating_camera_models.py` runs the current EUCM and Double
Sphere version of the framework.

![Median reprojection error of four models on three lenses, from the table below](../assets/guide/case-study-medians.webp){ .shot }

The figure plots the table below. It is a historical record: EUCM⁺ and DS⁺ are no longer in the
library, so those two bars cannot be re-run.

One caution from the current framework run — EUCM's fit on the demanding lens depends on its bounds and start.

Three settings of the same fit give 5.83, 2.18 and 2.61 px (see diagnostic D of the [framework page](choosing_a_camera_model.md)). Read the EUCM column as the fits that were run, not as the limit of EUCM.

At the time of this study, the library shipped two extended wide-FOV models: DS⁺ and EUCM⁺.
Neither is available in the current library. For current choices, use the
[model-evaluation framework](choosing_a_camera_model.md).

Each added a [division-distortion](https://en.wikipedia.org/wiki/Distortion_(optics)) term and
a tilt (decentering) term on top of a classic core — UCM for DS⁺, EUCM for EUCM⁺ — for 9
parameters each.

The study asked:

1. Is **EUCM⁺** a sound design, or a parameter-padded one that should be retired?
2. Does **DS⁺** have any real edge over **Kannala-Brandt** (KB), the de-facto standard?

This is a worked example of answering both *with measurements*. It also demonstrates
something harder: **reporting a result that contradicts what you hoped for.**

We set out half-expecting to "prove EUCM⁺ is wrong." The data forced a more precise — and more
useful — conclusion.

That correction is the most important thing on this page, so it's told in full, not hidden.

We evaluated on three real lenses (plus the two reproducible ground-truth lenses in the
[framework script](choosing_a_camera_model.md)):

| lens | FOV | character |
|---|---|---|
| **TUM-VI cam0** (public) | ~169° | benign, smooth profile |
| **Industrial fisheye, full-FOV capture** | ~158° | strong θ⁵ bend, periphery observed |
| **Same lens class, inner-field only** | ~158° | as seen by a multi-camera rig (limited FOV) |

All numbers below are **median reprojection error in pixels** from a from-scratch,
multi-start fit — multi-start matters, see the [false start](#a-false-start-we-corrected)
below.

The TUM-VI capture is public, but reproducing the removed-model columns requires the
historical implementations used for this study.

The two **industrial 158°** rows come from private lens captures *not* shipped with this repo
— only the lens character is given, no proprietary data.

The current [framework script](choosing_a_camera_model.md) uses two reproducible ground-truth
lenses to demonstrate the diagnostics with supported models; it does not reproduce the
removed-model columns below.

| lens | KB (8p) | EUCM (6p) | EUCM⁺ (9p) | DS⁺ (9p) | note |
|---|---|---|---|---|---|
| TUM-VI 169° (benign) | 0.082 | 0.083 | 0.082 | 0.082 | all tie |
| Industrial 158° full-FOV | 0.285 | 2.096 | 0.311 | 0.224 | DS⁺ best, EUCM 2.096 px |
| Industrial 158° inner-field | 0.366 | 0.659 | 0.607 | 0.365 | DS⁺ ties KB |

---

## Question 1: is EUCM⁺ a wrong choice?

The historical investigation distinguished a poor fit from a general claim about model capacity. Its first hypothesis changed after checking the data.

### A false start we corrected

Our first reading of one lens — the inner-field 158° fit — was this claim:

*"EUCM⁺'s extra parameter λ₁ is collinear with EUCM's β, the shape Jacobian is numerically
rank-deficient (condition number ~10¹⁸), so λ₁ is redundant — EUCM⁺ is mathematically a wrong
model."*

It's a tidy story. It is also **over-claimed**, and we retracted it. Two checks broke it:

- **Capacity check across lenses (diagnostic A).** On the full-FOV lens, EUCM alone fails badly
  (2.10 px) and adding λ₁ rescues it to 0.31 px — a 7× improvement. A *redundant* parameter
  can't do that.
- **The constraint check (diagnostic D), initially skipped.** The rank-deficiency was at a fit
  where EUCM's α had hit its `≤1` bound and β had collapsed to 0.001 — a *boundary* artifact.

In the historical bound-relaxation runs, the best recorded EUCM fit was ~1.2 px, compared
with EUCM⁺'s 0.31 px. That result challenged the redundancy claim for those fits; it did not
establish EUCM's best possible residual across all bounds and initializations.

A single condition number at a single fit is not a proof. Identifiability (B) is only
meaningful *together* with capacity (A) and constraint (D) checks.

The honest verdict is not "EUCM⁺ is wrong" — that's false — but the more careful one below.

### Why the study recommended removing EUCM⁺

The study found little reason to retain EUCM⁺ among the tested alternatives:

- **Redundancy (C).** λ₁'s first-order radial effect is ~collinear with β: residual outside
  span{α,β} is **0.45% (benign) and 1.19% (demanding)**, `|cos|` up to 0.9995.

One of EUCM⁺'s
  three shape DOF mostly re-describes
  another, paying the conditioning cost (diagnostic B: cond 5.9e6 on the benign lens) for
  little new capacity.

- **Dominated at equal cost.** At the *same* 9 parameters, **DS⁺ beat it on both demanding
  captures** (0.224 vs 0.311 full-FOV; 0.365 vs 0.607 inner-field) — because DS⁺ spends its third
  shape DOF on something independent (next section) instead of a near-duplicate of β.
- **Did not beat KB in these comparisons**, and had the **worst valid coverage** (92% of pixels unproject on the
  inner-field lens, vs 100% for KB/EUCM).
- On the **benign** lens its λ₁ is *fully* idle (C: 0.45% residual) — pure parameter padding.

The historical recommendation was to deprecate EUCM⁺: EUCM used fewer parameters on the
benign lens, while DS⁺ achieved lower residuals at the same parameter count on the demanding
captures. This supported a library-maintenance decision, not a universal ranking of models.

---

## Question 2: does DS⁺ have any edge over Kannala-Brandt?

Here the honest answer is split — a real edge in two places, a clear loss in another. We report
all three rather than cherry-picking the win.

### Accuracy: a small but *consistent* edge

DS⁺ matches-or-beats KB on all three lenses — it ties on benign (0.082) and inner-field
(0.365 ≈ 0.366), and posts a genuine **~21% win on the demanding full-FOV lens** (0.224 vs
0.285). It did not lose to KB in these three comparisons.

Against the *closed-form* family the gap is decisive: on the demanding lens, DS⁺'s 0.224 beats
EUCM's 2.096 and EUCM⁺'s 0.311. Among the models tested here, DS⁺ was the only closed-form-invertible alternative that
matched or improved on KB's recorded residuals.

That holds because (diagnostic C) its second division term λ₂ stays genuinely independent
(residual **4–13%**, vs EUCM⁺'s ~1%), and (diagnostic B) all three shape DOF stay identifiable
on a lens that needs them.

### Compute: KB wins the unproject-bound operations

This is where the "more modern model = better" intuition fails.

DS⁺'s 2-term division needs a **Ferrari quartic** (complex arithmetic) whenever λ₂≠0, and λ₂
is *essential* on both 158° lenses. So its closed form is **~2× slower than KB's Newton
iteration**, not faster:

| operation (per the questions a 3D pipeline asks) | KB | DS⁺ | winner |
|---|---|---|---|
| 3D → image (project) | 10.6 ms | 9.8 ms | ~tie |
| 2D → bearing (unproject) | 10–16 ms / 160k | 22–32 ms | **KB ~2×** |
| 2D → 3D (= unproject × depth) | = unproject | = unproject | **KB** |
| full-frame undistortion map (1.05M px) | 105 ms | 194 ms | **KB** |
| round-trip exactness | **7e-15** (machine) | 5e-13 | **KB** |
| valid pixel coverage (demanding) | **100%** | 98% | **KB** |

We earlier described KB's iterative unproject as "approximate ~1e-6." That's wrong — KB's
Newton converges to **machine precision (7e-15)**.

"Iterative" means *variable-latency and occasionally non-convergent at the rim*, not
inaccurate.

### DS⁺'s genuine edge over KB: closed-form, non-iterative invertibility

A finite algebraic unproject (no Newton loop) buys things throughput numbers don't show,
*plus* the small accuracy win:

- exact analytic differentiability — Jacobians for bundle adjustment / autodiff without
  unrolling an iteration;
- deterministic, data-independent latency (matters on GPU / SIMD, where divergent per-pixel
  iteration counts stall a warp);
- no convergence-failure path (KB left 0.4% of extreme-periphery pixels invalid on TUM-VI; DS⁺
  is algebraic).

**Verdict on Q2.** DS⁺ does **not** dominate KB. It wins on accuracy (small, consistent) and on
analytic invertibility (differentiable / deterministic pipelines). KB wins on raw
unproject/undistort throughput (~2×), and ties on project.

These trade-offs motivated the study's original recommendation, but they do not justify
using DS⁺ today: it was subsequently removed because its tilt parameters absorb rig camera
rotation. Compare the supported models using the [current framework](choosing_a_camera_model.md).

---

## What the historical study concluded

- EUCM⁺: remove it based on the measured trade-offs, without calling its additional radial
  capacity mathematically useless. Its removal followed in ADR-0010.
- DS⁺: retain it based on these lens-fit and inverse-operation results. That recommendation
  was later superseded by the rig identifiability finding and removal in ADR-0031.
- KB: prefer it when the measured unprojection throughput was the deciding factor.

For a new calibration, evaluate the [currently supported models](choosing_a_camera_model.md)
on your lens and downstream task.

The meta-lesson is the reason this is in the *learning* track at all: **we reported the
finding that contradicted our hypothesis.**

The tidy "EUCM⁺ is provably wrong" story was more satisfying than "EUCM⁺ is dominated but its
λ₁ does real work" — and it was false. Diagnostics A and D caught it; honesty kept it caught.

A camera-model evaluation is only worth as much as its willingness to publish the result it
didn't want.

## Apply the method with current models

1. Follow the [current evaluation framework](choosing_a_camera_model.md), which compares EUCM
   and Double Sphere against two reproducible KB ground-truth lenses.
2. Read diagnostic D's bound sweep alongside the fit residuals. Report the settings actually
   tested; a residual from one optimizer run is not a model-family limit.
3. Compare the recorded operation timings and valid coverage before choosing a model for
   your application. The historical DS⁺ and EUCM⁺ rows above are context, not current APIs.

**Built on:** [the model-evaluation framework](choosing_a_camera_model.md). **Related:**
[Are two models the same camera?](are_two_models_the_same_camera.md) ·
[The Double Sphere model](../learn/02_double_sphere_model.md).
