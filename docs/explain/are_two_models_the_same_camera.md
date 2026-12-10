---
description: "Compare different camera models through their predicted rays and pixels, accounting for focal conventions and sampled coverage."
---

# Are two different camera models the *same camera*?

Compare a Kannala-Brandt and a Double Sphere calibration of the same lens, and see that two different parameter vectors can describe one camera.

![Left: the two radial profiles lie on top of each other. Right: the distance between the two projections stays under 0.03 px out to 75 degrees](../assets/guide/two-models-curve.webp){ .shot }

Complete the [source and TUM-VI setup](../learn/README.md#setup-once), then run `python examples/05_model_equivalence.py` from the repository root. The figure and transcripts record a particular run; use them to interpret your output. Optional filters and `2>/dev/null` in the transcripts use a Unix shell; omit them on other shells.

In the [capstone](../learn/capstone_calibrating_a_real_camera.md) we calibrated the *same*
TUM-VI lens two ways and
got parameters that look nothing alike:

| Parameter | Kannala–Brandt | Double Sphere |
|---|---|---|
| `fx`, `fy` | 190.987, 190.971 | 248.489, 248.467 |
| `cx`, `cy` | 254.956, 256.840 | 254.951, 256.842 |
| Shape | `k=[0.0067, -0.0052, 0.0019, -0.0006]` | `xi=0.3007`, `alpha=0.7190` |

The stored `fx` values differ by **58 pixels (30%)**, because their parameter definitions differ.

The derivation explains the focal-length difference. The measurements show close agreement
between these two calibrations at the sampled field angles, with larger differences near the
rim. They do not prove that the two maps are identical.

## 1. A camera is a radial profile, not a parameter vector

Both lenses here are central and (very nearly) radially symmetric: `fx≈fy`, and the
principal points agree to a fraction of a pixel.

For this radially symmetric projection, compare the **radial profile**
`r(θ)`: a ray arriving at angle `θ` off the optical axis lands at distance `r` from the
principal point.

Project is just "wrap `r(θ)` around the optical center"; unproject is its inverse.

So the real question isn't "do the parameter vectors match" — they're just two coordinate
systems. It's **do the two `r(θ)` curves coincide?** Parameters are coordinates; the camera
is the curve.

<span id="2-the-focal-mystery-solved-fx-is-model-relative"></span>

## 2. Compare focal scales near the optical axis

Near the optical axis every reasonable model is locally linear: `r(θ) ≈ f_eff · θ` for small `θ`.

That slope `f_eff = dr/dθ|₀` is the **paraxial focal length** — a model-independent local angular-to-pixel scale. Compute it for each model.

### Kannala-Brandt: `fx` already *is* the paraxial focal

Kannala-Brandt defines the profile directly as a polynomial in the angle:

$$
r(\theta) = f_{KB} \left(\theta + k_1\theta^3 + k_2\theta^5 + k_3\theta^7 + k_4\theta^9\right)
$$


Differentiating at `θ = 0` kills every higher-order term, since each one carries a positive
power of `θ`:

$$
\left.\frac{dr}{d\theta}\right|_0 = f_{KB}
$$


### Double Sphere: `fx` is *not* the paraxial focal

Double Sphere builds the profile geometrically (see
[Chapter 2](../learn/02_double_sphere_model.md)). For a unit ray `(sinθ, 0, cosθ)` the
projection in [`ds_math.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/models/ds_math.py#L20-L51)
gives, with `d1 = 1`:

$$
z_1 = \cos\theta + \xi
$$


$$
d_2 = \sqrt{\sin^2\theta + (\cos\theta+\xi)^2} = \sqrt{1 + 2\xi\cos\theta + \xi^2}
$$


$$
\mathrm{den} = \alpha\, d_2 + (1-\alpha)\, z_1
$$


$$
r(\theta) = f_{DS} \cdot \frac{\sin\theta}{\mathrm{den}}
$$


For `ξ > −1`, as in this example, take `θ → 0` (`sinθ → θ`, `cosθ → 1`):

$$
d_2 \to \sqrt{1 + 2\xi + \xi^2} = \sqrt{(1+\xi)^2} = 1 + \xi
$$


$$
\mathrm{den} \to \alpha(1+\xi) + (1-\alpha)(1+\xi) = 1 + \xi
$$


$$
r(\theta) \to f_{DS}\, \frac{\theta}{1+\xi}
$$


$$
\left.\frac{dr}{d\theta}\right|_0 = \frac{f_{DS}}{1+\xi}
$$


For Double Sphere with `ξ > −1`, the horizontal paraxial scale is `fx/(1+ξ)`. Keep the stored `fx` when constructing the model; use the paraxial scale for this cross-model comparison.

The bundled fixture checks this general identity directly: finite-differencing the real
`DoubleSphereModel.project` at a tiny angle off-axis reproduces `fx/(1+ξ)` to
**1.56e-09 px**.

That confirms the derivation, not the specific TUM-VI numbers below — those need the
external dataset (see the box above).

{* docs_src/explain/are_two_models_the_same_camera/paraxial_focal_check.py *}

<div class="termy">

```console
$ python -m docs_src.explain.are_two_models_the_same_camera.paraxial_focal_check
fx=711.5745  xi=0.1832
closed form   fx/(1+xi)        = 601.392276
finite diff   radius(h)/h      = 601.392276   (h=1e-05 rad)
difference                     = 1.56e-09 px
```

</div>

Now plug in the calibrated TUM-VI numbers from the top of the page:

| Model | Paraxial focal scale at the axis |
|---|---|
| KB | `fx_KB` = **190.987** |
| DS | `fx_DS/(1+ξ)` = 248.489 / 1.3007 = **191.041** |

The paraxial scales are **0.055 px apart — 0.03%**. The raw `fx` gap therefore does not imply a comparable difference in near-axis projection.

## 3. Do the full maps agree? (measured, across the field)

The paraxial match only covers `θ→0`. To compare the *whole* lens, push identical rays and
pixels through both calibrated models. That comparison needs the two full TUM-VI fits, so
it runs in
[`examples/05_model_equivalence.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/05_model_equivalence.py),
trimmed here to its two measurement loops:

```python
import numpy as np

# kb, ds: KannalaBrandtModel / DoubleSphereModel, both calibrated on the same corners
# W, H: the frame resolution

# PROJECT — pixel distance between the two images of the same ray, at each field angle
for deg in [0, 15, 30, 45, 60, 75, 90]:
    th = np.deg2rad(deg)
    phis = np.linspace(0, 2 * np.pi, 60, endpoint=False)          # sweep azimuth at this angle
    dirs = np.stack([np.sin(th) * np.cos(phis), np.sin(th) * np.sin(phis),
                     np.cos(th) * np.ones_like(phis)], axis=1)    # (60, 3) unit rays
    ukb, vk = kb.project(dirs)
    uds, vd = ds.project(dirs)
    ok = vk & vd
    d = np.linalg.norm(ukb[ok] - uds[ok], axis=1)                 # per-ray pixel gap

# UNPROJECT — angle between the KB-ray and DS-ray, over a grid of pixels
ys, xs = np.mgrid[8:H:16, 8:W:16]                                  # every 16th pixel
px = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float)     # (N, 2) pixel grid
rk, ok1 = kb.unproject(px)
rd, ok2 = ds.unproject(px)
ok = ok1 & ok2
ang = np.rad2deg(np.arccos(np.clip(np.sum(rk[ok] * rd[ok], axis=1), -1, 1)))
```

<div class="termy">

```console
$ python examples/05_model_equivalence.py --stride 6 2>/dev/null
Calibrating KB and DS on the same 73 frames of corners ...
  KB: KannalaBrandtModel(fx=190.987, fy=190.971, cx=254.956, cy=256.840, k=[0.00669, -0.00521, 0.00187, -0.00062])
  DS: DoubleSphereModel(fx=248.489, fy=248.467, cx=254.951, cy=256.842, xi=0.3007, alpha=0.7190)
...
  PROJECT — pixel distance between the two images of the same ray:
     θ(deg)     mean Δpx     max Δpx
          0       0.0055       0.0055
         15       0.0107       0.0155
         30       0.0078       0.0122
         45       0.0108       0.0156
         60       0.0192       0.0244
         75       0.0057       0.0075
         90       0.5035       0.5091

  UNPROJECT — angle between KB-ray and DS-ray over 1020 pixels:
     median=0.0038°   mean=0.0664°   max=3.4655°
```

</div>

At 45°, the models are still sub-0.02 px apart. At the sampled angles through 75°,
their projection gaps remain below 0.03 px, smaller than the reported ~0.08 px
calibration residual.

At the sampled angles through 75°, the largest measured gap is below 0.03 px. Whether that
is acceptable depends on the application; the finite samples do not establish identical maps
at every ray between them.

Only at the 90° rim do they still part ways — a ray parallel to the image plane, which a
lens like this barely if ever observes directly.

The recorded `project(unproject(·))` round trips are about **1e-13 px** on the tested samples. Small internal numerical error does not imply that two models agree with one another or with the physical lens.

## 4. Why the rim diverges — and why it's not a contradiction

Look at where the calibration board actually was:

<div class="termy">

```console
$ python examples/05_model_equivalence.py --stride 6 2>/dev/null | grep "field angle"
  field angle of detected corners: median=42.0°  p95=70.3°  max=86.4°
```

</div>

The detected corners reach 86.4°, with 95% at or below 70.3°. The projection comparison
samples angles through 90°; its sampled values through 75° differ by less than 0.03 px.

The 90° comparison lies beyond the maximum detected angle in this run.

Neither calibration has a detected corner at 90° in this run. Their different functional
forms extrapolate beyond the observed range:

KB uses a polynomial in angle; DS uses a different geometric expression. Their extrapolations need not agree.

The 0.5 px gap at 90° isn't two models disagreeing about a measured fact — it's two models
*guessing* about the sliver of the field neither one ever saw.

Better peripheral observations reduce extrapolation. Agreement inside the observed field still needs validation on independent observations; coverage alone is not an accuracy guarantee.

<span id="verdict"></span>

## What the comparison establishes

- These fitted maps are not identical: the measured projection gap reaches about 0.51 px
  at 90°, beyond the largest observed corner angle of 86.4°.
- They agree closely on the reported samples through 75°: projection differs by less than
  0.03 px, and the paraxial focal lengths differ by 0.03%. The sampled projection gaps are
  below the reported ~0.08 px calibration residual.
- Over the sampled pixel grid, unprojection differs by a median of 0.0038° and a maximum
  of 3.4655°. These angular measurements have different units from the pixel residual and
  should be assessed separately.

Do not compare cameras by their parameters — `fx`, `ξ`,
the `k`'s mean different things in different models.

Compare them by **behavior** instead: the `r(θ)` curve, or directly the reprojection error
of one model's rays through the other. Report the sampled domain, residuals and application
tolerance together; close agreement on a finite sample is not proof of equivalence everywhere.

## Compare another focal scale or angular range { #try-it-yourself }

1. In the example, also print `fy_DS/(1+ξ)` vs `fy_KB`. Does the vertical paraxial focal
   match too? (It should — same derivation, `y` instead of `x`.)
2. Restrict the project-agreement loop to `θ ≤ 55°` and report the maximum sampled Δpx.
   This is an inner-field subset, not the data boundary: the recorded maximum is 86.4°.
   Compare it with the sampled gap at 90° and state both angular ranges.
3. Re-run the capstone with `--stride 2` so more wide-angle corners are included, then redo
   this comparison. Does the agreement extend to larger θ as the data reaches further out?

**Next:** if two models can describe the same camera, choosing one is a measurable question. See
[Is this model right for my lens?](choosing_a_camera_model.md) and the worked
[EUCM⁺ vs DS⁺ vs KB case study (historical)](case_study_eucmplus_dsplus_kb.md).

**Back to:** the [capstone](../learn/capstone_calibrating_a_real_camera.md), or the
[robust-loss deep-dive](../learn/robust_losses_and_evaluation.md).
