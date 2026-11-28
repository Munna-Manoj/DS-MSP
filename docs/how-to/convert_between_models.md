# Convert a calibration between camera models

Translate an already-calibrated camera from one model to another **without images
and without recalibrating** — e.g. take a Double Sphere calibration and hand a
downstream tool an OpenCV-ready Kannala-Brandt model instead.

> **Prerequisites**
> - DS-MSP installed (`pip install ds-msp`).
> - A *source* model you have already calibrated. This recipe uses the bundled
>   sample calibration so it runs with no files; [load your own](#load-your-own-calibration) at the end.
> - You want a different model's parameters, not new measurements. Conversion fits
>   the target model to reproduce the source's geometry; it adds no new information.

## Convert in one call

`convert(source, target_class, width=..., height=...)` returns the fitted target
model and a quality report. Pass the source *instance* and the target *class*:

{* docs_src/how_to/convert_between_models/convert_in_one_call.py hl[14:16] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.convert_in_one_call
rms_px=0.00273
converged=True
```

</div>

`kb` is a `KannalaBrandtModel` whose `project`/`unproject` reproduce the original
Double Sphere camera.

`report["rms_px"]` is the
<abbr title="Root Mean Square">RMS</abbr> pixel disagreement between the two
models, sampled over the fitted region. Here it reads **0.0027 px**, far below one
pixel, so the conversion is effectively lossless.

/// tip
You pass `KannalaBrandtModel` (the class), not an instance. The converter
constructs and fits the target itself.
///

## Choose a profile

`convert()` uses only the source lens parameters and the image resolution. The
`profile` argument decides what the fit aims at:

| `profile` | Fits | Use it when |
| :--- | :--- | :--- |
| `"calibration"` (default) | every source ray including those beyond 90° (FOV > 180°), only within `max(width, height)/2` of the principal point, with a Cauchy loss (scale `sqrt((1.4826·MAD)² + 0.5²)` px) | you want the model a direct calibration of the target would give from the same images |
| `"fca"` | the forward hemisphere (z > 0) over the whole image, plain least squares (the original Fisheye-Calib-Adapter behaviour) | you want the tightest ray-map agreement over the whole image, e.g. between two analytic models |

Why the default fits only the disk: a calibration board reaches the image edges along the
long side but almost never the image corners, so the source model is extrapolated there.
Fitting that extrapolation pulls the target away from the real lens. On four real fisheye
cameras (130–190°), the default profile came within +1% of a direct DS-MSP calibration of
the target in 21 of 24 fair cases, and within +1.7% in all of them (the worst was EUCM → DS
on a 190° camera). On the 140° camera, KB4 → DS is +41% with `"fca"` and −6% with
`"calibration"`. Individual settings (`domain`, `region`, `loss`, `loss_floor_px`,
`weighting`) can be overridden explicitly. To stay within 1% on every tested case, convert
from the calibration's [lensinfo](convert_with_lensinfo.md) instead.

## Read the quality report

The report tells you whether the conversion is faithful and over what field of
view. Always check it. Some conversions are lossy, and the report is how you catch
that — a conversion never fails silently.

{* docs_src/how_to/convert_between_models/quality_report.py hl[15:19] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.quality_report
median_px=0.00184
max_px=0.03454
fov_covered_deg=222.7
source_model='ds'
target_model='kb'
```

</div>

| Field | Meaning |
| :--- | :--- |
| `rms_px` | RMS pixel disagreement between source and target across the image. Your headline accuracy number. |
| `max_px` | Worst single-sample error — catches edge-of-image blow-ups. |
| `median_px` | Median pixel error. |
| `fov_covered_deg` | Full-angle <abbr title="Field of View">FOV</abbr> the fit covered, beyond 180° for wide lenses with the default profile. A narrow target shrinks this. |
| `n_dropped_beyond_90deg` | Valid source rays the `"forward"` domain skipped (0 with the default profile). |
| `converged` | `True` if the nonlinear least-squares refine (trust-region reflective) converged. |
| `source_model` / `target_model` | The two models' names. |

A conversion is trustworthy when `converged` is `True` **and** `rms_px` is small
relative to a pixel over the `fov_covered_deg` you care about.

## Pick a target model

Any model in the library is a valid target. How well it reproduces the source
depends on how expressive the target is. These numbers are from converting the
bundled Double Sphere calibration (1920×1080) with the default profile. With
`profile="fca"` the lossy rows read lower (UCM 0.334, RadTan 0.768): that profile minimises
ray-map RMS over the whole image, while the default down-weights what the target cannot represent:

| Target model | Class | `rms_px` | Verdict |
| :--- | :--- | :--- | :--- |
| Kannala-Brandt | `KannalaBrandtModel` | 0.0027 | near-exact; OpenCV `cv2.fisheye`-ready |
| EUCM | `EUCMModel` | 0.044 | near-exact |
| UCM | `UCMModel` | 1.071 | lossy — UCM has 1 shape parameter (`alpha`) vs. DS/EUCM's 2 |
| RadTan @ 120° | `RadTanModel` | 1.220 | lossy — pinhole cannot hold a wide FOV |

Supported models: **UCM, EUCM, Kannala-Brandt, RadTan, Double Sphere**.
All implement the same contract, so any can be a source *or* a target.

{* docs_src/how_to/convert_between_models/pick_target_model.py hl[12:13] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.pick_target_model
rms_px=0.044
```

</div>

## Restrict the FOV for narrow targets

Pinhole-style models (RadTan) cannot represent a >180° fisheye. Converting one without
limiting the field of view lets rays the target can never reproduce drag down the fit.
Pass `max_fov_deg` to fit and report only the representable region:

{* docs_src/how_to/convert_between_models/restrict_fov.py hl[14:16] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.restrict_fov
rms_px=1.220
fov_covered_deg=119.9
```

</div>

`max_fov_deg` is the **full** angle. The report now reflects the 120° cone the
pinhole model is meant to cover, instead of being dominated by unrepresentable
peripheral rays.

/// tip
`fov_covered_deg` reads 119.9, just under the 120.0 requested. The fit samples a
discrete pixel grid, so the widest sampled ray lands a fraction of a degree inside
the cap rather than exactly on it.
///

/// warning
A low `rms_px` over a restricted FOV does not mean the conversion is lossless — it
means it is faithful *within that FOV*. Check `fov_covered_deg` against the field
of view your application actually uses.
///

## Use the converted model everywhere

The converted model is a first-class camera model. Every service in DS-MSP depends
only on the model contract, so pose estimation, undistortion, and the rest work on
it unchanged. Converting is a one-line swap in your pipeline:

{* docs_src/how_to/convert_between_models/use_everywhere.py hl[21:22] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.use_everywhere
ok=True
```

</div>

Because KB and RadTan use exactly OpenCV's distortion conventions, the converted
model also plugs straight into OpenCV: `kb.K` and `kb.distortion` (shape `(4,)` for
KB) go directly into `cv2.fisheye.*`.

## Load your own calibration

The recipe above used `DoubleSphereModel.sample()` so it runs with no files. To
convert a calibration you produced, load it with `from_dict` and pass your real
image size.

/// warning
This snippet needs your own JSON file to run. `results/calibration_params.json` is
a placeholder path, not a bundled file — copy-pasting it as-is raises
`FileNotFoundError` until you point it at a real one. That is also why it stays a
hand-authored excerpt here rather than a `docs_src/` file: `docs_src/` files must
run unconditionally with no external input (see
[`docs_src/README.md`](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs_src/README.md)),
and there is no such thing as a bundled fixture for *your* camera.
///

```python
import json
from ds_msp import DoubleSphereModel, KannalaBrandtModel, convert

# point this at your own file; the JSON needs keys: fx, fy, cx, cy, xi, alpha
with open("results/calibration_params.json") as f:
    ds = DoubleSphereModel.from_dict(json.load(f))   # dict with fx, fy, cx, cy, xi, alpha

# use your camera's real sensor width/height, not the 1920x1080 placeholder
kb, report = convert(ds, KannalaBrandtModel, width=1920, height=1080)
print(report["rms_px"])
```

`from_dict` expects the model's parameter names as keys (for Double Sphere:
`fx, fy, cx, cy, xi, alpha`). Each model exposes a matching `to_dict` to save back.
Pass your camera's actual `width`/`height` so the sampling and report cover the
real sensor.

## Next steps

- **Why two different models can describe the same camera** — the intuition behind
  why conversion works at all:
  [Are two models the same camera?](../explain/are_two_models_the_same_camera.md)
- **The `adapt` API** (`convert`, the report fields, sampling):
  [Multi-model library & conversion](../MULTI_MODEL.md).

---

*Recap:* `convert(source, target_class, width, height)` fits a target model to an
existing calibration with no images, returns it plus a `report`, and the converted
model works with every DS-MSP feature. Check `report["rms_px"]`, `converged`, and
`fov_covered_deg`; use `max_fov_deg` for narrow targets.

The sample→unproject→linear-seed→refine conversion design follows the public
[Fisheye-Calib-Adapter](https://github.com/eowjd0512/fisheye-calib-adapter) work
(credited in the project README). Source:
[`ds_msp/adapt/convert.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/adapt/convert.py),
[`ds_msp/adapt/evaluate.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/adapt/evaluate.py).
