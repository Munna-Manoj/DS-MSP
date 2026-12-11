---
description: "Fit a target camera model to an existing calibration and inspect conversion error over the field of view you need."
---

# Convert a calibration between camera models

Fit another camera model to an existing calibration in Python, without reopening the calibration photos. Use this when a downstream tool expects a different model, then check how much projection error and field-of-view coverage the conversion changes.

What you need:

- DS-MSP installed: `pip install ds-msp`.
- A *source* model you have already calibrated. This recipe uses the bundled sample calibration so it runs with no files; [load your own](#load-your-own-calibration) at the end.

Conversion fits the target model to reproduce the source's geometry. It adds no new information.


For the Python example modules on this page, follow [the source-repository setup](../learn/README.md#setup-once) and run `python -m docs_src...` from the repository root. Bundled-example programs do not require the optional TUM-VI download.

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

`kb` is the fitted `KannalaBrandtModel`. Its projections approximate the source camera over the sampled region.

`report["rms_px"]` is the root-mean-square pixel disagreement between the two models, sampled over the fitted region. Here it reads 0.0027 px. That is small sampled disagreement, not proof of an exact conversion or a check against the physical lens.

You pass `KannalaBrandtModel` (the class), not an instance. The converter
constructs and fits the target itself.

## Choose a profile

`convert()` uses only the source lens parameters and the image resolution. The
`profile` argument decides what the fit aims at:

| `profile` | Fits | Use it when |
| :--- | :--- | :--- |
| `"calibration"` (default) | Samples a disk around the principal point, including valid source rays beyond 90° incidence; uses Cauchy weighting. | Approximate the source over a central lens region while reducing the influence of large disagreements. |
| `"fca"` | Samples the full image in the forward hemisphere (`z > 0`) and uses plain least squares. | Compare forward-facing ray maps with the original Fisheye-Calib-Adapter settings. |

The default disk has radius `max(width, height)/2` around the principal point. This is a sampling choice, not knowledge of where your board was actually observed. If you have a saved [lensinfo file](convert_with_lensinfo.md), it supplies representative board views instead.

For the default Cauchy weighting, the scale is `sqrt((1.4826·MAD)² + 0.5²)` px, where MAD is the median absolute deviation used to estimate residual spread. The 0.5 px term keeps the scale from becoming too small.

A recorded comparison on four real fisheye cameras (130–190°), against direct DS-MSP fits of the target model, found:

- The default profile came within +1% in 21 of 24 fair cases, and within +1.7% in all of them.
- The worst case was EUCM → DS on a 190° camera.
- On the 140° camera, KB4 → DS is +41% with `"fca"` and −6% with `"calibration"`.

You can override these settings individually:

- `domain`, `region`
- `loss`, `loss_floor_px`
- `weighting`

The [lensinfo comparison](convert_with_lensinfo.md#how-close-is-it) reports a smaller gap on its selected evaluation cases. Neither profile guarantees a fixed percentage for a new lens.

## Read the quality report

Read error and coverage together. The report evaluates a finite sample of the model mapping; a small error on the remaining valid samples can hide a region the target cannot project.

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
| `rms_px` | Root-mean-square pixel disagreement on the evaluated samples where the target projection is valid. |
| `max_px` | Worst single-sample error — catches edge-of-image blow-ups. |
| `median_px` | Median pixel error. |
| `fov_covered_deg` | Twice the widest incidence angle among the source samples retained for evaluation, before testing target validity. |
| `n_forward`, `n_target_valid` | Retained source sample count and count with valid target projection. Compare them to detect lost coverage. |
| `n_dropped_beyond_90deg` | Valid source rays the `"forward"` domain skipped (0 with the default profile). |
| `converged` | Solver success combined with a finite RMS below 25% of the image diagonal. This is a coarse failure check, not an application accuracy threshold. |
| `source_model` / `target_model` | The two models' names. |

Check `converged`, the RMS and maximum errors, and whether `n_target_valid` covers the retained source samples. Then compare those errors with your application’s tolerance and test the rays or images you will actually use.

## Pick a target model

Any supported camera-model class can be a target. The fit depends on the chosen model, sampled region, parameter bounds, initialization, and optimization result. These numbers are from converting the
bundled Double Sphere calibration (1920×1080) with the default profile.

With `profile="fca"` the lossy rows read lower (UCM 0.334, RadTan 0.768). That profile minimises ray-map RMS over the whole image, while the default reduces the influence of large residuals over its disk-shaped region. Compare the same region and error definition before ranking the results.

| Target model | Class | Recorded `rms_px` | Interpretation for this sample |
| :--- | :--- | :--- | :--- |
| Kannala-Brandt | `KannalaBrandtModel` | 0.0027 | Small sampled disagreement; inspect coverage before export. |
| EUCM | `EUCMModel` | 0.044 | Small sampled disagreement on this region. |
| UCM | `UCMModel` | 1.071 | Larger disagreement; compare with your pixel tolerance. |
| RadTan @ 120° | `RadTanModel` | 1.220 | Applies only to the requested 120° view. |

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

`max_fov_deg` is the **full** angle. The report now reflects the 120° cone the pinhole model is meant to cover, not the unrepresentable peripheral rays.

Two things to read from the output:

- `fov_covered_deg` is 119.9, just under the 120.0 requested. The fit samples a discrete pixel grid, so the widest sampled ray lands a fraction of a degree inside the cap.
- A low `rms_px` over a restricted FOV means faithful *within that FOV*, not lossless. Check `fov_covered_deg` against the field of view your application uses.

## Use the converted model everywhere

The converted object implements `CameraModel`, so services written against that interface can use it. Check each external exporter’s supported model list separately. This example uses the converted camera for pose estimation:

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

This excerpt needs your own JSON parameter file. Replace `results/calibration_params.json` with that file’s path and replace the sample image dimensions with your calibration’s resolution. The JSON must contain the model parameters listed below; it is not the full `intrinsics.json` record produced by the calibration command.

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

`from_dict` expects the model's parameter names as keys; for Double Sphere that is `fx, fy, cx, cy, xi, alpha`. Each model has a matching `to_dict` to save back.

Pass your camera's actual `width`/`height` so the sampling and report cover the real sensor.

<span id="related"></span>

## Continue with model equivalence and conversion details

- **Why two different models can describe the same camera** — the intuition behind
  why conversion works at all:
  [Are two models the same camera?](../explain/are_two_models_the_same_camera.md)
- **The `adapt` API** (`convert`, the report fields, sampling):
  [Multi-model library & conversion](../MULTI_MODEL.md).

---

The sample→unproject→linear-seed→refine conversion design follows the public
[Fisheye-Calib-Adapter](https://github.com/eowjd0512/fisheye-calib-adapter) work
(credited in the project README). Source:
[`ds_msp/adapt/convert.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/adapt/convert.py),
[`ds_msp/adapt/evaluate.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/adapt/evaluate.py).
