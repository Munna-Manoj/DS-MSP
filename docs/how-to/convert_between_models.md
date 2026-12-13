---
description: "Fit a target camera model to an existing calibration and inspect conversion error over the field of view you need."
---

# Convert a calibration between camera models

If your application expects a different camera model, fit it to the lens you already calibrated. Check both how far the predicted pixels move and which viewing directions you lose.

<details class="field-guide" markdown="1">
<summary>Why compare the same viewing directions?</summary>

A **bearing** is a viewing direction. Change the axial shift and inspect the arrows at the center and edge. The simulation keeps each direction fixed, so the arrows show how the lens parameters alone move the predicted pixels.

<div data-field="lens"></div>

</details>

Follow [the source setup](../learn/README.md#setup-once) and run the Python examples from the repository root. The first example uses a bundled calibration. Once you know how to read the report, [load your own calibration](#load-your-own-calibration).

## Convert in one call

Supply the calibrated camera object, the target model class and the image dimensions. The converter creates the new camera and returns it with a report.

{* docs_src/how_to/convert_between_models/convert_in_one_call.py hl[14:16] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.convert_in_one_call
rms_px=0.00273
converged=True
```

</div>

The fitted Kannala–Brandt model and the original camera differ by 0.0027 pixels in root-mean-square (RMS) distance over the sampled directions. Both predictions could still differ from the physical lens. Check a separate photograph if you need to measure physical accuracy.

## Choose a profile

The source parameters and resolution define a map from pixels to directions. A profile chooses where to sample that map and how much each sample influences the fit.

| `profile` | Fits | Use it when |
| :--- | :--- | :--- |
| `"calibration"` (default) | Samples a disk around the principal point, including valid source rays beyond 90° incidence; uses Cauchy weighting. | Approximate the source over a central lens region while reducing the influence of large disagreements. |
| `"fca"` | Samples the full image in the forward hemisphere (`z > 0`) and uses plain least squares. | Compare forward-facing ray maps with the original Fisheye-Calib-Adapter settings. |

The default disk is centered on the principal point, the pixel on the optical axis. Its radius is half the longer image dimension. The disk may include areas where no board was ever detected. A [saved lens file](convert_with_lensinfo.md) supplies representative board views if you want to match their coverage.

The default Cauchy weighting reduces the influence of large differences. Let MAD denote the median absolute deviation of the residuals in pixels. The scale in pixels is

$$
s = \sqrt{(1.4826\,\mathrm{MAD})^2 + 0.5^2}.
$$

Even if the measured spread vanishes, the 0.5 pixel term keeps the scale positive.

A recorded experiment compared conversion with direct fits of the target model on four fisheye cameras covering 130° to 190°. It retained cases where the source calibration fit the observations at least as well as the direct target calibration. Positive percentages mean a higher error after conversion.

- The default profile increased the error by at most 1% in 21 of the 24 retained cases. The largest increase was 1.7%.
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

The table compares four targets for the bundled 1920 × 1080 Double Sphere calibration. The Unified Camera Model (UCM) and Extended Unified Camera Model (EUCM) use different projection shapes. RadTan is a pinhole with radial and tangential distortion. Only the RadTan row restricts the field to 120°. All rows use the default profile.

The alternative FCA profile gives lower RMS values for UCM (0.334 pixels) and RadTan (0.768 pixels). The sampling region and weights also changed. Compare the same region and error definition before ranking the results.

| Target model | Class | Recorded `rms_px` | Interpretation for this sample |
| :--- | :--- | :--- | :--- |
| Kannala-Brandt | `KannalaBrandtModel` | 0.0027 | Small sampled disagreement; inspect coverage before export. |
| EUCM | `EUCMModel` | 0.044 | Small sampled disagreement on this region. |
| UCM | `UCMModel` | 1.071 | Larger disagreement; compare with your pixel tolerance. |
| RadTan @ 120° | `RadTanModel` | 1.220 | Applies only to the requested 120° view. |

All five models can serve as either source or target. Reproduce the EUCM row with the following program.

{* docs_src/how_to/convert_between_models/pick_target_model.py hl[12:13] *}

<div class="termy">

```console
$ python -m docs_src.how_to.convert_between_models.pick_target_model
rms_px=0.044
```

</div>

## Restrict the FOV for narrow targets

RadTan starts with a forward pinhole projection. Directions 90° or more from the optical axis have no forward intersection with its image plane. For a wide source, choose a smaller full field of view that covers the region you need. The example applies that limit to both the fit and the report.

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
