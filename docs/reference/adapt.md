---
description: "Look up camera-model conversion interfaces, fitting controls, and conversion quality results."
---

<span id="ds_mspadapt"></span>

# Camera-model conversion API

Fit a second camera model to pixels predicted by an existing calibration. Conversion error measures how closely the new model reproduces the original projection. Testing the physical lens requires independent observations.

<details class="field-guide" markdown="1">
<summary>How should conversion error be reported?</summary>

Change one parameter of the original lens and compare the median and largest pixel shifts for the same set of viewing directions. This simulation illustrates the error measure. A conversion instead fits the parameters of the target model.

<div data-field="lens"></div>

</details>

| Available input | Entry point |
|---|---|
| Calibrated camera object | `convert` |
| Saved lens data | `convert_from_lensinfo` |

Read the sampled error alongside the retained sample count. A small error over the centre can hide a loss of coverage at the edges. The [model conversion guide](../how-to/convert_between_models.md) gives a runnable example and defines the report fields.

## Convert a camera object

Pass a source model, target class, and image dimensions. The result includes the fitted model and its sampled error report.

::: ds_msp.adapt.convert.convert
    options:
      heading_level: 3

## Select, measure, or convert saved lens data

Use the functions below to compare candidate models, inspect sampling, or fit representative views stored in a lens export.

::: ds_msp.adapt
    options:
      heading_level: 3
