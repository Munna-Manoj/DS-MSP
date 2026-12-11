---
description: "Look up camera-model conversion interfaces, fitting controls, and conversion quality results."
---

<span id="ds_mspadapt"></span>

# Camera-model conversion API

Fit a target camera model to a calibrated source using `ds_msp.adapt`. Conversion approximates the source projection; it does not add new measurements of the physical lens.

Use `convert` for a camera object or `convert_from_lensinfo` for saved lens data. Inspect fit error and retained sample counts together. Follow [model conversion](../how-to/convert_between_models.md) for a runnable example and report definitions.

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
