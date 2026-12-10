---
description: Use DS-MSP's shipped testing helpers to check custom camera models, projection Jacobians, and parameter retractions.
---

# Camera-model testing helpers

Use `ds_msp.testing` when implementing a camera model or checking a downstream model against DS-MSP's camera contract. The module provides a pinhole stand-in, synthetic point sampling, and finite-difference checks for projection Jacobians and retractions.

Read the [camera contract](core.md) before using these helpers. A passing gradient check compares analytic and numerical derivatives at the sampled inputs; it does not establish calibration accuracy on a physical lens.

::: ds_msp.testing
