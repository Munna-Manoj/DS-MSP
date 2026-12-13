---
description: Use DS-MSP's shipped testing helpers to check custom camera models, projection Jacobians, and parameter retractions.
---

# Camera-model testing helpers

Check a new camera model against the [camera interface](core.md) with simulated points and a pinhole camera. Compare each predicted pixel derivative with the change measured after a small numerical perturbation.

<details class="field-guide" markdown="1">
<summary>Why can a round trip pass with the wrong calibration?</summary>

Change a lens parameter and compare the projected pixels with the original measured corners. Projecting and unprojecting with the same changed model can recover the starting ray even when the predicted pixels miss the measurements.

<div data-field="lens"></div>

</details>

A passing derivative check applies to the sampled inputs. To assess lens accuracy, compare predictions with independent measurements from the physical camera.

::: ds_msp.testing
