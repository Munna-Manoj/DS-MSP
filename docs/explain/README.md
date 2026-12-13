---
description: Understand camera-model choices, projection validity, and two-view geometry through focused explanations and measured comparisons.
---

# Understand the geometry

A camera maps each visible direction to a pixel. To follow one pixel from a photograph to a reconstructed point, start with [the book](../learn/book.md).

## Why do two calibrations have different focal values?

Different camera models assign different meanings to their parameters. [Compare two models of the same lens](are_two_models_the_same_camera.md) using their projections, and learn what a sampled comparison can establish.

## Which camera model should I use?

A tracking system may need accurate directions only near the center, while a panorama also depends on the rim. [Choose a model for the part of the image you use](choosing_a_camera_model.md) and compare accuracy, stability and cost there.

## Why is a projected point invalid?

A lens equation may return a pixel outside the photograph. [Projection validity and field of view](projection_validity_and_fov.md) explains how to distinguish a direction the model rejects from a valid direction that falls outside the sensor.

## How do two views recover motion?

A matching pair of pixels gives two viewing directions. The [two-view derivation](two_view_geometry.md) shows how several matches constrain the camera motion and how to estimate a point from two rays. Follow the [runnable two-view lesson](../learn/08_two_view_geometry_on_rays.md) to see the calculation on photographs.

<details class="field-guide" markdown="1">
<summary>How much can a small measurement error move a 3D point?</summary>

Start with one pair of matched pixels. Increase the simulated pixel noise while keeping the cameras fixed. Reset it, then vary the uncertainty in the camera positions. Compare how far the reconstructed points spread in each experiment.

<div data-field="noise"></div>

[Pair, calibration and data credit](../learn/stereo_depth.md#test-a-real-stereo-pair)

</details>

## What can a failed model experiment teach us?

[Compare two retired camera models](case_study_eucmplus_dsplus_kb.md) to see why adding a parameter can improve the fit on one capture yet make a calibration harder to interpret.

## Put an explanation into practice

Use the [task guides](../how-to/README.md) when you have inputs ready and want to produce a result. Use the [Python reference](../reference/index.md) for parameter definitions and return values.
