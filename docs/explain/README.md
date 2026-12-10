---
description: Understand camera-model choices, projection validity, and two-view geometry through focused explanations and measured comparisons.
---

# Understand the geometry

Read these explanations when you want to understand an assumption, a formula, or a surprising result. Choose the question closest to yours; for a continuous introduction, follow [the book](../learn/book.md).

## Why do two calibrations have different focal values?

Different camera models assign different meanings to their parameters. [Compare two models of the same lens](are_two_models_the_same_camera.md) using their projections, and learn what a sampled comparison can establish.

## Which camera model should I use?

[Choose a model for your lens and task](choosing_a_camera_model.md) by examining fit, coverage, parameter stability, and cost. The guide explains what to measure before interpreting a better or worse residual.

## Why is a projected point invalid?

[Projection validity and field of view](projection_validity_and_fov.md) separates the model's mathematical domain from image bounds and captured lens coverage. It also gives the Double Sphere forward and inverse conditions.

## How do two views recover motion?

[Two-view geometry on bearing vectors](two_view_geometry.md) develops the essential-matrix constraint, pose decomposition, and triangulation. Read it alongside the [runnable two-view lesson](../learn/08_two_view_geometry_on_rays.md).

## What can a failed model experiment teach us?

The [historical EUCM⁺, DS⁺, and KB comparison](case_study_eucmplus_dsplus_kb.md) shows how measurements changed a model-design decision. EUCM⁺ and DS⁺ were removed; this is a case study, not a guide to currently supported model classes.

## Put an explanation into practice

Use the [task guides](../how-to/README.md) when you have inputs ready and want to produce a result. Use the [Python reference](../reference/index.md) for parameter definitions and return values.
