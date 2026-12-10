---
description: "Look up monocular trajectory estimation, similarity alignment, and absolute and relative trajectory-error metrics."
---

<span id="ds_mspvo"></span>

# Camera-trajectory API

Estimate a moving camera’s trajectory from supplied feature tracks using `ds_msp.vo`. A track assigns the same landmark ID to observations of one scene point across frames.

This API does not detect or match image features for you. Follow [the trajectory example](../learn/visual_odometry.md) for inputs and scale limits. Sim(3) alignment adjusts rotation, translation, and scale; ATE measures camera-position error, while RPE measures relative-motion error.

::: ds_msp.vo
