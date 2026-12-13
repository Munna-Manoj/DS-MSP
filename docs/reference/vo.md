---
description: "Look up monocular trajectory estimation, similarity alignment, and absolute and relative trajectory-error metrics."
---

<span id="ds_mspvo"></span>

# Camera-trajectory API

Supply feature tracks to recover camera positions and orientations over time. Each track uses one landmark ID for all observations of the same scene point.

<details class="field-guide" markdown="1">
<summary>Where do pose and track IDs enter the trajectory?</summary>

Scrub the reference trajectory. The displayed matches are independent pairs with the first frame. A tracking system must maintain consistent landmark IDs across multiple frames.

<div data-field="motion"></div>

</details>

Detect and match features before calling the trajectory estimator. The [trajectory example](../learn/visual_odometry.md) shows how to prepare tracks and explains why a single camera leaves scale unknown.

| Operation | What it does |
|---|---|
| Similarity alignment (Sim(3)) | Fits a common rotation, translation and scale to align the estimate with a reference trajectory. |
| Absolute trajectory error (ATE) | Reports the root mean square distance between corresponding camera centres after similarity alignment by default. |
| Relative pose error (RPE) | Compares motions over a fixed number of frames. Use camera-to-world poses at a common scale. The result gives translation error in the pose units and rotation error in degrees. |

::: ds_msp.vo
