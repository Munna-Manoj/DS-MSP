---
description: "Look up bearing-vector essential matrices, relative pose, RANSAC estimation, and triangulation functions."
---

<span id="ds_mspmvg"></span>

# Multi-view geometry API

Match the same scene point in two images. Use each camera’s calibration to turn its measured pixel into a unit viewing direction, then estimate the motion between cameras from many such pairs.

<details class="field-guide" markdown="1">
<summary>Which correspondence produces the selected 3D point?</summary>

Shift the right pixel. The gap between the two rays measures how closely they pass each other. The estimated range measures how far the recovered point lies from the camera.

<div data-field="match"></div>

[Pair, calibration and data credit](../learn/stereo_depth.md#test-a-real-stereo-pair)

</details>

Random sample consensus (RANSAC) finds matches consistent with a common motion. Triangulation then estimates a 3D point from each pair of rays. For a reconstruction in metres, supply a length such as the distance between the camera centres. The [two-view lesson](../learn/08_two_view_geometry_on_rays.md) explains the scale ambiguity.

::: ds_msp.mvg
