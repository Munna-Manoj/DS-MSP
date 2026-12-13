---
description: "Look up observation containers, correspondences, and dataset abstractions used by calibration and rig services."
---

<span id="ds_mspdata"></span>

# Calibration observations and datasets

Group measurements by camera and frame. Each detected pixel needs a matching point on the board, even when the camera sees only part of the board.

<details class="field-guide" markdown="1">
<summary>What belongs in a single observation record?</summary>

Select a tag and switch frame pairs. Frame, camera, tag and local corner identify the sample. Keep all four identities aligned when filtering.

<div data-field="grid"></div>

</details>

Use the visibility mask to select matching rows in both arrays. If your points and pixels are already in separate lists, see [calibration in Python](../how-to/calibrate_any_model.md).

::: ds_msp.data
