---
description: "Look up multi-camera rig calibration interfaces and the pipeline components that combine camera observations."
---

<span id="ds_msprig"></span>

# Rig-calibration API

Use shared board observations to estimate lens parameters and the positions and orientations of cameras mounted together. A camera needs a chain of shared observations back to the reference camera for its relative pose to be determined.

<details class="field-guide" markdown="1">
<summary>Which cameras constrain the pose of camera 4?</summary>

Trace the path from camera 4 to camera 0. Remove the last shared observations. A saved matrix for the disconnected camera may be a placeholder.

<div data-field="links"></div>

</details>

The low-level solver returns the fitted rig state. Use the configuration workflow in the [terminal walkthrough](../rig/tutorial/index.md) for acceptance checks and saved reports. Check the [direction of each transform](../rig/reference/pose-convention.md) before applying a pose.

::: ds_msp.rig
