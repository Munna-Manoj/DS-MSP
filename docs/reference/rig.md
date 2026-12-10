---
description: "Look up multi-camera rig calibration interfaces and the pipeline components that combine camera observations."
---

<span id="ds_msprig"></span>

# Rig-calibration API

Estimate lens parameters and relative camera poses from shared board observations with `ds_msp.rig`. Use this reference when integrating rig calibration into Python.

The [terminal walkthrough](../rig/tutorial/index.md) handles image preparation and reporting. The low-level `calibrate_rig` function returns an optimization state; use the config-driven pipeline when you need acceptance gates and persisted reports. Check [pose directions](../rig/reference/pose-convention.md) before consuming its matrices.

::: ds_msp.rig
