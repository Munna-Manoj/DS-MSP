---
description: "Look up Isaac Sim camera-LUT export interfaces for calibrated DS-MSP camera models."
---

# Isaac Sim LUT export

Export a calibrated camera as a lens lookup table (LUT) for Isaac Sim. Apply the saved bundle to a simulated camera and verify the resulting camera settings.

<details class="field-guide" markdown="1">
<summary>Check a lookup direction at the sensor boundary</summary>

Compare the five sampled directions with the missing region in the example image. Mark directions outside the captured field as invalid or mask them before use.

<div data-field="mask"></div>

</details>

See [export a calibrated camera to Isaac Sim](../how-to/export_isaac_sim_lut.md) for input preparation and a complete example.

::: ds_msp.isaac_sim
    options:
      members:
        - export_lut
        - load_calibration
        - model_from_params
        - IsaacProjectionAdapter
        - IsaacLutBundle

::: ds_msp.isaac_sim.usd
    options:
      members:
        - apply_lut_manifest
        - verify_lut_camera
