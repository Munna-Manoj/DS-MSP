---
name: ds-msp-learn
description: Teach camera calibration with DS-MSP inside the assistant, step by step - lens models, projection and rays, board photos, rig poses, reading a verdict - with small runnable experiments and the learner's own photos. Use when the user wants to learn or understand calibration, not only get a result.
---

# Learn camera calibration with DS-MSP

## Inputs from the user

- What they want to understand, and what they already know (ask; adapt the depth).
- Optional: their own board photos, or a result folder they already have.
- `ds-msp` installed (the `ds-msp-install` skill).

## How to teach

- One idea per step: say it in two or three plain sentences, run a small experiment that shows
  it, then ask one question that checks it. Wait for the answer before moving on.
- Use real numbers from runs in this session. Never invent an output; if a step needs data the
  user does not have, say so and offer the next step that does not.
- Name the unit of every number (px, degrees, the unit of `square_size`).
- Link the published lesson for each topic, for reading later.

## Path

1. **What a lens model is.** A model maps a 3D direction to a pixel and back. Show it with no
   data: build two models and project the same rays at 0, 30, 60 and 90 degrees from the axis.

   ```python
   import numpy as np
   from ds_msp.models import KannalaBrandtModel, RadTanModel
   kb = KannalaBrandtModel.from_params(np.array([800, 800, 960, 540, 0.0, 0.0, 0.0, 0.0]))
   rt = RadTanModel.from_params(np.array([800, 800, 960, 540, 0.0, 0.0, 0.0, 0.0, 0.0]))
   th = np.radians([0, 30, 60, 89])
   rays = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], 1)
   for m in (kb, rt):
       px, ok = m.project(rays)
       print(type(m).__name__, np.round(px[:, 0] - 960, 1), ok)
   ```

   Point out that the pinhole-type model runs away near 90 degrees and the fisheye model does not.
   Use `lookup` topic `models` (or `lookup` topic `api`) for exact signatures if a call fails.
   Lesson: https://munna-manoj.github.io/DS-MSP/learn/01_fisheye_and_camera_models/
2. **Rays back from pixels.** `unproject` gives unit rays; show that projecting them again
   returns the same pixels (the round trip) and where `ok` turns false.
   Lesson: https://munna-manoj.github.io/DS-MSP/learn/validity-masks/
3. **What the board photos give.** Run `inspect_photos` on the user's folder: cameras, photos,
   frames shared, the squares read from the markers. Explain why the square size must be
   measured (it sets the scale of every length) and why tilted views near the image corners
   matter (they fix the distortion).
4. **Calibrate.** Run `calibrate_rig` (or the `ds-msp-calibrate-camera` skill for one camera),
   follow it with `job_status`, and read the result with `read_result`. Explain the median and
   95% pixel error: how well the model fits the photos it was fitted to, not physical accuracy.
5. **Camera poses.** In `read_result`, each camera's `xyz` is its centre in the reference
   camera's frame, `turn_deg` its rotation, and `sigma_pos` / `sigma_rot_deg` the 1-sigma from
   this capture. Ask: which camera is least certain, and why (fewest shared frames?).
   Lesson: https://munna-manoj.github.io/DS-MSP/rig/tutorial/05-read-report/
6. **The verdict.** PROCEED, PROCEED WITH CAUTION or DO NOT USE comes from the worst reason;
   each reason names its fix. Walk through one reason with `lookup` topic `reasons`.
   Lesson: https://munna-manoj.github.io/DS-MSP/rig/reference/decision/
7. **Use the result.** Load a camera in Python (`ds_msp.rig.load_camera`), convert the lens to
   another model (`convert_lens`), or export a mesh or LUT (`export`).

## No photos of their own

Explain steps 1, 2 and 6 without data. For a real rig, the tutorial uses MC-Calib's Blender
Scenario_2 (rendered photos with true poses to compare against):
https://munna-manoj.github.io/DS-MSP/rig/tutorial/01-install-and-data/ - the user downloads it.

## Check success

The user can say, in their own words, what the model, the square size, the pixel error and the
verdict each tell them, and has run at least one calibration or experiment themselves.
