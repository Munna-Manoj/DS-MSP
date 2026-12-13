---
description: "Follow a rig calibration from installation and board images through reports, independent validation, and camera export."
---

# Rig calibration tutorial

A camera rig holds several cameras in fixed positions relative to each other. Use the synthetic five-camera rig from MC-Calib to estimate each lens and camera pose, check the result and export the calibration.

<details class="field-guide" markdown="1">
<summary>Preview the five-camera result</summary>

Each line joins two cameras that saw the board at the same time. Its number counts those shared frames. Trace the route between the two outermost cameras to see how the solver can relate them without a direct view of the same board.

<div data-field="links"></div>

</details>

![Camera poses of the sample rig, shown in Studio's 3D view](../../assets/studio/guide/rig/12-rig-3d.webp){ .shot }

Start with [installation and data setup](01-install-and-data.md). Allow about 30 minutes to follow the steps, plus time to download the images and run the solver. For a browser workflow, follow the [Studio rig guide](../../studio-tutorial/04-rig.md).

```mermaid
flowchart LR
    A[Photos of a board] --> B[Calibrate]
    B --> C{Decision}
    C -->|PROCEED| E[Validate]
    C -->|CAUTION / DO NOT USE| D[Capture what the report asks]
    D --> B
    E --> F[Export]
```

| # | Page | You end with |
|---|------|--------------|
| 1 | [Install and data](01-install-and-data.md) | 5 cameras x 99 images and a config file |
| 2 | [One camera](02-one-camera.md) | lens parameters and a report for one camera |
| 3 | [Stereo pair](03-stereo-pair.md) | the position and orientation between two cameras |
| 4 | [Full rig](04-full-rig.md) | five camera poses and a decision to inspect |
| 5 | [Read the report](05-read-report.md) | the decision, the table, the pose convention |
| 6 | [Weak links](06-weak-links.md) | what to capture to fix a link |
| 7 | [Validate](07-validate.md) | a comparison with another set of observations |
| 8 | [Export](08-export.md) | cameras in Python, LDC meshes, Isaac Sim LUTs |

## Understand the rig-calibration decision { #the-decision }

Read the decision at the top of the report. Scripts can use the corresponding exit code.

| Decision | Exit code | Meaning |
|----------|-----------|---------|
| `PROCEED` | 0 | The enabled checks passed; read notes about checks not performed. |
| `PROCEED WITH CAUTION` | 2 | Review the reported weakness against your application’s needs. |
| `DO NOT USE` | 3 | A camera or link is undetermined, or a check failed. |

Exit code 1 means an error such as a missing input file or invalid configuration prevented a decision.

The recorded runs use Scenario_2. The scene provides known camera poses for comparison. The validation exercise splits one recording to demonstrate the procedure. Use a separately acquired recording to check whether your own rig has moved.

<span id="next"></span>

## Begin with installation and data

[Install and data](01-install-and-data.md)
