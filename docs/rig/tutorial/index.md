---
description: "Follow a rig calibration from installation and board images through reports, independent validation, and camera export."
---

# Rig calibration tutorial

Follow a terminal workflow from board photos to a calibrated camera rig: a group of cameras with fixed positions relative to one another. You will read the run’s decision, check a separate capture, and export the result.

![Camera poses of the sample rig, shown in Studio's 3D view](../../assets/studio/guide/rig/12-rig-3d.webp){ .shot }

Start with the [installation and data setup](01-install-and-data.md). Allow about 30 minutes for the walkthrough, plus data download and computation; the time depends on your computer. The transcripts are recorded runs on the synthetic Scenario_2 data, not values your own capture must reproduce. To click through the same job in the browser, follow the [Studio rig guide](../../studio-tutorial/04-rig.md).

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

The top of every report holds one of three decisions. The exit code carries it, so scripts and CI can act on it.

| Decision | Exit code | Meaning |
|----------|-----------|---------|
| `PROCEED` | 0 | The enabled checks passed; read notes about checks not performed. |
| `PROCEED WITH CAUTION` | 2 | Review the reported weakness against your application’s needs. |
| `DO NOT USE` | 3 | A camera or link is undetermined, or a check failed. |

Exit code 1 means an error (bad config, missing images), not a verdict.

The data is a public synthetic 5-camera rig, so every result can be compared with the truth.

<span id="next"></span>

## Begin with installation and data

[Install and data](01-install-and-data.md)
