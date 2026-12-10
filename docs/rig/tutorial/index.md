---
description: "Follow a rig calibration from installation and board images through reports, independent validation, and camera export."
---

# Rig calibration tutorial

Calibrate a rig of cameras from board photos. Each run ends in one decision, use the result or do not, and the report says what to capture when the answer is no.

![Camera poses of the sample rig, shown in Studio's 3D view](../../assets/studio/guide/rig/12-rig-3d.webp){ .shot }

You need Python and about 30 minutes. The outputs shown were produced by running these commands on the Scenario_2 data. To click through the same job in the browser, follow the [Studio rig guide](../../studio-tutorial/04-rig.md).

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
| 2 | [One camera](02-one-camera.md) | one lens, 0.045 px median error |
| 3 | [Stereo pair](03-stereo-pair.md) | a baseline of 1.0051 vs 1.005 true |
| 4 | [Full rig](04-full-rig.md) | 5 poses, exit code 0 |
| 5 | [Read the report](05-read-report.md) | the decision, the table, the pose convention |
| 6 | [Weak links](06-weak-links.md) | what to capture to fix a link |
| 7 | [Validate](07-validate.md) | a second capture that agrees |
| 8 | [Export](08-export.md) | cameras in Python, LDC meshes, Isaac Sim LUTs |

## The decision

The top of every report holds one of three decisions. The exit code carries it, so scripts and CI can act on it.

| Decision | Exit code | Meaning |
|----------|-----------|---------|
| `PROCEED` | 0 | Use the result. |
| `PROCEED WITH CAUTION` | 2 | Usable, but something is weaker than your limit. |
| `DO NOT USE` | 3 | A camera or link is undetermined, or a check failed. |

Exit code 1 means an error (bad config, missing images), not a verdict.

The data is a public synthetic 5-camera rig, so every result can be compared with the truth.

## Next

[Install and data](01-install-and-data.md)
