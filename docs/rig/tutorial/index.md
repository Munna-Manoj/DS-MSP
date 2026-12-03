# Rig calibration tutorial

Calibrate a rig of cameras from board photos, get one clear answer (**use it** or **do not**), and know what to capture when the answer is no.

You need Python and about 30 minutes. The outputs shown come from running these commands on the Scenario_2 data.

## What you will do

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

## The one decision

Every run ends in one of three answers at the top of the report. The exit code carries it, so scripts and CI can act on it.

| Decision | Exit code | Meaning |
|----------|-----------|---------|
| `PROCEED` | 0 | Use the result. |
| `PROCEED WITH CAUTION` | 2 | Usable, but something is weaker than your limit. |
| `DO NOT USE` | 3 | A camera or link is undetermined, or a check failed. |

Exit code 1 means an error (bad config, missing images), not a verdict.

## Recap

* One run gives one decision, with a numbered list of what to fix.
* The tutorial uses a public synthetic 5-camera rig, so results can be checked against the truth.
* Each page ends in a number you can reproduce.

## Next

[Install and data](01-install-and-data.md)
