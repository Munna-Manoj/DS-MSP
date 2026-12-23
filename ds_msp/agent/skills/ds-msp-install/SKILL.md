---
name: ds-msp-install
description: Install DS-MSP (pip package ds-msp) and choose the right extra. Use when the user wants to set up DS-MSP, a command such as ds-msp-calibrate-rig is not found, or a feature (AprilGrid boards, Studio) reports a missing package.
---

# Install DS-MSP

## Inputs from the user

- Python 3.10 or newer (tested 3.10 to 3.12).
- What they will do: library and conversion only, AprilGrid boards, or the browser interface (Studio).

## Choose the install

| Need | Command |
|---|---|
| Models, conversion, exports, rig and single-camera calibration with ChArUco or checkerboard | `pip install ds-msp` |
| AprilGrid boards (adds the `aprilgrid` detector) | `pip install "ds-msp[calib]"` |
| Studio, the browser interface (adds FastAPI and Uvicorn; the interface itself ships in the wheel, no Node.js) | `pip install "ds-msp[ui]"` |

Extras combine: `pip install "ds-msp[calib,ui]"`. Use a virtual environment.
The core install pulls numpy, scipy, pyyaml and `opencv-python>=4.7,<5.1`.
Do not install `opencv-python-headless` next to `opencv-python`.

## Check success

```console
$ python -c "import ds_msp; print(ds_msp.__version__)"
0.30.0
$ ds-msp-calibrate-rig --help | head -2
usage: ds-msp-calibrate-rig [-h] [--config CONFIG] [--init-config PATH]
                            [--init-intrinsics PATH]
```

The package installs five commands: `ds-msp` (subcommands `convert export ldc lut studio mcp agent`),
`ds-msp-calibrate-rig`, `ds-msp-calibrate`, `ds-msp-ldc`, `ds-msp-lut`.

## Connect a coding assistant

```console
$ ds-msp agent install all          # or one of: claude, codex, gemini
$ ds-msp agent status
```

This registers the `ds-msp` MCP server, started with the full path of this Python, so it works
without an active virtual environment, and installs the skills of this release: Claude Code
gets a local plugin, Codex and Gemini CLI read the skills from `~/.agents/skills`. When the
assistant's command is not on `PATH`, the files are still written and the commands to run are
printed. `--dry-run` shows the commands without running them. After upgrading DS-MSP run
`ds-msp agent install all` again. `ds-msp agent uninstall <target>` removes only what install
wrote.

## Check the version has the verdict

The verdict (PROCEED / PROCEED WITH CAUTION / DO NOT USE), `--evaluate`, the `validate_config`
key and the `length_unit` key need release 0.30.0 or later. Check:

```console
$ ds-msp-calibrate-rig --help | grep -c evaluate
2
```

`0` means an older release; upgrade with `pip install -U "ds-msp[ui]"`.

## Common errors

- `AprilGrid detection needs the 'aprilgrid' package`: run `pip install "ds-msp[calib]"`.
- `ds-msp studio` fails on import of `fastapi` or `uvicorn`: run `pip install "ds-msp[ui]"`.
- A command is "not found" after install: the virtual environment is not active, or its
  `bin` folder is not on `PATH`. `python -m ds_msp.cli` runs `ds-msp`; `python -m ds_msp.rig.cli`
  runs `ds-msp-calibrate-rig`; `python -m ds_msp.calib.cli` runs `ds-msp-calibrate`.
- Results differ between machines at the 4th decimal: OpenCV, NumPy or BLAS versions differ.
  The run manifest (`calibration_manifest.json`) records them.

## Next

Calibrate one camera: the `ds-msp-calibrate-camera` skill.
