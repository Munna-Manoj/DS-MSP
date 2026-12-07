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
0.29.0
$ ds-msp-calibrate-rig --help | head -2
usage: ds-msp-calibrate-rig [-h] [--config CONFIG] [--init-config PATH]
                            [--init-intrinsics PATH]
```

The package installs five commands: `ds-msp` (subcommands `convert export ldc lut studio`),
`ds-msp-calibrate-rig`, `ds-msp-calibrate`, `ds-msp-ldc`, `ds-msp-lut`.

## Check the version has the verdict

The PyPI release 0.29.0 does not have the verdict (PROCEED / PROCEED WITH CAUTION / DO NOT
USE), `--evaluate`, the `validate_config` key or the `length_unit` key. Those are on the
`main` branch after 0.29.0. Check:

```console
$ ds-msp-calibrate-rig --help | grep -c evaluate
```

`0` means the release is too old for the rig, stereo and troubleshooting skills. Install `main`:

```console
$ pip install "ds-msp[ui] @ git+https://github.com/Munna-Manoj/DS-MSP.git@main"
$ ds-msp-calibrate-rig --help | grep -c evaluate
2
```

Measured on a clean Python 3.10 environment: PyPI 0.29.0 prints
`UserWarning: unknown config key 'length_unit' is ignored`, and `main` does not.

## Common errors

- `AprilGrid detection needs the 'aprilgrid' package`: run `pip install "ds-msp[calib]"`.
- `ds-msp studio` fails on import of `fastapi` or `uvicorn`: run `pip install "ds-msp[ui]"`.
- A command is "not found" after install: the virtual environment is not active, or its
  `bin` folder is not on `PATH`. `python -m ds_msp.cli` runs `ds-msp`; `python -m ds_msp.rig.cli`
  runs `ds-msp-calibrate-rig`; `python -m ds_msp.calib.cli` runs `ds-msp-calibrate`.
- Results differ between machines at the 4th decimal: OpenCV, NumPy or BLAS versions differ.
  The run manifest (`calibration_manifest.json`) records them.

## Next

Calibrate one camera: `skills/ds-msp-calibrate-camera/SKILL.md`.
