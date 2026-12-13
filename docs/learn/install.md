---
description: "Install DS-MSP in a Python environment, check the import, and choose optional calibration or Studio features."
---

# Install DS-MSP

DS-MSP runs on Python 3.10 or later. Install the camera library first, then add Studio if you want to calibrate in a browser.

If Python is not installed, start with the [official Python download and installation guidance](https://www.python.org/downloads/). The library's [compatibility page](../COMPATIBILITY.md) lists supported dependency versions.

## Create an environment

Open a terminal in a folder you can write to. Choose your operating system below. The first command creates a separate Python environment for DS-MSP. The next activates it so that the installation goes into that environment.

=== "macOS / Linux"

    <div class="termy">

    ```console
    $ python3 -m venv .venv
    $ source .venv/bin/activate
    $ python -m pip install ds-msp
    ```

    </div>

=== "Windows PowerShell"

    <div class="termy">

    ```console
    $ py -m venv .venv
    $ .venv\Scripts\Activate.ps1
    $ python -m pip install ds-msp
    ```

    </div>

Keep this terminal open for the installation check. Using the same Python interpreter for installation and execution helps avoid missing-package errors.

## Check the installation

Run the following check in the active environment. A successful import prints the short name of the Double Sphere camera model.

<div class="termy">

```console
$ python -c "from ds_msp.models import DoubleSphereModel; print(DoubleSphereModel.name)"
ds
```

</div>

If you see `ModuleNotFoundError`, activate the environment again and repeat the installation command. If installation fails on a dependency, check [compatibility](../COMPATIBILITY.md) before changing package versions.

## Open Studio for camera calibration

If you plan to calibrate in a browser, choose the Studio installation. The Python examples and command-line tools have different requirements.

| Extra | Use it for |
|---|---|
| `ds-msp[calib]` | Calibration lessons that use the optional AprilGrid detector |
| `ds-msp[ui]` | The local browser-based Studio |
| `ds-msp[docs]` | Building this documentation from a source checkout |

Install Studio in the active environment:

<div class="termy">

```console
$ python -m pip install "ds-msp[ui]"
```

</div>

## Choose your next step

- [Start Studio](../studio-tutorial/index.md) to calibrate using browser controls.
- [Run your first Python example](first-steps.md) to use the library in code.
- [Follow the concept lessons](book.md) to study camera geometry.

Keep the environment active. In a new terminal session, repeat the activation command for your operating system before starting DS-MSP.
