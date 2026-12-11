---
description: "Install DS-MSP in a Python environment, check the import, and choose optional calibration or Studio features."
---

# Install DS-MSP

Install DS-MSP once, then choose the browser interface or the Python library. Studio lets you calibrate without writing a program; Python is still required to run the application on your computer.

You need Python 3.10 or later. If Python is not installed, start with the [official Python download and installation guidance](https://www.python.org/downloads/). The library's [compatibility page](../COMPATIBILITY.md) lists supported dependency versions.

## Create an environment

Open a terminal and run the commands for your operating system in a folder you can write to. The environment keeps DS-MSP’s packages separate from other Python software on your computer. Use the same terminal for the remaining steps.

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

Using `python -m pip` installs into the same interpreter that will run your examples.

## Check the installation

<div class="termy">

```console
$ python -c "from ds_msp.models import DoubleSphereModel; print(DoubleSphereModel.name)"
ds
```

</div>

If you see `ModuleNotFoundError`, activate the environment again and repeat the installation command. If installation fails on a dependency, check [compatibility](../COMPATIBILITY.md) before changing package versions.

## Open Studio for camera calibration

For calibration in your browser, install the Studio package below. Other optional packages serve different workflows:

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
