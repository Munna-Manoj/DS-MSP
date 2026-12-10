---
description: "Install DS-MSP in a Python environment, check the import, and choose optional calibration or Studio features."
---

# Install DS-MSP

Create an isolated Python environment and check that you can import a camera model. The first lessons use only the core package and synthetic points.

You need Python 3.10 or later. The library's [compatibility page](../COMPATIBILITY.md) lists supported dependency versions.

## Create an environment

Run these commands in a folder where you want to keep your tutorial programs.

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

## Add features when you need them

The first steps do not need any extras. Install an extra when you reach the corresponding tutorial:

| Extra | Use it for |
|---|---|
| `ds-msp[calib]` | Calibration lessons that use the optional AprilGrid detector |
| `ds-msp[ui]` | The local browser-based Studio |
| `ds-msp[docs]` | Building this documentation from a source checkout |

For example, to follow the Studio walkthroughs:

<div class="termy">

```console
$ python -m pip install "ds-msp[ui]"
```

</div>

## Next

[First steps](first-steps.md): create a camera model and project three points.
