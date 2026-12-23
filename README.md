# DS-MSP: camera calibration for any lens, from one camera to multi-camera rigs

DS-MSP calibrates standard and fisheye cameras, stereo pairs and multi-camera rigs from photos of a calibration board, then tells you whether the result is safe to use. Use it in your browser, from the command line, from Python, or through a coding assistant.

<p align="center">
  <a href="https://munna-manoj.github.io/DS-MSP/studio/"><img src="https://img.shields.io/badge/Try_the_3D_lens_tool-4ed7c0?style=for-the-badge" alt="Try the 3D lens tool"></a>
  <a href="#install"><img src="https://img.shields.io/badge/Install-6e8bff?style=for-the-badge" alt="Install"></a>
  <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/"><img src="https://img.shields.io/badge/Guides-b48cff?style=for-the-badge" alt="Guides"></a>
  <a href="https://munna-manoj.github.io/DS-MSP/how-to/use_with_coding_assistants/"><img src="https://img.shields.io/badge/Use_with_a_coding_assistant-f5b14c?style=for-the-badge" alt="Use with a coding assistant"></a>
</p>

<a href="https://munna-manoj.github.io/DS-MSP/studio/"><picture><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/hero-light.webp"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/hero-dark.webp" alt="Five fisheye photos of a calibration board curl into domes and take their places in a 3D rig. The verdict reads PROCEED. One camera is then knocked by 2 degrees and the verdict changes to DO NOT USE." width="100%"></picture></a>

<sub>Simulated cameras, real calibrator output. <a href="https://github.com/Munna-Manoj/DS-MSP/blob/main/tools/readme_hero/build.sh">Rebuild it yourself</a>.</sub>

[![PyPI](https://img.shields.io/pypi/v/ds-msp)](https://pypi.org/project/ds-msp/)
[![CI](https://github.com/Munna-Manoj/DS-MSP/actions/workflows/ci.yml/badge.svg)](https://github.com/Munna-Manoj/DS-MSP/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://pypi.org/project/ds-msp/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Munna-Manoj/DS-MSP/blob/main/LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-NumPy%20%C2%B7%20OpenCV%20%C2%B7%20SciPy%20%C2%B7%20PyYAML-4ed7c0)](https://github.com/Munna-Manoj/DS-MSP/blob/main/pyproject.toml)

## Install

```bash
pip install "ds-msp[ui]"
ds-msp studio
```

Studio opens in your browser and runs on your own computer. To calibrate with an AprilGrid board, also run `pip install "ds-msp[calib]"`.

> [!TIP]
> Let Claude Code, Codex or Gemini CLI run DS-MSP for you: `ds-msp agent install all`. See [Use DS-MSP from a coding assistant](https://munna-manoj.github.io/DS-MSP/how-to/use_with_coding_assistants/).

## What DS-MSP does for you

<table>
  <tr>
    <td colspan="2" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/02-one-camera/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-calibrate.webp" alt="Calibrate any lens from board photos. A photo from MC-Calib's public stereo fisheye set with the 16 corners DS-MSP found and rings every 15 degrees off the lens axis as measured, and the lens picture the run writes. Median fit 0.22 px over both cameras; the lens covers 140 degrees across the image. Lens models: Kannala-Brandt, Double Sphere, EUCM, UCM and RadTan." width="100%"></a><br>
      <b>Calibrate any lens from board photos</b><br>
      Kannala-Brandt · Double Sphere · EUCM · UCM · RadTan<br><a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/02-one-camera/">One camera</a> · <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/03-stereo/">Stereo</a> · <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/04-rig/">Rig</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio/#/convert"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-convert.webp" alt="Change lens model, no photos. The 190-degree Kannala-Brandt sample lens picture from the Studio convert page, converted to Double Sphere (0.071 px RMS), EUCM (0.088 px), UCM (0.23 px) and RadTan over the central 130 degrees (0.71 px)." width="100%"></a><br>
      <b>Change lens model, no photos</b><br><a href="https://munna-manoj.github.io/DS-MSP/studio/#/convert">Try it in the browser</a> · <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/08-convert/">Convert a lens</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/04-rig/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-rig.webp" alt="25 cameras, 4 lens models, one run. A rendered 25-camera rig calibrated in one run, each camera with its own lens model: Kannala-Brandt, EUCM, UCM or RadTan." width="100%"></a><br>
      <b>25 cameras, 4 lens models, one run</b><br><a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/04-rig/">Rig</a> · <a href="https://munna-manoj.github.io/DS-MSP/rig/tutorial/01-install-and-data/#how-the-image-folders-are-read">How photo folders are read</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/rig/reference/decision/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-verdict.webp" alt="A verdict, in your camera names. PROCEED for the six-camera rig, with each camera's pose uncertainty; DO NOT USE when two camera folders were swapped in a second capture." width="100%"></a><br>
      <b>A verdict, in your camera names</b><br><a href="https://munna-manoj.github.io/DS-MSP/rig/reference/decision/">How it decides</a> · <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/04-rig/">Check against a second capture</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/how-to/use_with_coding_assistants/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-assistant.webp" alt="Ask your coding assistant. Claude Code calibrated six cameras on request and answered PROCEED, naming bar_6 as the weakest camera." width="100%"></a><br>
      <b>Ask your coding assistant</b><br><a href="https://munna-manoj.github.io/DS-MSP/how-to/use_with_coding_assistants/">Guide and worked example</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/06-export-ldc-lut/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-hardware.webp" alt="Take it to hardware. A fisheye test room and the same room after the TI LDC correction DS-MSP exported." width="100%"></a><br>
      <b>Take it to hardware</b><br><a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/06-export-ldc-lut/">Export LDC and LUT</a> · <a href="https://munna-manoj.github.io/DS-MSP/how-to/read_write_kalibr/">Kalibr</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/reference/python-recipes/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/feature-python.webp" alt="Your own 2D and 3D code. Project, unproject and analytic derivatives with DS-MSP; the converted lens gives the same pixel in cv2.fisheye." width="100%"></a><br>
      <b>Your own 2D and 3D code</b><br><a href="https://munna-manoj.github.io/DS-MSP/reference/python-recipes/">Python recipes</a> · <a href="#use-the-camera-models-in-your-own-code">Example below</a>
    </td>
  </tr>
</table>

## Why trust the result?

<img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/evidence.webp" alt="0.15 degrees and 1.6 mm agreement with MC-Calib on 7 real rigs; 97% of split-half differences inside 2 sigma on 8 real datasets; +0.52% worst gap converting a lens against recalibrating; 0.051 px median TI LDC mesh error over 184 cameras" width="100%">

<details>
<summary>The numbers and where they come from</summary>

| | |
|---|---|
| **A verdict** | Every rig calibration ends in PROCEED, PROCEED WITH CAUTION or DO NOT USE, and names the cameras, frames and image regions to fix. [How it decides](https://munna-manoj.github.io/DS-MSP/rig/reference/decision/) |
| **Within 0.15° and 1.6 mm of MC-Calib** | On seven real MC-Calib rigs, DS-MSP's camera poses agree with MC-Calib's to within 0.15° and 1.6 mm per camera pair. [Evidence](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/RIG_REAL_DATA_EVALUATION.md) |
| **97% within 2σ** | Each camera pair gets error bars. On 8 real datasets, 97% of split-half differences fell within 2σ, where 95% is expected. They cover random error only. [Evidence](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/RIG_REAL_DATA_EVALUATION.md) |
| **+0.52% at worst** | Converting to another fisheye model stayed within 1% of recalibrating in all 174 fair runs on 4 real cameras. [Evidence](https://munna-manoj.github.io/DS-MSP/how-to/convert_with_lensinfo/#how-close-is-it) |
| **0.051 px median** | TI LDC mesh error over 184 cameras, 150 of them rendered. The worst was 3.10 px, at the edge of a standard lens. [Evidence](https://munna-manoj.github.io/DS-MSP/how-to/export_ldc_mesh/) |

</details>

## Use the camera models in your own code

The lens models behind the calibration are a Python library. Project points, unproject pixels to rays, get analytic derivatives for your own optimiser, and convert a lens into a model OpenCV reads, without photos.

```python
import cv2
import numpy as np
from ds_msp import convert
from ds_msp.models import DoubleSphereModel, KannalaBrandtModel

ds = DoubleSphereModel.sample()
P = np.array([[1.0, 0.2, 0.5]])                   # a 3D point, 64° off the optical axis
pixels, valid = ds.project(P)                     # 3D point to pixel
rays, valid = ds.unproject(pixels)                # pixel back to a viewing ray
pixels, J_point, J_params, valid = ds.project_jacobian(P)   # analytic derivatives

kb, report = convert(ds, KannalaBrandtModel, width=1920, height=1080)   # no photos needed
cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), kb.K, kb.distortion)
```

The last line gives the same pixel as `kb.project(P)`: the Kannala-Brandt and RadTan models use OpenCV's own distortion conventions, so `K` and `distortion` go straight into `cv2.fisheye` and `cv2.projectPoints`. The library also has PnP (`solve_pnp_ransac`), triangulation (`triangulate_rays`), relative pose and undistortion. [Python recipes](https://munna-manoj.github.io/DS-MSP/reference/python-recipes/)

**Works with** [Kalibr](https://munna-manoj.github.io/DS-MSP/how-to/read_write_kalibr/) camchains, MC-Calib configs and results, OpenCV's fisheye and pinhole models, [TI Jacinto LDC](https://munna-manoj.github.io/DS-MSP/how-to/export_ldc_mesh/) and [Isaac Sim](https://munna-manoj.github.io/DS-MSP/how-to/export_isaac_sim_lut/).

## Docs

| | |
|---|---|
| [Studio guides](https://munna-manoj.github.io/DS-MSP/studio-tutorial/) | Click by click, each with the command line |
| [Rig tutorial](https://munna-manoj.github.io/DS-MSP/rig/tutorial/) | Calibrate, read and validate a rig from the command line |
| [Coding assistants](https://munna-manoj.github.io/DS-MSP/how-to/use_with_coding_assistants/) | Connect Claude Code, Codex or Gemini CLI, with a worked example |
| [How-to](https://munna-manoj.github.io/DS-MSP/how-to/) | Undistort, convert, solve PnP, export |
| [Choosing a model](https://munna-manoj.github.io/DS-MSP/explain/choosing_a_camera_model/) | Which of the five to start with |
| [Learn](https://munna-manoj.github.io/DS-MSP/learn/) | A runnable course in wide-field-of-view geometry |
| [Python recipes](https://munna-manoj.github.io/DS-MSP/reference/python-recipes/) · [Reference](https://munna-manoj.github.io/DS-MSP/reference/) | The API |

Coding assistants can also read [AGENTS.md](https://github.com/Munna-Manoj/DS-MSP/blob/main/AGENTS.md).

## Credits

DS-MSP stands on prior work, and credit stays prominent:

- **[Fisheye-Calib-Adapter](https://github.com/eowjd0512/fisheye-calib-adapter)**: Sangjun Lee, arXiv:2407.12405. The conversion design and model set follow it.
- **[MC-Calib](https://github.com/rameau-fr/MC-Calib)**: Rameau, Park, Bailo, Kweon, CVIU 2022. The rig pipeline follows MC-Calib's design (config schema, result format, workflow); files interoperate both ways. Full credit to the MC-Calib authors.
- **Double Sphere**: Usenko, Demmel, Cremers, 3DV 2018 (arXiv:1807.08957; basalt-headers).
- **Kannala-Brandt** (2006), **RadTan / Brown-Conrady** (1966), **EUCM** (Khomutenko et al. 2016), **UCM** (Geyer & Daniilidis / Mei & Rives).
- **Kalibr** (Furgale et al.), **dscamera**, and **Muhammadjon Boboev** (the original Python DS calibration this project grew from).
- **[Termynal](https://github.com/fastapi/typer)**: Ines Montani, MIT. Powers the animated terminal blocks in the docs; vendored from Typer, whose docs also inspired this site's style.

## License

MIT, see [LICENSING.md](https://github.com/Munna-Manoj/DS-MSP/blob/main/LICENSING.md). Please cite via [CITATION.cff](https://github.com/Munna-Manoj/DS-MSP/blob/main/CITATION.cff).
