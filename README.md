# DS-MSP

Calibrate a fisheye camera, stereo pair or multi-camera rig, find out whether the result is safe to use, and take it to hardware.

[![PyPI](https://img.shields.io/pypi/v/ds-msp)](https://pypi.org/project/ds-msp/)
[![CI](https://github.com/Munna-Manoj/DS-MSP/actions/workflows/ci.yml/badge.svg)](https://github.com/Munna-Manoj/DS-MSP/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://pypi.org/project/ds-msp/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Munna-Manoj/DS-MSP/blob/main/LICENSE)
[![Live demo](https://img.shields.io/badge/%E2%96%B6%20lens%20lab-camera%20models%20%2B%20convert-6e8bff)](https://munna-manoj.github.io/DS-MSP/studio/)

<table>
  <tr>
    <td align="center" width="33%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/01-live/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/live.webp" alt="Lens types in the 3D tool, then a live capture in Studio with the board found and coverage growing" width="100%"></a><br>
      <b>Live</b><br>See the lens types in 3D, then calibrate from a live camera.
    </td>
    <td align="center" width="33%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/02-one-camera/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/one-camera.webp" alt="A one-camera result in Studio: verdict, corners on a photo, the camera in 3D" width="100%"></a><br>
      <b>One camera</b><br>A folder of photos in, the lens values and a verdict out.
    </td>
    <td align="center" width="33%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/03-stereo/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/stereo.webp" alt="A stereo pair result in Studio, then the pair in 3D" width="100%"></a><br>
      <b>Stereo</b><br>Two cameras, and where one sits from the other.
    </td>
  </tr>
  <tr>
    <td align="center" width="33%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/04-rig/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/rig.webp" alt="A rig result in Studio, the rig in 3D, then the check against a second capture passing and failing" width="100%"></a><br>
      <b>Rig</b><br>The rig in 3D, a verdict, and a check against a second capture.
    </td>
    <td align="center" width="33%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio/#/convert"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/convert.webp" alt="lens.png, the picture that carries one calibrated lens" width="100%"></a><br>
      <b>Convert</b><br>One picture holds the lens. Change the model without the photos.<br><a href="https://munna-manoj.github.io/DS-MSP/studio/#/convert">Try it</a> · <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/08-convert/">Guide</a>
    </td>
    <td align="center" width="33%" valign="top">
      <a href="https://munna-manoj.github.io/DS-MSP/studio-tutorial/06-export-ldc-lut/"><img src="https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/docs/assets/readme/export.webp" alt="The export page: TI LDC mesh marked usable, then the before and after previews" width="100%"></a><br>
      <b>Export</b><br>TI LDC meshes and Isaac Sim LUTs, with the error measured.
    </td>
  </tr>
</table>

Click a picture for its guide. Each guide has the Studio steps, then the command line, then a use case.

```bash
pip install "ds-msp[ui]"           # the library and DS-MSP Studio
ds-msp studio                      # local browser app: capture, calibrate, verdict, export, convert
pip install "ds-msp[calib]"        # optional: AprilGrid detector
```

Using an AI assistant? See [AGENTS.md](AGENTS.md)

## What you get

- **A verdict, not just an error.** Every rig calibration ends in PROCEED, PROCEED WITH CAUTION or DO NOT USE, and names the cameras, frames and image regions to fix.
- **Error bars on the rig.** Every camera pair gets a 1σ rotation (°) and position (mm). On 8 real datasets, 97% of split-half differences fell within 2σ (95% expected); random error only.
- **Change the lens model later, without the images.** A file of at most 1 KB, or a picture with QR codes (`--qr`) that survives screenshots, resizing and JPEG, converts to another model within 1% of recalibrating (all 174 fair runs on 4 real fisheyes, worst +0.52%).
- **From calibration to hardware, error measured.** TI Jacinto LDC meshes: median 0.051 px, worst 3.10 px, over 184 cameras (150 of them rendered). Isaac Sim lens LUTs: 0.05–0.08 px median out to 120°.

Five lens models (`kb`, `ds`, `eucm`, `ucm`, `radtan`) sit behind one API, one per camera in a rig.

## Docs

| Start here | |
|---|---|
| [Studio guides](https://munna-manoj.github.io/DS-MSP/studio-tutorial/) | Click-by-click guides for Studio, each with the command line |
| [Interactive lens tool](https://munna-manoj.github.io/DS-MSP/studio/) | Projection through each lens model, in 3D, in your browser |
| [Rig tutorial](https://munna-manoj.github.io/DS-MSP/rig/tutorial/) | Calibrate, read and validate a multi-camera rig from the command line |
| [How-to](https://munna-manoj.github.io/DS-MSP/how-to/) | Undistort, convert, solve PnP, export meshes and LUTs |
| [Python recipes](https://munna-manoj.github.io/DS-MSP/reference/python-recipes/) | The API in a few lines each, and the verified numbers |
| [Choosing a model](https://munna-manoj.github.io/DS-MSP/explain/choosing_a_camera_model/) | Which of the five models to start with |
| [Learn](https://munna-manoj.github.io/DS-MSP/learn/) | A runnable course in wide-field-of-view geometry |
| [Reference](https://munna-manoj.github.io/DS-MSP/reference/) | The API |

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
