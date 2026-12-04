# Studio tutorial

DS-MSP Studio is a web app that runs on your own machine and runs the same calibration as the
command line. You set it up in a browser, watch it run and read the result on one page.

## Install and start

<div class="termy">

```console
$ pip install "ds-msp[ui]"
$ ds-msp studio --no-browser
DS-MSP Studio: http://127.0.0.1:8765/?token=...
Press Ctrl+C to stop.
```

</div>

Without options, Studio uses port 8765 and opens your browser. The link holds an access key, so
use it as printed. [Reference](reference.md) lists every option.

## Pick your case

| You have | Page |
|---|---|
| Live: one camera attached now, photos taken as you go | [Live capture](01-live.md) |
| One camera: a folder of its photos | [One camera](02-one-camera.md) |
| Stereo: two cameras | [Stereo pair](03-stereo.md) |
| Rig: three or more cameras | [Rig](04-rig.md) |

After any of these, [Results, Export and Convert](05-after-calibration.md) cover what to do with
the result. Robot rig is not available in this release; its tile reads "Not yet available here".
