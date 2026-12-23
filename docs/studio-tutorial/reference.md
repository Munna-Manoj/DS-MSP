---
description: "Look up DS-MSP Studio launch options, supported tasks, and the corresponding command-line operations."
---

# Studio reference

Use these options to choose which results Studio opens, where it looks for files and whether it can start new calibration jobs. [Install Studio](index.md#install-and-start-studio) before running the commands.

<span id="options-of-ds-msp-studio"></span>

## Launch options
Run the help command in the environment where you installed Studio to check the options available in your version.

<div class="termy">

```console
$ ds-msp studio --help
```

</div>

| Option | Meaning |
|---|---|
| `--root DIR` | Folder to search for result folders; repeatable; default: the current folder. New results are saved here. |
| `--host HOST` | Address to bind; default `127.0.0.1`. Any other address needs a token. |
| `--open DIR` | One result folder to open directly; its parent folder is served. |
| `--port PORT` | Port; default 8765. The next free one is used when it is taken. |
| `--token TOKEN` | Access token; default: generated. |
| `--no-browser` | Do not open a browser. |
| `--read-only` | Only view results: no setting up or starting calibrations. |
| `--only-roots` | Read only under `--root`, instead of anywhere on this computer. |
| `--max-depth MAX_DEPTH` | Folder levels to search below each root; default 6. |
| `--live-replay DIR` | A folder of images to offer as a camera for live capture; repeatable. |
| `--no-live-cameras` | Offer no camera for live capture. |
| `--capture-profiles FILE` | Local capture-profile file for live cameras; default `$DSMSP_CAPTURE_PROFILES` or `~/.config/ds-msp/capture_profiles.json`. |

A result folder is one that holds `calibration_report.json`.

## Security

Studio is a tool for one trusted user on one computer. Each installation has its own
filesystem access and calibration queue. It does not provide separate user accounts or
isolation between tenants. Use a maintained Python release; Python 3.11 or newer is
recommended for Studio.

- Studio binds to `127.0.0.1` and accepts local host names by default.
- The default mode generates an access token because it can browse your computer's files.
  The printed link exchanges its token for an HTTP-only, same-site cookie, then redirects
  to a URL without the token. Keep the printed link private.
- `--only-roots` restricts capture input paths to the served folders. `--read-only` also
  removes calibration and capture controls. On a local address these restricted modes
  do not require a generated token; pass `--token` if other local accounts must be excluded.
- `--host 0.0.0.0` listens on the network and requires a token. An omitted token is
  generated; an empty or whitespace-only supplied token is rejected. The token is shared
  authority over this instance, not a user account. Use an SSH tunnel rather than exposing
  the HTTP port to the internet.
- Result artifacts must resolve inside their result folder. Symlinks and embedded paths
  that escape that folder are rejected. Explicit capture-photo paths use the instance's
  separate read-access policy.
- HTML reports run in a browser sandbox. Their charts work, but their scripts cannot read
  Studio's session or call its API. HTTP request bodies are limited to 24 MiB, including
  streamed uploads.

File validation does not isolate Studio from other processes that can modify its folders.
Run it as a normal user, and do not grant an untrusted person write access to an active
result directory. The native image decoders and calibration workers run with that user's
permissions.

### Remote access

To view results on another computer, run the SSH command from your local terminal. In the resulting remote shell, start Studio with `--no-browser`. Open its printed token-bearing link in your local browser. The example forwards port 8765; if Studio selects another port, update the tunnel to match.

<div class="termy">

```console
$ ssh -L 8765:127.0.0.1:8765 user@host
$ ds-msp studio --root calib-demo --no-browser
```

</div>

## View results without starting jobs

`ds-msp studio --root calib-demo --read-only` shows results and cannot set up or start a calibration.

## Live capture options

`--live-replay DIR` offers a folder of images as a camera. Each image is held for a moment, as a person holds the board still.

`--capture-profiles FILE` names a JSON file of per-device settings, for a capture device that needs a pixel order or a colour setting that Studio cannot detect. The first matching profile wins:

```json
{"schema": "ds_msp.capture_profiles.v1",
 "profiles": [{"match": {"name": "example-card*", "fourcc": "YUYV", "size": [1280, 720]},
               "pixel_order": "UYVY", "color": false,
               "note": "this card swaps the byte order"}]}
```

`match` keys are optional; all supplied conditions must match the device. `fourcc` is its four-character pixel-format code and `size` is `[width, height]` in pixels:

- `name`: shell-style wildcards allowed.
- `path`: for example `/dev/videoN`.
- `fourcc`
- `size`

`pixel_order` is `YUYV` or `UYVY`.

## Files Studio adds to a result folder

| File | Holds |
|---|---|
| `calib_param.yml` | The settings of the run, in the format `ds-msp-calibrate-rig` reads |
| `studio_job.json` | When the run started and ended, and how it ended |
| `studio_run.log` | Everything the calibration printed |
| `studio_progress.jsonl` | The progress log the job page follows |
| `camera_lineup.json` | Which of your folders is which camera, if you set that on the page |
| `entered_lens_values.yml` | The lens values you typed in, if you typed them |
| `capture_source.json` | The camera and capture folder of a live session |
| `ldc/`, `isaac_lut/`, `exports.json` | The LDC meshes and Isaac LUTs, if you asked for them |

A live session also keeps its photos in `frames/` and a `manifest.json` in its own folder.

<span id="read-only"></span>

## Reading a result page

The banner gives one verdict, and each camera carries its own level:

| Level | Meaning |
|---|---|
| Ready | Every check the calibration recorded passed. |
| Check | Inspect the flagged item, such as more than 3% of a camera's corners disagreeing with the fit, before deciding whether the result suits your task. |
| Improve | More or better observations may be needed: a lens is uncertain, a lens parameter sits at its limit, a camera is weakly tied to the rig, or the split check disagreed. |
| Not ready | A hard check failed: a lens or a camera pair is not determined by the photos, or the fit explains too few of a camera's corners. |

Only checks recorded in `calibration_acceptance.json` set a level. The plus-or-minus values estimate precision under the observation-noise model; they do not include every source of physical error. Studio therefore writes "at least" and identifies results without a second-capture check. Follow [the validation walkthrough](../rig/tutorial/07-validate.md) to check repeatability.

Results written before the per-camera lens checks show those values as "not recorded". Results written before `diagnostics/residuals.npz` and `diagnostics/lens_sigma.npz` get a verdict but no evidence views; calibrate again with a current DS-MSP.

## Repeat a run, or leave a photo out

- **Repeat exactly** on a result page checks every input file against its recorded checksum and runs the recorded settings into a new folder. The original is not touched, and the page compares the two file by file.
- **Leave this photo out next time**, then **Run again without them**, opens the setup with those photos listed. The list is the `exclude_views` key of `calib_param.yml`, so the same run works from a terminal:

```yaml
exclude_views: [ "0:7", "0:29" ]   # camera 0, frames 7 and 29
```

  A camera can also be given by its name and a frame by the name the result shows for it, such as `"front_left:#7"` or `"front_left:shot_0412"`.

- The command Studio ran is on its job page: `ds-msp-calibrate-rig --config calib-demo/rig_demo/calib_param.yml`. To repeat it from a terminal, add a new folder and `--again`: `--set save_path=<new folder> --again`. Without a new folder the command stops, because the result folder [already holds a result](../rig/reference/output-files.md#a-folder-that-holds-a-result).
- **Start calibration** on photos that were already calibrated with the same settings shows **Already calibrated**: the earlier result, its decision and when it was made, with **Open the result** and **Calibrate again**. Nothing is started until you choose **Calibrate again**.

## Open a result from the command line

Add `--studio` to a rig calibration to open its result when it ends:

<div class="termy">

```console
$ ds-msp-calibrate-rig --config calib_param.yml --studio
```

</div>

Every saved calibration also ends with the line `view in DS-MSP Studio:  ds-msp studio --open "<result folder>"`. Run that command at any time to open the result.

## Build the interface from a source checkout

Released wheels contain the interface. If you run Studio from a source checkout, install Node.js 22.12 or newer and npm. From the repository root, build the interface once.

```console
cd web
npm ci
npm run build:studio
```

Without it, `ds-msp studio` serves a page that explains this, and the JSON API at `/api/runs` still works.

Back to the [Studio tutorial](index.md).
