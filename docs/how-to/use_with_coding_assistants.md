---
description: "Connect Claude Code, Codex or Gemini CLI to DS-MSP so the assistant can inspect photos, calibrate cameras, read verdicts and look up the API from the installed release."
---

# Use DS-MSP from a coding assistant

A coding assistant such as Claude Code, Codex or Gemini CLI can run DS-MSP for you. It can check
a photo folder, calibrate a camera or a rig, explain the verdict, convert a lens and export LDC
meshes or Isaac Sim lens LUTs. One command connects the assistant to the DS-MSP release
installed on your computer.

You need:

- DS-MSP installed: `pip install "ds-msp[calib]"` ([Install DS-MSP](../learn/install.md)).
- The assistant installed and on `PATH`. If it is not, the files are still written and the
  commands to run yourself are printed.

## Step 1: Connect the assistant

```console
$ ds-msp agent install all
```

Use `claude`, `codex` or `gemini` instead of `all` to connect one assistant. Add `--dry-run` to
see the commands without running them:

```console
$ ds-msp agent install codex --dry-run
== install codex (dry run)
  skills dir: ~/.agents/skills
  [to run] codex mcp remove ds-msp
  [to run] codex mcp add ds-msp -- /path/to/python -m ds_msp.agent.server
```

Each assistant gets two things:

- **The `ds-msp` tools.** This is an MCP server started with the full path of your Python, so
  no virtual environment has to be active.
- **The DS-MSP skills of this release.** These are step-by-step task files: Claude Code gets
  them as a local plugin, while Codex and Gemini CLI read them from `~/.agents/skills`.

Restart the assistant after installing. Check what is installed with `ds-msp agent status`.
After upgrading DS-MSP, run `ds-msp agent install all` again; the assistant is told when its
skills come from an older release.

## Step 2: Ask for the task

Describe the task in your own words, for example:

> Calibrate the cameras in ~/captures/rig_0412. The board is a ChArUco 7 by 5 squares, squares
> 40 mm.

The assistant can use these tools (`ds-msp mcp --list-tools` prints them):

| Tool | What it does |
|---|---|
| `inspect_photos` | Cameras found, photos and frames per camera, frames shared between cameras, and the board's squares read from its markers. Read-only. |
| `calibrate_rig` | Calibrates 1 to 100 cameras from ChArUco photos and returns the verdict. Runs in the background. |
| `calibrate_camera` | Calibrates one lens from checkerboard, ChArUco or AprilGrid photos. |
| `job_status` | Progress of a running calibration or export, and its result when finished. |
| `read_result` | The verdict, reasons with fixes, and per-camera results; one camera by its name. Read-only. |
| `convert_lens` | Converts a lens file to another camera model and reports the fit error. |
| `export` | Writes TI LDC meshes or Isaac Sim lens LUTs from a result. |
| `lookup` | Answers about the Python API, config keys, camera models and reason codes from the installed release. |

Each reply names the terminal command that was run, so you can repeat it without the assistant.

## How your photo folders are handled

- **Your files are not changed.** The tools link the photos they use into the output folder.
  Camera folders keep your names, and every result names cameras by those names.
- **Frames are paired exactly.** Photos of different cameras are paired only through a part
  of their file names the cameras share exactly, never by the nearest timestamp. When the
  names do not pair consistently, the tool refuses and lists the conflicting files.
- **A result is never replaced.** The calibration tools take a new or empty output folder
  only. When the photos were [already calibrated](../rig/reference/output-files.md#already-calibrated-photos)
  with the same settings, the tool runs nothing and the assistant gets the earlier result
  (`state: already_calibrated`); it calibrates again only with `again`.
- **Other files are set aside and listed.** This includes files that are not photos and raw
  or depth images that cannot be used. When two usable kinds of photo pair equally well (for
  example PNG and JPEG copies), the assistant asks you which kind to use.

## Example: calibrate a six-camera rig

This recorded run shows what a session looks like. The photos are 40 moments from the public
MC-Calib dataset (Real_Images, Seq02): six cameras in a row, each seeing one ChArUco board. The
camera folders were renamed `bar_1` to `bar_6`, in order along the row, and a text file was left
in `bar_1`. The assistant was Claude Code 2.1.353 with Opus 5.5, connected with
`ds-msp agent install claude` and given no other plugins or settings.

![The terminal after ds-msp agent install claude: the plugin is installed, Claude Code is started and the request is typed](../assets/how-to/assistant/01-install-and-ask.webp){ .shot }

The request was:

> Calibrate the cameras in captures/rig_0412. The board is ChArUco, 5 by 5 squares of 9.15 cm.
> Can I use the result, and which camera is weakest?

The assistant then took these steps:

1. `inspect_photos` with the board as described: six cameras of 40 photos each, all 40
   frames seen by every camera, the text file set aside, and the board found in none of the
   240 photos.
2. `inspect_photos` without a board, which reads the markers in the photos: 5 by 5 squares, but
   the markers are those of printed board number 12, not 0.
3. `inspect_photos` again with board number 12: the board was found in 18 of 21 sample photos.
   It looked at one photo from `bar_1` and one from `bar_6` and chose the `radtan` lens model,
   because straight edges stay straight in them.
4. `calibrate_rig` with the six camera names, the board and `radtan`.
5. `read_result` for each camera by its name, then the report.

![The assistant explains that the markers start at printed board number 12, rechecks detection and starts the calibration](../assets/how-to/assistant/02-board-number.webp){ .shot }

It answered after about 40 seconds:

![The answer: PROCEED, bar_6 is the weakest camera, with a table of distance, pose uncertainty, median error and trusted image area per camera](../assets/how-to/assistant/03-answer.webp){ .shot }

The answer began with this verdict and table (text copied from the terminal):

> **Yes, you can use the result, within limits. The verdict is PROCEED, and `bar_6` is the
> weakest camera.** The camera positions haven't been checked against a second capture, so do
> that before relying on them for precise work.
>
> The median error is 0.24 px (95% of corners are under 0.65 px), and no camera shows an error
> pattern.

| Camera | Distance from `bar_1` | Position ± (1σ) | Rotation ± (1σ) | Median error | Image area trusted |
|---|---|---|---|---|---|
| `bar_1` | reference | – | – | 0.31 px | 42% |
| `bar_2` | 49.7 mm | 0.19 mm | 0.03° | 0.32 px | 43% |
| `bar_3` | 163.4 mm | 0.86 mm | 0.17° | 0.24 px | 41% |
| `bar_4` | 213.1 mm | 0.96 mm | 0.18° | 0.23 px | 40% |
| `bar_5` | 277.6 mm | 1.08 mm | 0.19° | 0.18 px | 41% |
| `bar_6` | 327.2 mm | 1.18 mm | 0.20° | 0.19 px | 38% |

It went on to name the settings it had chosen for the user to confirm (printed board number 12,
the `radtan` model, centimetres in the calibration file), the image corners the board never
reached, and a second capture to check the poses. It ended by asking what accuracy is needed and
at what distance, so it could set pass/fail limits.

Check an answer against the result folder. Here the report `calibration_report.txt`, titled
after the result folder `rig_0412`, says `DECISION: PROCEED (exit code 0)` with 37 frames and
3157 corners, and the result names the cameras `bar_1` to `bar_6`.

Limits of this example:

- The wording, the steps and the photos the assistant looks at differ between runs and between
  assistants. The calibration numbers come from DS-MSP and do not.
- Only the `ds-msp` tools were allowed without asking, so the session stopped twice to ask before
  it listed folders with `ls`.
- A run on your own photos takes longer when there are more cameras or photos.

## Remove the connection

```console
$ ds-msp agent uninstall all
```

Only the folders and registrations that `ds-msp agent install` wrote are removed. Skills from
other sources in `~/.agents/skills` are kept.

## Use a skill without the tools

The skills are plain Markdown files. `ds-msp agent skills-path` prints their folder. An assistant
without MCP support can read the skill for a task and run the commands it lists.
