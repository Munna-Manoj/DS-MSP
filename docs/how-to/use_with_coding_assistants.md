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
- **Other files are set aside and listed.** This includes files that are not photos and raw
  or depth images that cannot be used. When two usable kinds of photo pair equally well (for
  example PNG and JPEG copies), the assistant asks you which kind to use.

## Remove the connection

```console
$ ds-msp agent uninstall all
```

Only the folders and registrations that `ds-msp agent install` wrote are removed. Skills from
other sources in `~/.agents/skills` are kept.

## Use a skill without the tools

The skills are plain Markdown files. `ds-msp agent skills-path` prints their folder. An assistant
without MCP support can read the skill for a task and run the commands it lists.
