# ADR-0049: Coding assistants use DS-MSP through one MCP server and skills in the wheel

- **Status:** Accepted
- **Date:** 2026-12-18
- **Requirements:** FR-AGENT-001, FR-IO-007, FR-RIG-043
- **Component:** ARC-AGENT

## Context

Users ask coding assistants (Claude Code, Codex, Gemini CLI) to calibrate cameras, read
results, use the Python API and learn the methods. Before this decision an assistant had
`AGENTS.md` and ten skill files in the repository's `skills/` folder. They were not in the
wheel, so a user who installed `ds-msp` with pip had no skills unless the assistant fetched
them from GitHub, and those could come from a different release. To run a calibration the
assistant wrote a `calib_param.yml`, laid the photos out as `Cam_001`, `Cam_002`… folders,
started a run that takes minutes, and read result files of several hundred kilobytes. Each
step spent tokens on work the package could do itself, and each session started again.

Each assistant registers tools and skills differently: Claude Code uses plugins, Codex uses
`codex mcp add` and `~/.agents/skills`, and Gemini CLI uses extensions. All three speak the
Model Context Protocol (MCP) over stdio.

## Decision

1. Ship one MCP server in the package, `ds-msp mcp` (`ds_msp/agent`). It uses only the Python
   standard library (JSON-RPC 2.0 over stdio, line-delimited), so it adds no dependency and
   follows the release. Eight tools: `inspect_photos`, `calibrate_rig`, `calibrate_camera`,
   `job_status`, `read_result`, `convert_lens`, `export` and `lookup`. Each reply is a short
   summary and names the terminal command it ran, so the user can repeat it without the
   assistant.
2. Calibrations run as detached background jobs (`agent_job/` in the output folder) that
   record their exit code. A tool waits at most 45 s; `job_status` waits for the rest. A
   failed tool call is a tool result with `isError`, never a server crash.
   A tool writes only into a new or empty folder, and a folder takes one job. No tool has an
   option to overwrite, so an assistant cannot replace a result or a file of the user.
3. The photo folders are never changed. The tools link the chosen photos into `Cam_00k`
   folders under the output folder. A file is judged a photo by the same test as Studio and
   the rig run (ADR-0047), and frames are paired only by a name part the cameras share
   exactly (FR-IO-007). Files that are not usable photos are set aside and listed. When two
   usable kinds of photo pair equally well, the tool returns a question (`needs_choice`), and
   the user's answer (`choose`) settles it. Results name cameras by the user's folder names
   (FR-RIG-043).
4. The skills ship in the wheel (`ds_msp/agent/skills`). `ds-msp agent install
   claude|codex|gemini|all` writes each assistant's own registration from the installed
   release: a local plugin for Claude Code, `codex mcp add` with the skills copied to
   `~/.agents/skills`, and an extension for Gemini CLI. The server is started with the full
   path of this Python, so no virtual environment has to be active. Uninstall removes only
   the folders install wrote, which it marks. The server tells the assistant when the
   installed skills come from another release.
5. `lookup` answers questions about the Python API, config keys, camera models and reason
   codes from the installed code and schema, so an assistant does not read the source.
6. Nothing in the library or Studio imports `ds_msp.agent` (import-linter contract). The
   tools call the same functions as the command line and Studio.

## Consequences

An assistant needs one install command and then works from the installed release. Its
instructions and tool list are kept under 24,000 characters (a test checks this).

Claude Code (2.1.352) and Codex (0.174.0) were each given the same request on a public
6-camera capture (40 frames of MC-Calib Seq02 under made-up camera names, with a notes file
among the photos): calibrate it, say whether it is usable and which camera is weakest. The
request gave the board's squares and square size but not its printed board number. Both used
the tools, read the board number (12) from `inspect_photos`, and wrote byte-identical
calibration files. Each camera's distance to the reference camera was within 0.9 mm of
MC-Calib's own result for the full sequence. Both named the same weakest camera by its folder
name. Claude Code took 26 turns and 133 s; Codex used 568,000 input tokens (531,000 cached)
and 2,390 output tokens. Both spent most of their turns on checks of their own beyond the
request. That trial ran on 2026-12-18, before the tools used the photo test of ADR-0047 and
the detection store of ADR-0048. The same `calibrate_rig` call through the tools as merged
writes a calibration file byte-identical to the trial's.

Every new user-facing capability needs a tool or skill update. The skills are versioned with
the code, and a test checks their front matter. The server serves one user on one machine,
like Studio (ADR-0046); it is not a hosted service.
