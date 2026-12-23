"""``ds-msp agent install``: register the DS-MSP tools and skills with an assistant.

Everything is generated from the installed package, so the skills and the server always match
the release that is installed, and the server is started with the full path of this Python
(no active virtual environment needed). Per assistant:

* **Claude Code** -- a local plugin (skills + MCP server) in a local marketplace under the
  DS-MSP data folder, installed with ``claude plugin marketplace add`` and
  ``claude plugin install ds-msp@ds-msp-local``.
* **Codex** -- the skills copied to ``~/.agents/skills`` and the server registered with
  ``codex mcp add ds-msp``.
* **Gemini CLI** -- an extension (MCP server + short ``GEMINI.md``) under the data folder,
  linked with ``gemini extensions link``; the skills go to ``~/.agents/skills``, which Gemini
  CLI also reads.

When an assistant's command is not on ``PATH`` the files are still written and the commands to
run are printed. ``uninstall`` reverses each step; only folders this tool wrote are removed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import SKILLS_DIR, skill_names

TARGETS = ("claude", "codex", "gemini")
SERVER_NAME = "ds-msp"
MARKETPLACE = "ds-msp-local"
PLUGIN = "ds-msp"
#: Written into every skill folder this tool copies, so uninstall removes only its own.
MARKER = ".installed-by-ds-msp"
STAMP = "installed.json"

DESCRIPTION = ("Calibrate fisheye and ordinary cameras, stereo pairs and rigs with DS-MSP: "
               "inspect photos, run calibrations, read verdicts, convert lenses, export LDC/LUT.")

CONTEXT = """\
# DS-MSP

DS-MSP calibrates cameras (one camera, stereo pairs and rigs; fisheye and ordinary lenses) from
board photos and gives a verdict: PROCEED, PROCEED WITH CAUTION or DO NOT USE.

- Use the `ds-msp` MCP tools: inspect_photos, calibrate_rig, calibrate_camera, job_status,
  read_result, convert_lens, export, lookup. Each reply names the terminal command it ran.
- For step-by-step tasks load the matching `ds-msp-*` skill.
- Ask the user for the board's squares across and down and the measured square size; never guess.
- Use `lookup` for the Python API, config keys, camera models and reason codes; do not read
  the source or the large result files.
- DS-MSP does not calibrate LiDAR, IMU or radar.
"""


def data_root() -> Path:
    """Where generated plugin and extension folders live (``DS_MSP_AGENT_HOME`` overrides)."""
    env = os.environ.get("DS_MSP_AGENT_HOME")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":                            # pragma: no cover - Windows
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":                         # pragma: no cover - macOS
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "ds-msp" / "agent"


def agents_skills_dir(home: Optional[Path] = None) -> Path:
    """User skill folder read by Codex and Gemini CLI."""
    return (home or Path.home()) / ".agents" / "skills"


def server_command() -> List[str]:
    return [sys.executable, "-m", "ds_msp.agent.server"]


def _version() -> str:
    from .. import __version__
    return __version__


# -- files -------------------------------------------------------------------------------------
def copy_skills(dest: Path) -> List[str]:
    """Copy every shipped skill to ``dest/<name>``, replacing only folders this tool wrote."""
    dest.mkdir(parents=True, exist_ok=True)
    done = []
    for name in skill_names():
        target = dest / name
        if target.exists():
            if not (target / MARKER).is_file():
                raise FileExistsError(f"{target} exists and was not written by ds-msp agent "
                                      f"install; move it away first")
            shutil.rmtree(target)
        shutil.copytree(SKILLS_DIR / name, target, ignore=shutil.ignore_patterns("__pycache__"))
        (target / MARKER).write_text(_version() + "\n", encoding="utf-8")
        done.append(name)
    return done


def remove_skills(dest: Path) -> List[str]:
    gone: List[str] = []
    if not dest.is_dir():
        return gone
    for target in sorted(dest.iterdir()):
        if target.is_dir() and (target / MARKER).is_file():
            shutil.rmtree(target)
            gone.append(target.name)
    return gone


def write_claude_plugin(root: Path) -> Path:
    """A local marketplace at ``root`` holding the plugin ``ds-msp``. Returns ``root``."""
    if root.exists():
        shutil.rmtree(root)
    plugin = root / PLUGIN
    (root / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin").mkdir(parents=True)
    cmd = server_command()
    (plugin / ".claude-plugin" / "plugin.json").write_text(json.dumps({
        "name": PLUGIN, "version": _version(), "description": DESCRIPTION,
        "author": {"name": "Munna-Manoj"}, "homepage": "https://github.com/Munna-Manoj/DS-MSP",
        "license": "MIT", "keywords": ["camera calibration", "fisheye", "multi-camera rig"],
        "mcpServers": {SERVER_NAME: {"command": cmd[0], "args": cmd[1:]}},
    }, indent=2) + "\n", encoding="utf-8")
    copy_skills(plugin / "skills")
    (root / ".claude-plugin" / "marketplace.json").write_text(json.dumps({
        "name": MARKETPLACE, "owner": {"name": "DS-MSP (generated by ds-msp agent install)"},
        "description": "DS-MSP generated from the installed Python package",
        "plugins": [{"name": PLUGIN, "source": f"./{PLUGIN}", "description": DESCRIPTION,
                     "version": _version()}],
    }, indent=2) + "\n", encoding="utf-8")
    return root


def write_gemini_extension(root: Path) -> Path:
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    cmd = server_command()
    (root / "gemini-extension.json").write_text(json.dumps({
        "name": PLUGIN, "version": _version(), "description": DESCRIPTION,
        "contextFileName": "GEMINI.md",
        "mcpServers": {SERVER_NAME: {"command": cmd[0], "args": cmd[1:], "timeout": 60000}},
    }, indent=2) + "\n", encoding="utf-8")
    (root / "GEMINI.md").write_text(CONTEXT, encoding="utf-8")
    return root


# -- assistant commands ------------------------------------------------------------------------
def _run(cmd: Sequence[str], dry_run: bool) -> Dict[str, Any]:
    step: Dict[str, Any] = {"command": " ".join(_quote(c) for c in cmd)}
    if dry_run:
        step["ran"] = False
        return step
    exe = shutil.which(cmd[0])
    if exe is None:
        step.update(ran=False, note=f"{cmd[0]} is not on PATH: run this command yourself")
        return step
    try:
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=180,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        step.update(ran=True, ok=False, output="timed out after 180 s")
        return step
    text = (proc.stdout + proc.stderr).strip().splitlines()
    step.update(ran=True, ok=proc.returncode == 0, output="\n".join(text[-6:]))
    return step


def _gemini_link(root: Path) -> List[str]:
    """``gemini extensions link``. Gemini CLI 0.74 asks before it links an extension, and refuses
    in a folder it does not trust; the question cannot be answered through this command, so
    ``--consent`` answers it when this Gemini CLI has the flag: the user asked for this install."""
    cmd = ["gemini", "extensions", "link", str(root)]
    exe = shutil.which("gemini")
    if exe is not None:
        try:
            help_text = subprocess.run([exe, "extensions", "link", "--help"], capture_output=True,
                                       text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        except (OSError, subprocess.TimeoutExpired):
            help_text = ""
        if "--consent" in help_text:
            cmd.append("--consent")
    return cmd


def _quote(s: str) -> str:
    return s if s and all(c.isalnum() or c in "-_./:@=" for c in s) else json.dumps(s)


def _stamp(update: Dict[str, Any]) -> None:
    path = data_root() / STAMP
    doc: Dict[str, Any] = {}
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            doc = {}
    doc.update(update)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def _read_stamp() -> Dict[str, Any]:
    path = data_root() / STAMP
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        return {}


def install(target: str, *, dry_run: bool = False, home: Optional[Path] = None) -> Dict[str, Any]:
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}")
    cmd = server_command()
    steps: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {"target": target, "version": _version(), "server": " ".join(cmd)}
    if target == "claude":
        root = data_root() / "claude"
        if not dry_run:
            write_claude_plugin(root)
        out["plugin_dir"] = str(root / PLUGIN)
        steps.append(_run(["claude", "plugin", "uninstall", f"{PLUGIN}@{MARKETPLACE}"], dry_run))
        steps.append(_run(["claude", "plugin", "marketplace", "remove", MARKETPLACE], dry_run))
        steps.append(_run(["claude", "plugin", "marketplace", "add", str(root)], dry_run))
        steps.append(_run(["claude", "plugin", "install", f"{PLUGIN}@{MARKETPLACE}"], dry_run))
        steps[0]["optional"] = steps[1]["optional"] = True   # nothing to remove on a first install
    elif target == "codex":
        dest = agents_skills_dir(home)
        out["skills"] = copy_skills(dest) if not dry_run else skill_names()
        out["skills_dir"] = str(dest)
        steps.append(_run(["codex", "mcp", "remove", SERVER_NAME], dry_run))
        steps[0]["optional"] = True
        steps.append(_run(["codex", "mcp", "add", SERVER_NAME, "--", *cmd], dry_run))
    else:
        root = data_root() / "gemini"
        dest = agents_skills_dir(home)
        if not dry_run:
            write_gemini_extension(root)
            out["skills"] = copy_skills(dest)
        out["extension_dir"] = str(root)
        out["skills_dir"] = str(dest)
        steps.append(_run(["gemini", "extensions", "uninstall", PLUGIN], dry_run))
        steps[0]["optional"] = True
        link = _run(_gemini_link(root), dry_run)
        if "--consent" in link["command"]:
            link["note"] = ("--consent answers Gemini CLI's question about installing a third-party "
                            "extension: DS-MSP, linked from the extension dir above")
        steps.append(link)
    out["steps"] = steps
    required = [s for s in steps if not s.get("optional")]
    out["ok"] = all(s.get("ok", False) for s in required) if not dry_run else None
    if not dry_run:
        stamp = _read_stamp()
        targets = dict(stamp.get("targets") or {})
        targets[target] = _version()
        _stamp({"targets": targets, "python": sys.executable})
    return out


def uninstall(target: str, *, dry_run: bool = False, home: Optional[Path] = None) -> Dict[str, Any]:
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}")
    steps: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {"target": target}
    stamp = _read_stamp()
    targets = dict(stamp.get("targets") or {})
    targets.pop(target, None)
    if target == "claude":
        steps.append(_run(["claude", "plugin", "uninstall", f"{PLUGIN}@{MARKETPLACE}"], dry_run))
        steps.append(_run(["claude", "plugin", "marketplace", "remove", MARKETPLACE], dry_run))
        if not dry_run:
            shutil.rmtree(data_root() / "claude", ignore_errors=True)
    elif target == "codex":
        steps.append(_run(["codex", "mcp", "remove", SERVER_NAME], dry_run))
    else:
        steps.append(_run(["gemini", "extensions", "uninstall", PLUGIN], dry_run))
        if not dry_run:
            shutil.rmtree(data_root() / "gemini", ignore_errors=True)
    # ~/.agents/skills is shared by Codex and Gemini: keep it while either still uses it.
    if target in ("codex", "gemini") and not ({"codex", "gemini"} & set(targets)) and not dry_run:
        out["skills_removed"] = remove_skills(agents_skills_dir(home))
    out["steps"] = steps
    if not dry_run:
        _stamp({"targets": targets})
    return out


def status() -> Dict[str, Any]:
    stamp = _read_stamp()
    return {"version": _version(), "python": sys.executable, "data_dir": str(data_root()),
            "installed": stamp.get("targets") or {},
            "assistants_on_path": {t: shutil.which(t) is not None for t in TARGETS},
            "skills": skill_names()}


def stale_note() -> Optional[str]:
    """A line for the server instructions when installed skills come from another release."""
    targets = _read_stamp().get("targets") or {}
    old = sorted({v for v in targets.values() if v != _version()})
    if not old:
        return None
    return (f"Note: the DS-MSP skills were installed from release {', '.join(old)} but "
            f"{_version()} is running; tell the user to run `ds-msp agent install all`.")


def run(argv: Optional[Sequence[str]] = None, prog: str = "ds-msp agent") -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog=prog, description="Connect DS-MSP to a coding assistant (Claude Code, Codex, "
                               "Gemini CLI): its MCP tools and its skills, from this installed release.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  ds-msp agent install all\n  ds-msp agent install codex --dry-run\n"
               "  ds-msp agent status\n  ds-msp agent uninstall claude")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("install", "uninstall"):
        p = sub.add_parser(action, help=f"{action} for one assistant or all")
        p.add_argument("target", choices=[*TARGETS, "all"])
        p.add_argument("--dry-run", action="store_true", help="show the steps, change nothing")
    sub.add_parser("status", help="what is installed, for which release")
    sub.add_parser("skills-path", help="print the folder of the shipped skills")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.action == "status":
        print(json.dumps(status(), indent=1))
        return 0
    if args.action == "skills-path":
        print(SKILLS_DIR)
        return 0
    chosen: Tuple[str, ...] = TARGETS if args.target == "all" else (args.target,)
    if args.action == "install" and args.target == "all":
        chosen = tuple(t for t in TARGETS if shutil.which(t)) or TARGETS
    worst = 0
    for target in chosen:
        fn = install if args.action == "install" else uninstall
        res = fn(target, dry_run=args.dry_run)
        print(f"== {args.action} {target}" + (" (dry run)" if args.dry_run else ""))
        for key in ("plugin_dir", "extension_dir", "skills_dir"):
            if res.get(key):
                print(f"  {key.replace('_', ' ')}: {res[key]}")
        for s in res["steps"]:
            mark = ("ok" if s.get("ok") else "skipped" if s.get("optional") else "FAILED") if s.get("ran") \
                else "to run"
            print(f"  [{mark}] {s['command']}")
            if s.get("note"):
                print(f"         {s['note']}")
            if s.get("ran") and not s.get("ok") and not s.get("optional") and s.get("output"):
                print("         " + s["output"].replace("\n", "\n         "))
        if res.get("ok") is False:
            worst = 1
    if args.action == "install" and not args.dry_run:
        print("Restart the assistant (or open a new session) to load DS-MSP." if worst == 0 else
              "Not installed: a step above FAILED. Fix it, then run this command again.")
    return worst
