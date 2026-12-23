"""Unified DS-MSP command-line entry point."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence


def run(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    # Friendly alias matching the original feature request:
    #   ds-msp --lut ...  ==  ds-msp lut ...
    if args[:1] == ["--lut"]:
        args[0] = "lut"
    if args[:1] == ["board"]:
        from .boards.cli import run as run_board

        return run_board(args[1:])
    if args[:1] == ["lut"]:
        from .isaac_sim.cli import run as run_lut

        return run_lut(args[1:], prog="ds-msp lut")
    if args[:1] == ["export"]:
        from .export_cli import run as run_export

        return run_export(args[1:], prog="ds-msp export")
    if args[:1] == ["convert"]:
        from .convert_cli import run as run_convert

        return run_convert(args[1:], prog="ds-msp convert")
    if args[:1] == ["ldc"]:
        from .ldc_cli import run as run_ldc

        return run_ldc(args[1:], prog="ds-msp ldc")
    if args[:1] == ["mcp"]:
        from .agent.server import run as run_mcp

        return run_mcp(args[1:], prog="ds-msp mcp")
    if args[:1] == ["agent"]:
        from .agent.install import run as run_agent

        return run_agent(args[1:], prog="ds-msp agent")
    if args[:1] == ["studio"]:
        from .studio.cli import run as run_studio

        return run_studio(args[1:], prog="ds-msp studio")

    parser = argparse.ArgumentParser(
        prog="ds-msp",
        description="Calibrate cameras, convert lens models, and export projections.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Commands
  board     Print a calibration target and save its geometry
  studio    Explore calibration results in the browser
  convert   Convert a lens fingerprint to another camera model
  export    Export a saved calibration to LDC or Isaac Sim
  ldc       Generate a lens-distortion correction mesh
  lut       Generate Isaac Sim lens-distortion textures
  agent     Connect DS-MSP to Claude Code, Codex or Gemini CLI
  mcp       Serve the DS-MSP tools to a coding assistant (MCP, stdio)

Calibration
  ds-msp-calibrate       Calibrate one camera from board photos
  ds-msp-calibrate-rig   Calibrate a multi-camera rig

Run COMMAND --help for inputs, options, and examples.""",
    )
    parser.add_argument("command", nargs="?", choices=["board", "convert", "export", "ldc", "lut", "studio", "agent", "mcp"])
    parser.print_help()
    return 0 if not args or args in (["--help"], ["-h"]) else 2


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
