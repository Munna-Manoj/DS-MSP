"""``ds-msp mcp``: the DS-MSP MCP server on stdio.

Assistants start it themselves from their MCP configuration (``ds-msp agent install`` writes
that configuration with the full path of this Python, so it works without an active virtual
environment). It reads requests on stdin and answers on stdout until stdin closes.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence


def run(argv: Optional[Sequence[str]] = None, prog: str = "ds-msp mcp") -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog=prog, description="Serve the DS-MSP tools to a coding assistant over MCP (stdio). "
                               "Assistants start this command themselves; see `ds-msp agent install`.")
    parser.add_argument("--list-tools", action="store_true",
                        help="print the tool names and descriptions, then exit")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    from .install import stale_note
    from .protocol import serve
    from .tools import build_server

    server = build_server()
    note = stale_note()
    if note:
        server.instructions += "\n" + note
    if args.list_tools:
        for tool in server.tools.values():
            print(f"{tool.name}: {tool.description}")
        return 0
    return serve(server)


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
