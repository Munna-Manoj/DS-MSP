"""DS-MSP for coding assistants: an MCP server and Agent Skills, shipped in the wheel.

``ds-msp mcp`` starts a Model Context Protocol server over stdio (:mod:`ds_msp.agent.server`).
Its few tools run the same commands a person runs and answer with short JSON, so an assistant
never reads the calibration's large result files or its source code to answer a question.
``ds-msp agent install`` registers that server and copies the skills (``skills/<name>/SKILL.md``)
for Claude Code, Codex or Gemini CLI from the installed package, so the skills always match the
installed release. Nothing in the library imports this package.
"""
from __future__ import annotations

from pathlib import Path

#: Folder of the Agent Skills shipped with this release, one ``<name>/SKILL.md`` each.
SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def skill_names() -> list:
    """Names of the shipped skills, sorted."""
    return sorted(p.parent.name for p in SKILLS_DIR.glob("*/SKILL.md"))
