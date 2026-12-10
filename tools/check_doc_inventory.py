#!/usr/bin/env python3
"""Track every Git-indexed document; regenerate with --write after documentation edits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = Path("docs/process/governance/documentation-inventory.csv")
DOCUMENT_SUFFIXES = {".md", ".rst", ".txt", ".adoc", ".csv", ".pdf", ".ipynb", ".cff"}
DOCUMENT_NAMES = {"LICENSE", "COPYING", "NOTICE"}
FIELDS = ("path", "title", "audience", "published", "in_navigation", "words",
          "headings", "source_examples", "sha256")


def navigation_paths(config: str) -> set[str]:
    """Read Markdown destinations from this repository's explicit YAML nav list."""
    nav = config.split("\nnav:\n", 1)[1]
    return set(re.findall(r"^\s+- (?:.*?: )?([\w./-]+\.md)\s*$", nav, re.MULTILINE))


def excluded_paths(config: str) -> list[str]:
    block = re.search(r"^exclude_docs: \|\n((?:[ \t]+[^\n]*\n|\n)*)", config, re.MULTILINE)
    return [line.strip().rstrip("/") for line in block[1].splitlines() if line.strip()] if block else []


def document_row(path: str, data: bytes, nav: set[str], excluded: list[str]) -> dict:
    suffix = Path(path).suffix.lower()
    text = "" if suffix == ".pdf" else data.decode("utf-8")
    heading = re.search(r"^# (.+)$", text, re.MULTILINE)
    in_docs = path.startswith("docs/")
    relative = path.removeprefix("docs/")
    excluded_from_site = any(relative == p or relative.startswith(p + "/") for p in excluded)
    published = in_docs and not excluded_from_site
    audience = "reader" if published else "contributor"
    if path.startswith("skills/") or Path(path).name in {"AGENTS.md", "CLAUDE.md"}:
        audience = "assistant"
    elif path.startswith("datasets/"):
        audience = "dataset user"
    elif suffix == ".csv":
        audience = "registry"
    return dict(zip(FIELDS, (
        path, heading[1].strip() if heading else Path(path).name, audience,
        "yes" if published else "no", "yes" if in_docs and relative in nav else "no",
        len(text.split()), len(re.findall(r"^#{1,6} ", text, re.MULTILINE)),
        len(re.findall(r"\{\*\s*docs_src/", text)), hashlib.sha256(data).hexdigest(),
    )))


def render_inventory(root: Path) -> str:
    # Hook-exported Git selectors must not override the explicitly requested root.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, env=env,
                            check=True, capture_output=True)
    paths = sorted(set(result.stdout.decode().split("\0")) - {"", INVENTORY.as_posix()})
    config = (root / "mkdocs.yml").read_text(encoding="utf-8")
    nav, excluded = navigation_paths(config), excluded_paths(config)
    rows = [document_row(p, (root / p).read_bytes(), nav, excluded)
            for p in paths if (Path(p).suffix.lower() in DOCUMENT_SUFFIXES or Path(p).name in DOCUMENT_NAMES)
            and (root / p).is_file()]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the inventory")
    args = parser.parse_args()
    generated = render_inventory(ROOT)
    target = ROOT / INVENTORY
    if args.write:
        target.write_text(generated, encoding="utf-8")
        print(f"DOC INVENTORY: wrote {INVENTORY}")
        return 0
    if not target.exists() or target.read_text(encoding="utf-8") != generated:
        print("DOC INVENTORY: stale; stage new document paths, then run "
              "python tools/check_doc_inventory.py --write")
        return 1
    count = len(list(csv.DictReader(io.StringIO(generated))))
    print(f"DOC INVENTORY: OK ({count} documents)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
