"""Keep the documentation map connected to shipped packages and commands."""
import ast
import csv
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.req("NFR-DOCS-004")


def test_feature_map_covers_packages_and_console_commands():
    path = ROOT / "docs/process/governance/feature-coverage.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    covered = set()
    commands = set()
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for row in rows:
        assert row["feature"].strip()
        for source in row["source"].split(";"):
            assert (ROOT / source).exists(), source
            covered.add(source)
        for kind in ("learn", "task", "reference"):
            target = row[kind]
            assert (ROOT / "docs" / target).is_file(), (row["feature"], kind, target)
            assert target in nav, f"Unlisted destination: {target}"
        commands.update(filter(None, row["entry_points"].split(";")))
    packages = {p.parent.relative_to(ROOT).as_posix()
                for p in (ROOT / "ds_msp").glob("*/__init__.py")}
    assert packages <= covered, f"Unmapped packages: {packages - covered}"
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    scripts = project.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    registered = set(re.findall(r"^(ds-msp[\w-]*)\s*=", scripts, re.M))
    assert commands == registered
    # Root API exports also need a mapped implementation module.
    module = ast.parse((ROOT / "ds_msp/__init__.py").read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            name = node.module.split(".")[0]
            assert f"ds_msp/{name}" in covered or f"ds_msp/{name}.py" in covered, name
