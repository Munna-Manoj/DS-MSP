"""Inventory detects edits, added documents, and publication boundaries."""
import csv
import io
import os
import subprocess

import pytest

from tools.check_doc_inventory import render_inventory

pytestmark = pytest.mark.req("NFR-DOCS-004")


def _git(root, *args):
    # Git hooks export repository selectors; fixtures must never inherit those.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    subprocess.run(["git", *args], cwd=root, env=env, check=True)


def test_inventory_tracks_content_and_excluded_documents(tmp_path):
    def write(path, body):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)

    write("mkdocs.yml", "exclude_docs: |\n  process/\n\nnav:\n  - Start: index.md\n")
    write("docs/index.md", "# Start here\n\nRead this.\n")
    write("docs/process/guide.md", "# Contributor guide\n")
    write("README.md", "# Project\n")
    write("LICENSE", "Example license\n")
    write("CITATION.cff", "title: Example project\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    before = render_inventory(tmp_path)
    rows = {row["path"]: row for row in csv.DictReader(io.StringIO(before))}
    assert len(rows) == 5
    assert rows["docs/index.md"]["in_navigation"] == "yes"
    assert rows["docs/index.md"]["published"] == "yes"
    assert rows["docs/process/guide.md"]["published"] == "no"
    write("docs/index.md", "# Start here\n\nEdited.\n")
    assert render_inventory(tmp_path) != before
    write("docs/new.md", "# Added page\n")
    _git(tmp_path, "add", "docs/new.md")
    rows = list(csv.DictReader(io.StringIO(render_inventory(tmp_path))))
    assert len(rows) == 6
    assert next(r for r in rows if r["path"] == "docs/new.md")["in_navigation"] == "no"
    (tmp_path / "README.md").unlink()
    assert "README.md" not in render_inventory(tmp_path)


def test_inventory_uses_requested_repo_under_a_foreign_git_hook(tmp_path, monkeypatch):
    wanted, foreign = tmp_path / "wanted", tmp_path / "foreign"
    for root, name in ((wanted, "wanted.md"), (foreign, "foreign.md")):
        (root / "docs").mkdir(parents=True)
        (root / "mkdocs.yml").write_text("site_name: Test\n\nnav:\n  - Start: " + name + "\n")
        (root / "docs" / name).write_text("# Example\n")
        _git(root, "init", "-q")
        _git(root, "add", ".")
    foreign_index = foreign / ".git" / "index"
    before = foreign_index.read_bytes()
    monkeypatch.setenv("GIT_DIR", str(foreign / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(foreign))
    monkeypatch.setenv("GIT_INDEX_FILE", str(foreign_index))
    rows = list(csv.DictReader(io.StringIO(render_inventory(wanted))))
    assert [row["path"] for row in rows] == ["docs/wanted.md"]
    assert foreign_index.read_bytes() == before
