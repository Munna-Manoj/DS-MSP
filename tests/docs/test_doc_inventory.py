"""Inventory detects edits, added documents, and publication boundaries."""
import csv
import io
import subprocess

import pytest

from tools.check_doc_inventory import render_inventory

pytestmark = pytest.mark.req("NFR-DOCS-004")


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
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    before = render_inventory(tmp_path)
    rows = {row["path"]: row for row in csv.DictReader(io.StringIO(before))}
    assert len(rows) == 5
    assert rows["docs/index.md"]["in_navigation"] == "yes"
    assert rows["docs/index.md"]["published"] == "yes"
    assert rows["docs/process/guide.md"]["published"] == "no"
    write("docs/index.md", "# Start here\n\nEdited.\n")
    assert render_inventory(tmp_path) != before
    write("docs/new.md", "# Added page\n")
    subprocess.run(["git", "add", "docs/new.md"], cwd=tmp_path, check=True)
    rows = list(csv.DictReader(io.StringIO(render_inventory(tmp_path))))
    assert len(rows) == 6
    assert next(r for r in rows if r["path"] == "docs/new.md")["in_navigation"] == "no"
    (tmp_path / "README.md").unlink()
    assert "README.md" not in render_inventory(tmp_path)
