"""Build-time verification for the published MkDocs Material site.

``mkdocs build --strict`` fails on any broken internal link, missing nav reference, or
mkdocstrings import error -- the mechanical backstop against exactly the "40+ relative
whole-file links that 404 on the real site" class of drift a docs/learn/ audit originally found
by hand (since fixed: every link converted to an absolute, line-anchored GitHub URL). Skipped
(not failed) when the optional ``docs`` dependency group isn't installed or ``mkdocs.yml``
doesn't exist, matching this repo's dataset-gated test convention (``tests/realdata/``).
"""
from html.parser import HTMLParser
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


class _ReadingMarkup(HTMLParser):
    """Find Markdown list markers that leaked into rendered paragraphs."""

    def __init__(self):
        super().__init__()
        self.in_article = False
        self.in_paragraph = False
        self.in_code = False
        self.text = []
        self.errors = []

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.in_article = True
        if self.in_article and tag == "p":
            self.in_paragraph = True
            self.text = []
        if tag == "code":
            self.in_code = True

    def handle_endtag(self, tag):
        if tag == "p" and self.in_paragraph:
            text = "".join(self.text)
            if re.search(r"(?m)^\s*[-*+]\s+\S", text):
                self.errors.append(text[:180])
            self.in_paragraph = False
        if tag == "code":
            self.in_code = False
        if tag == "article":
            self.in_article = False

    def handle_data(self, data):
        if self.in_paragraph and not self.in_code:
            self.text.append(data)


def test_reading_check_detects_collapsed_markdown_lists():
    parser = _ReadingMarkup()
    parser.feed("<article><p><strong>Before you start</strong>\n- Install Python\n"
                "- Install DS-MSP</p></article>")
    assert len(parser.errors) == 1
    valid = _ReadingMarkup()
    valid.feed("<article><p>Before you start</p><ul><li>Install Python</li>"
               "<li>Install DS-MSP</li></ul></article>")
    assert not valid.errors


def _mkdocs_ready() -> bool:
    try:
        import mkdocs  # noqa: F401
    except ImportError:
        return False
    return (ROOT / "mkdocs.yml").exists()


@pytest.mark.skipif(not _mkdocs_ready(),
                    reason="mkdocs not installed (pip install ds-msp[docs]) or mkdocs.yml "
                          "doesn't exist yet")
def test_mkdocs_build_strict(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict",
         "--site-dir", str(tmp_path / "site")],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"mkdocs build --strict failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
    failures = []
    for page in (tmp_path / "site").rglob("*.html"):
        parser = _ReadingMarkup()
        parser.feed(page.read_text(encoding="utf-8"))
        failures.extend(f"{page.relative_to(tmp_path / 'site')}: {text}"
                        for text in parser.errors)
    assert not failures, "Lists collapsed into prose:\n" + "\n".join(failures)
    # The first lesson must ship its teaching figure; a mutable remote URL is insufficient.
    assert (tmp_path / "site/assets/undistort_demo.gif").is_file()



# Traceability: links this suite to the requirement(s) it verifies.
pytestmark = pytest.mark.req("NFR-DOCS-001")
