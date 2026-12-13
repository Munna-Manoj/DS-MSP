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
        self.inline_expressions = []

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.in_article = True
        if self.in_article and tag == "p":
            self.in_paragraph = True
            self.text = []
        if self.in_paragraph and (
            tag == "code" or "arithmatex" in dict(attrs).get("class", "").split()
        ):
            self.inline_expressions.append(self.getpos())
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


@pytest.mark.req("NFR-DOCS-001")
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
    site = tmp_path / "site"
    assert not list(site.rglob("__pycache__"))
    assert not list(site.rglob("*.py[co]"))
    pilots = {
        "learn/01_fisheye_and_camera_models/index.html": "ray",
        "learn/02_double_sphere_model/index.html": "sphere",
        "learn/spherical_and_cylindrical_reprojection/index.html": "ray",
        "how-to/undistort_images/index.html": "ray",
        "studio-tutorial/02-one-camera/index.html": "error",
    }
    failures = []
    for page in (tmp_path / "site").rglob("*.html"):
        parser = _ReadingMarkup()
        html = page.read_text(encoding="utf-8")
        parser.feed(html)
        relative = page.relative_to(tmp_path / "site").as_posix()
        if relative in pilots:
            assert not parser.inline_expressions, (relative, parser.inline_expressions)
            assert f'data-optics="{pilots.pop(relative)}"' in html
            assert "javascripts/optics.js" in html
        failures.extend(f"{page.relative_to(tmp_path / 'site')}: {text}"
                        for text in parser.errors)
    assert not pilots, f"Missing lessons: {pilots}"
    assert not failures, "Lists collapsed into prose:\n" + "\n".join(failures)
    site = tmp_path / "site"
    for name in ("optics.js", "board-lab.js", "stereo-lab.js"):
        assert (site / "javascripts" / name).is_file()
    assert (site / "assets/optics.json").is_file()
    assert (site / "assets/stereo/sweep.json").is_file()
    assert "data-board-lab" in (site / "learn/01_fisheye_and_camera_models/index.html").read_text()
    assert "data-sweep" in (site / "learn/stereo_depth/index.html").read_text()



# Traceability: links this suite to the requirement(s) it verifies.
pytestmark = pytest.mark.req("NFR-DOCS-001")


@pytest.mark.req("NFR-DOCS-001")
def test_photo_inspector_matches_recorded_observations():
    """The teaching data must remain reproducible from the two bundled frames."""
    import json

    import numpy as np

    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from tools.build_optics_examples import build_examples

    saved = json.loads((ROOT / "docs/assets/optics.json").read_text())
    expected = build_examples()
    assert saved["lens"] == expected["lens"]
    for actual, reference in zip(saved["photos"], expected["photos"], strict=True):
        assert actual["file"] == reference["file"]
        photo = ROOT / "assets" / actual["file"]
        assert photo.read_bytes() == (ROOT / actual["file"]).read_bytes()
        assert cv2.imread(str(photo)).shape[:2] == (1080, 1920)
        assert actual["keypoints_2d"] == reference["keypoints_2d"]
        np.testing.assert_allclose(actual["rays"], reference["rays"], atol=1e-12)
        np.testing.assert_allclose(actual["points"], reference["points"], atol=1e-6)
        np.testing.assert_allclose(actual["predicted"], reference["predicted"], atol=1e-5, rtol=0)


@pytest.mark.req("NFR-DOCS-001")
def test_lesson_ray_charts_and_virtual_crop():
    """Check the actual browser transforms on both captures and all 60 corners."""
    import json
    import shutil

    import numpy as np

    from ds_msp.core.pinhole import balanced_pinhole_K

    if not shutil.which("node"):
        pytest.skip("Node is required for the JavaScript geometry check")
    result = subprocess.run(
        ["node", "--input-type=module"], cwd=ROOT, check=True, text=True,
        capture_output=True, input="""
import fs from "node:fs";
const js = fs.readFileSync("docs/javascripts/board-lab.js", "utf8");
const {representation,sourcePixel} = await import("data:text/javascript,"+encodeURIComponent(js));
const {lens,photos} = JSON.parse(fs.readFileSync("docs/assets/optics.json"));
const maxima = {pixel:0, metric:0, source:0, bound:0};
const focal = [];
for (const photo of photos) {
  for (const mode of ["plane","sphere","ellipsoid","cylinder","crop"]) {
    for (const balance of [0,.5,1]) {
      const view = representation(mode,lens,photo,balance,.15,-1,"edges");
      if (mode==="plane") focal.push(view.f);
      photo.points.forEach((point,i) => {
        const uv = view.pixel(photo.rays[i]);
        const sample = sourcePixel(lens,view.surface(...uv));
        maxima.pixel = Math.max(maxima.pixel,Math.hypot(...sample.map((v,k)=>v-photo.keypoints_2d[i][k])));
        const predicted = sourcePixel(lens,point);
        maxima.source = Math.max(maxima.source,Math.hypot(...predicted.map((v,k)=>v-photo.predicted[i][k])));
        if (mode!=="crop") return;
        maxima.bound = Math.max(maxima.bound,...uv.map(v=>Math.abs(v-255.5)));
        const ray = view.surface(...view.pixel(point));
        const z = view.R[2].reduce((s,x,k)=>s+x*point[k],0);
        maxima.metric = Math.max(maxima.metric,Math.hypot(...point.map((x,k)=>ray[k]*z-x)));
      });
    }
  }
}
console.log(JSON.stringify({maxima,focal}));
""")
    values = json.loads(result.stdout)
    errors = values["maxima"]
    assert errors["pixel"] < 1e-9
    assert errors["source"] < 1e-9
    assert errors["metric"] < 1e-12
    assert errors["bound"] <= 255.5 * .85 + 1e-9
    lens = json.loads((ROOT / "test_config.json").read_text())["intrinsics"]
    expected = [balanced_pinhole_K(lens["fx"], lens["fy"], 1920, 1080, b)[0, 0]
                for b in (0., .5, 1.)]
    np.testing.assert_allclose(values["focal"], expected * 2)


@pytest.mark.req("NFR-DOCS-001")
def test_stereo_lesson_overlap_and_maps():
    import json

    import numpy as np

    cv2 = pytest.importorskip("cv2")
    base = ROOT / "docs/assets/stereo"
    lesson = json.loads((base / "sweep.json").read_text())
    assert len(lesson["ranges"]) == 48
    assert [v["count"] for v in lesson["views"]] == [257706, 118925, 55655]
    for view, expected in zip(lesson["views"], (48, 40, 0), strict=True):
        image = cv2.imread(str(base / (view["name"] + "-range.png")))
        assert image.shape == (512, 512, 3)
        assert np.any(image, axis=-1).sum() == view["count"]
        sample = view["samples"][2]
        assert sum(c is not None for c in sample["costs"]) == expected
        for cost, (x, y) in zip(sample["costs"], sample["locations"], strict=True):
            if cost is not None:
                assert 0 <= x <= 511 and 0 <= y <= 511
