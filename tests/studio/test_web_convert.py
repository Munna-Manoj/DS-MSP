"""The browser lens converter (web/src/convert, the public Convert page) gives what the Python
converter gives: run in Node on the sample lenses the page offers, for every target model, and
compared with ``convert_from_lensinfo`` run here. It reads a lens.png through its payload chunk
and writes the converted lensinfo byte for byte as ``converted_lensinfo`` does (FR-UI-039)."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ds_msp.io.lens_png import encode_png
from ds_msp.io.lensinfo import decode, with_conversion
from ds_msp.models.registry import model_class

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
SAMPLES = WEB / "public" / "samples"
NODE = shutil.which("node")

pytestmark = pytest.mark.req("FR-UI-039")


def _node(args, cwd=WEB, timeout=600):
    if NODE is None:
        pytest.skip("node is not installed")
    r = subprocess.run([NODE, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode and "ERR_UNKNOWN_FILE_EXTENSION" in r.stderr:
        pytest.skip("this Node cannot read TypeScript")
    return r


def _ts(expr: str, imports: str):
    code = imports + f"\nconsole.log(JSON.stringify({expr}));"
    r = _node(["--input-type=module", "-e", code])
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _imports():
    conv = (WEB / "src" / "convert").as_uri()
    return (f'import {{ readFileSync }} from "node:fs";\n'
            f'import * as li from "{conv}/lensinfo.ts";\n'
            f'const rd = (p) => new Uint8Array(readFileSync(p));')


@pytest.mark.slow
def test_the_browser_converter_matches_the_python_converter(tmp_path):
    """Every sample lens to every model: the same field of view, and median and largest corner
    errors within 0.05 px of Python's; or a lower cost of the same objective, shown by
    evaluating the Python objective at the browser's fit."""
    spec = importlib.util.spec_from_file_location("convert_reference", WEB / "scripts" / "convert_reference.py")
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)
    first = tmp_path / "ref0.json"
    first.write_text(json.dumps(ref_mod.build()))
    ts_json = tmp_path / "ts.json"
    _node(["scripts/verify-convert.mjs", str(first), "--json", str(ts_json)])
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(ref_mod.build(json.loads(ts_json.read_text()))))
    r = _node(["scripts/verify-convert.mjs", str(ref)])
    print(r.stdout)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("| match |") + r.stdout.count("| lower |") == 15


def test_the_browser_reads_a_lens_png_and_writes_the_converted_lensinfo(tmp_path):
    """The page opens lens.png through its dsLi chunk, decodes the views exactly as
    ``decode`` does, and its converted payload equals ``with_conversion``'s byte for byte, also
    for a version-1 file."""
    for src in (SAMPLES / "one_camera_kb.dsl", ROOT / "tests" / "io" / "data" / "lensinfo_v1.dsl"):
        blob = src.read_bytes()
        png = tmp_path / "lens.png"
        png.write_bytes(encode_png(blob, size=300))
        params = [480.5, 481.25, 640.125, 478.0625, 0.61, 1.05]
        got = _ts(
            "(() => { const a = li.readLensFile(rd(" + json.dumps(str(png)) + ")), "
            "b = li.readLensFile(rd(" + json.dumps(str(src)) + ")); "
            "return { same: JSON.stringify([a.poses, a.masks, a.weights]) === JSON.stringify([b.poses, b.masks, b.weights]), "
            "model: a.model, params: a.params, poses: a.poses, weights: a.weights, masks: a.masks, "
            "all: Array.from(li.withConversion(b, 'eucm', " + json.dumps(params) + ", 0.4321, null, 87.25)), "
            "fov: Array.from(li.withConversion(b, 'eucm', " + json.dumps(params) + ", 0.4321, 130, 65.0)) }; })()",
            _imports())
        info = decode(blob)
        assert got["same"] and got["model"] == info.model
        np.testing.assert_allclose(got["params"], info.params, rtol=0, atol=0)
        np.testing.assert_allclose(got["poses"], info.poses, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got["weights"], info.weights, rtol=0, atol=0)
        assert np.array_equal(np.asarray(got["masks"], bool), info.masks)
        eucm = model_class("eucm").from_params(np.asarray(params, float))
        for key, fov, reach in (("all", None, 87.25), ("fov", 130.0, 65.0)):
            want = with_conversion(info, eucm, fit_rms_px=0.4321, max_fov_deg=fov, fit_reach_deg=reach)
            assert bytes(got[key]) == want


def test_the_public_build_offers_the_convert_page():
    """The page is routed at #/convert without a server and has its tab in the top bar."""
    app = (WEB / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "<ConvertPage /> : <ConvertLivePage />" in app
    assert '{tab({ page: "convert" }, "Convert", current === "convert")}' in app
    assert {p.name for p in SAMPLES.glob("*.dsl")} == {
        "one_camera_kb.dsl", "synthetic_190deg_kb.dsl", "stereo_left_radtan.dsl"}


@pytest.mark.req("FR-UI-040")
def test_the_public_build_top_bar_leads_somewhere_from_every_link():
    """Without a server, Studio, Results and Learn all opened the same camera-model page."""
    app = (WEB / "src" / "App.tsx").read_text(encoding="utf-8")
    assert '__HAS_SERVER__ && tab({ page: "runs" }, "Results"' in app
    assert '!__HAS_SERVER__ && tab({ page: "learn" }, "Camera models"' in app
    assert 'href={__HAS_SERVER__ ? href({ page: "runs" }) : DOCS_HOME}' in app
    assert '{__HAS_SERVER__ ? "Studio" : "Lens lab"}' in app
    learn = (WEB / "src" / "learn" / "LearnPage.tsx").read_text(encoding="utf-8")
    assert "Nothing is calibrated on this page." in learn
    assert "../studio-tutorial/" in learn
    from re import MULTILINE, findall
    models = findall(r'^  id: "(\w+)",', (WEB / "src" / "lib" / "cameras.ts").read_text(encoding="utf-8"),
                     MULTILINE)
    words = {5: "Five"}
    assert f"{words[len(models)]} camera models" in learn
