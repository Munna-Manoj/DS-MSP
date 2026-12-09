"""The browser lens converter (web/src/convert, the public Convert page) gives what the Python
converter gives: run in Node on the sample lenses the page offers, for every target model, and
compared with ``convert_from_lensinfo`` run here. It reads a lens.png through its payload chunk
and writes the converted lensinfo byte for byte as ``converted_lensinfo`` does (FR-UI-039)."""
import importlib.util
import json
import re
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


# ------------------------------------------------------------------ a first visit (FR-UI-041)
def _words():
    return (WEB / "src" / "convert" / "words.ts").as_uri()


@pytest.mark.req("FR-UI-041")
def test_every_example_lens_downloads_as_a_lens_png_that_opens_as_its_dsl():
    """A visitor with no files downloads an example's lens.png and drops it back in: each example
    the page lists has a lens.png whose payload is its lensinfo.dsl byte for byte, and the page
    reads the picture as it reads the .dsl."""
    from ds_msp.io.lens_png import decode_png

    ids = _ts("w.SAMPLES.map((s) => s.id)", f'import * as w from "{_words()}";')
    assert ids == ["one_camera_kb", "synthetic_190deg_kb", "stereo_left_radtan"]
    for i in ids:
        png, dsl = SAMPLES / f"{i}.png", SAMPLES / f"{i}.dsl"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert decode_png(png.read_bytes()) == dsl.read_bytes(), i
        got = _ts(
            "(() => { const a = li.readLensFile(rd(" + json.dumps(str(png)) + ")), "
            "b = li.readLensFile(rd(" + json.dumps(str(dsl)) + ")); "
            "return JSON.stringify([a.model, a.params, a.width, a.height, a.poses, a.masks, a.weights]) === "
            "JSON.stringify([b.model, b.params, b.width, b.height, b.poses, b.masks, b.weights]); })()",
            _imports())
        assert got is True, i


# Lens-only conversions the "Type a camera model" card runs: the KB example (the one_camera
# calibration), and a Double Sphere lens.
_KB = [995.41, 995.406, 1276.42, 875.208, 0.239476, -0.0278772, -0.088919, 0.0284774]
_DS = [632.176, 632.039, 643.044, 478.168, 0.305746, 0.697112]
_TYPED_CASES = [("kb", _KB, "eucm", 2592, 1800), ("kb", _KB, "ds", 2592, 1800),
                ("ds", _DS, "kb", 1280, 960), ("kb", _KB, "ucm", 2592, 1800),
                ("kb", _KB, "radtan", 2592, 1800)]
_TYPED_TOL_PX = 0.05


@pytest.mark.req("FR-UI-041")
def test_a_typed_model_converts_as_the_python_converter():
    """``convertModel`` (the typed-model card) against ``ds_msp.convert(model, Target, width=,
    height=)``: median, RMS and largest error over the same 2000-point evaluation grid within
    0.05 px, on the same number of points, and the 95th percentile the page shows is NumPy's.
    The random restarts use a different generator, so the parameters are compared through the
    errors they give rather than digit by digit."""
    import ds_msp

    fit = (WEB / "src" / "convert" / "fit.ts").as_uri()
    got = _ts("C.map(([s, p, t, w, h]) => f.convertModel(s, p, t, w, h)).map((c) => ({ params: c.params, r: c.report, "
              "e: Array.from(c.errors).filter(Number.isFinite) }))",
              f'import * as f from "{fit}";\nconst C = {json.dumps(_TYPED_CASES)};')
    rows = []
    for (s, p, t, w, h), g in zip(_TYPED_CASES, got):
        model, rep = ds_msp.convert(model_class(s).from_params(np.asarray(p, float)), model_class(t), width=w, height=h)
        r = g["r"]
        rows.append(f"{s}->{t}: median {rep['median_px']:.4f}/{r['median_px']:.4f} rms {rep['rms_px']:.4f}/"
                    f"{r['rms_px']:.4f} max {rep['max_px']:.4f}/{r['max_px']:.4f} px (python/browser)")
        assert r["n_target_valid"] == rep["n_target_valid"] and r["n_forward"] == rep["n_forward"], rows[-1]
        for k in ("median_px", "rms_px", "max_px"):
            assert abs(r[k] - rep[k]) <= _TYPED_TOL_PX, rows[-1]
        assert r["p95_px"] == pytest.approx(float(np.percentile(g["e"], 95)), abs=1e-9)
        assert abs(r["fov_covered_deg"] - rep["fov_covered_deg"]) < 1e-6
        assert len(g["params"]) == len(model.params)
    print("\n".join(rows))


@pytest.mark.req("FR-UI-041")
def test_a_first_visit_has_three_starts_and_waits_for_a_target():
    """The page opened on a drop circle and three unexplained buttons, and converted any lens to
    DS at once on a fixed 0 to 2 px colour scale. Now it says what a lens file is, offers three
    cards, converts only once a target is picked, and colours by the run's own 95%."""
    w = _ts("[w.INTRO, w.errorScale(9.994), w.errorScale(0.3), w.errorScale(0.0413), w.errorScale(null), "
            "w.resultLine('Double Sphere', 4.2222, 9.9939, 'corners'), w.px(0.000412)]",
            f'import * as w from "{_words()}";')
    intro, s10, s05, s005, s_none, line, small = w
    for part in ("lens.png", "lensinfo.dsl", "calibration saves", "another camera model", "without re-taking photos"):
        assert part in intro
    assert (s10, s05, s005, s_none) == (10, 0.5, 0.05, 1)
    assert line == ("With Double Sphere, half of the board corners land within 4.2 px of where this lens puts "
                    "them, and 95% within 10 px.")
    assert small == "0.00041"
    page = (WEB / "src" / "convert" / "ConvertLivePage.tsx").read_text(encoding="utf-8")
    for card in ('"Try an example lens"', '"Open your own lens file"', '"Type a camera model"'):
        assert card in page
    assert ">Download lens.png</a>" in page and ">Open it here</button>" in page
    assert "useState<ModelId | null>(null)" in page and "if (!info || !target) return;" in page
    assert "errColor(e, scale)" in page and "e / 2" not in page
    assert "convertModel(source, p, target, W, H)" in page
    words = (WEB / "src" / "convert" / "words.ts").read_text(encoding="utf-8") + page
    assert not re.search(r"can't|cannot fit|lacks", words)


# ------------------------------------------------------------------ screenshots of a lens.png
def _qr_imports():
    conv = (WEB / "src" / "convert").as_uri()
    return (f'import {{ readFileSync }} from "node:fs";\n'
            f'import * as q from "{conv}/lensqr.ts";\n'
            f'import * as li from "{conv}/lensinfo.ts";\n'
            f'const rd = (p) => new Uint8Array(readFileSync(p));\n'
            f'const px = (p, w, h) => async () => ({{ data: rd(p), width: w, height: h }});\n'
            f'const same = (a, b) => JSON.stringify([a.model, a.params, a.width, a.height, a.poses, a.masks, a.weights]) ===\n'
            f'  JSON.stringify([b.model, b.params, b.width, b.height, b.poses, b.masks, b.weights]);')


def _rgba(img, path):
    import cv2

    cv2.cvtColor(img, cv2.COLOR_BGR2RGBA).tofile(path)
    return str(path), img.shape[1], img.shape[0]


def _read_lens(path, pixels):
    """``readLens`` on the file at ``path``, its pixels given as an RGBA dump: how it was read,
    and whether the lens equals the fisheye example's lensinfo.dsl."""
    r = _node(["--input-type=module", "-e", _qr_imports() + f"""
      const dsl = li.decode(rd({json.dumps(str(SAMPLES / "one_camera_kb.dsl"))}));
      q.readLens(rd({json.dumps(str(path))}), px(...{json.dumps(pixels)}))
        .then((r) => console.log(JSON.stringify({{ via: r.via, same: same(r.info, dsl) }})),
              (e) => console.log(JSON.stringify({{ error: e.message }})));"""])
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.req("FR-UI-041")
def test_a_screenshot_of_the_example_lens_png_opens_as_the_same_lens(tmp_path):
    """The page read a lens.png only through its PNG chunk, so a screenshot of one (the case its
    QR codes exist for) was refused. The fisheye example now comes as its shareable lens.png and
    as a 70% screenshot of it with no chunk; the page reads the screenshot, and a JPEG of it,
    through the QR codes, to the lens the .dsl holds."""
    import cv2

    from ds_msp.io.lens_png import CHUNK, _png_get_chunk, decode_png

    shot_id = _ts("w.SAMPLES.find((s) => s.shot).shot", f'import * as w from "{_words()}";')
    png, shot, dsl = SAMPLES / "one_camera_kb.png", SAMPLES / f"{shot_id}.png", SAMPLES / "one_camera_kb.dsl"
    assert _png_get_chunk(shot.read_bytes(), CHUNK) is None            # the file data is gone
    assert decode_png(shot.read_bytes()) == decode_png(png.read_bytes()) == dsl.read_bytes()

    full, small = cv2.imread(str(png)), cv2.imread(str(shot))
    assert small.shape[1] < 0.75 * full.shape[1]
    jpg = tmp_path / "shot.jpg"
    cv2.imwrite(str(jpg), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    got = {
        "png": _read_lens(png, _rgba(full, tmp_path / "png.rgba")),
        "shot": _read_lens(shot, _rgba(small, tmp_path / "shot.rgba")),
        "jpg": _read_lens(jpg, _rgba(cv2.imread(str(jpg)), tmp_path / "jpg.rgba")),
    }
    assert got == {"png": {"via": "chunk", "same": True}, "shot": {"via": "qr", "same": True},
                   "jpg": {"via": "qr", "same": True}}


@pytest.mark.req("FR-UI-041")
def test_a_picture_without_codes_is_refused_with_what_to_open_instead(tmp_path):
    """A picture that is not a lens.png gives an error that says what to open, not a lens."""
    import cv2

    from ds_msp.io.lens_png import encode_png

    art = encode_png((SAMPLES / "one_camera_kb.dsl").read_bytes())          # art only: no codes
    img = cv2.imdecode(np.frombuffer(art, np.uint8), cv2.IMREAD_COLOR)
    f = tmp_path / "art.jpg"
    cv2.imwrite(str(f), img)                                              # a JPEG keeps no chunk
    got = _read_lens(f, _rgba(cv2.imread(str(f)), tmp_path / "art.rgba"))
    assert "no lens found" in got["error"] and "--qr" in got["error"]


@pytest.mark.req("FR-UI-041")
def test_the_browser_rebuilds_one_missing_code_per_parity_group():
    """``assemble`` is ``lens_png._assemble``: one unreadable code among the even data parts and
    one among the odd ones are rebuilt from the two XOR parity codes; two in one group are not."""
    import base64

    from ds_msp.io.lens_png import NQR, _chunks

    blob = (SAMPLES / "one_camera_kb.dsl").read_bytes()
    ch, pad = _chunks(blob)
    texts = [f"DSL{i}{NQR}{pad:02X}" + base64.b32encode(c).decode().rstrip("=") for i, c in enumerate(ch)]
    got = _ts("[[2, 5], [2, 4], []].map((drop) => { const m = new Map(); T.forEach((t, i) => { "
              "if (!drop.includes(i)) { const p = q.parseCode(t); m.set(p[0], p[1]); } }); "
              "const a = q.assemble(m); return a ? Array.from(a) : null; })",
              _qr_imports() + f"\nconst T = {json.dumps(texts)};")
    assert got[0] == list(blob) and got[2] == list(blob)
    assert got[1] is None


@pytest.mark.req("FR-UI-041")
def test_the_page_opens_any_picture_and_says_how_it_was_read():
    page = (WEB / "src" / "convert" / "ConvertLivePage.tsx").read_text(encoding="utf-8")
    assert "readLens(bytes, pixelsOf)" in page and "readLensFile(" not in page
    assert 'accept=".dsl,.png,.jpg,.jpeg"' in page
    assert "<SharePair onSample={onSample} />" in page and 'data-testid="read-via"' in page
    via = _ts("w.READ_VIA", f'import * as w from "{_words()}";')
    assert set(via) == {"dsl", "chunk", "qr"} and "QR codes" in via["qr"]
    pkg = json.loads((WEB / "package.json").read_text(encoding="utf-8"))
    assert pkg["dependencies"]["jsqr"] == "1.4.0"                         # pinned: it decodes pixels
