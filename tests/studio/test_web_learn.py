"""The public camera-models page: the lens it starts on, the field of view it states, its words,
and the pixel it reports for the picked point, checked by running the page's TypeScript helpers in
Node and, where a component only wires a helper in, by reading its source."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "web"
SRC = WEB / "src"
NODE = shutil.which("node")


def node(code: str):
    """``code`` run as a Node module (it prints one JSON value), read back as JSON."""
    if NODE is None:
        pytest.skip("node is not installed")
    r = subprocess.run([NODE, "--input-type=module", "-e", code], capture_output=True, text=True,
                       timeout=60, cwd=WEB)
    if r.returncode and "ERR_UNKNOWN_FILE_EXTENSION" in r.stderr:
        pytest.skip("this Node cannot read TypeScript")
    if r.returncode and "Cannot find package" in r.stderr:
        pytest.skip("the web dependencies are not installed (npm ci in web/)")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def imp(name: str, module: str) -> str:
    return f"import * as {name} from {json.dumps((SRC / module).as_uri())};"


def src(path: str) -> str:
    return (SRC / path).read_text(encoding="utf-8")


@pytest.mark.req("FR-UI-042")
def test_the_page_starts_on_the_calibrated_sample_lens():
    """The page opened on Double Sphere at f=180, xi 0.30, alpha 0.60 and 640 x 640, values no
    lens has. It now opens on the KB calibration the site ships as a sample."""
    got = node(imp("L", "lib/lenses.ts") + imp("I", "convert/lensinfo.ts") + """
      import { readFileSync } from "node:fs";
      const info = I.readLensFile(new Uint8Array(readFileSync("public/samples/" + L.DEFAULT_LENS.file)));
      const p = L.presetFor(L.DEFAULT_LENS, L.DEFAULT_MODEL_ID);
      console.log(JSON.stringify({ file: L.DEFAULT_LENS.file, model: L.DEFAULT_MODEL_ID, p,
        info: { model: info.model, params: info.params, width: info.width, height: info.height } }));""")
    assert got["file"] == "one_camera_kb.dsl" and got["model"] == got["info"]["model"] == "kb"
    names = ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"]
    assert [got["p"][k] for k in names] == pytest.approx(got["info"]["params"], rel=1e-5, abs=1e-9)
    assert (got["p"]["width"], got["p"]["height"]) == (got["info"]["width"], got["info"]["height"])
    page = src("learn/LearnPage.tsx")
    assert "presetFor(DEFAULT_LENS, DEFAULT_MODEL_ID)" in page and ".defaults" not in page


@pytest.mark.req("FR-UI-042")
def test_every_model_s_preset_is_the_converted_sample_lens():
    """Each model starts from the sample lens converted to it, the converter reference's values."""
    ref = json.loads((SRC / "convert" / "reference.json").read_text(encoding="utf-8"))
    got = node(imp("L", "lib/lenses.ts") + imp("C", "lib/cameras.ts") + """
      console.log(JSON.stringify({ ids: C.CAMERAS.map((m) => m.id),
        lenses: L.LENSES.map((l) => ({ file: l.file, w: l.width, h: l.height, params: l.params })) }));""")
    order = {"kb": ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"],
             "ds": ["fx", "fy", "cx", "cy", "xi", "alpha"], "ucm": ["fx", "fy", "cx", "cy", "alpha"],
             "eucm": ["fx", "fy", "cx", "cy", "alpha", "beta"],
             "radtan": ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]}
    assert sorted(got["ids"]) == sorted(order)
    for lens in got["lenses"]:
        r = ref[lens["file"]]
        assert (lens["w"], lens["h"]) == (r["width"], r["height"])
        for m, keys in order.items():
            assert [lens["params"][m][k] for k in keys] == \
                pytest.approx(r["targets"][m]["params"], rel=1e-5, abs=1e-9), (lens["file"], m)


@pytest.mark.req("FR-UI-042")
def test_the_field_of_view_is_what_the_image_covers():
    """The header said "FOV ≈ 284°", the cone the Double Sphere formula accepts for the slider
    values, not anything a lens images. It now states the angle the image covers."""
    got = node(imp("L", "lib/lenses.ts") + imp("C", "lib/cameras.ts") + imp("V", "lib/lensView.ts") + """
      const lab = (lens, id) => V.fovLabel(V.fieldOfView(C.CAMERA_BY_ID[id], L.presetFor(lens, id)));
      console.log(JSON.stringify([lab(L.LENSES[0], "kb"), lab(L.LENSES[2], "radtan"),
        lab(L.LENSES[1], "radtan"), V.fovLabel(V.fieldOfView(C.CAMERA_BY_ID.ds, C.CAMERA_BY_ID.ds.defaults))]));""")
    assert got[0] == "covers 130° across, 163° corner to corner"
    assert got[1] == "covers 58° across, 65° corner to corner"
    # a pinhole fit of a fisheye folds back past its widest ray: the image circle sits in the frame
    assert got[2].startswith("covers ") and "whole image circle" in got[2]
    assert got[3] == "covers 226° across, 285° image circle"
    page = src("learn/LearnPage.tsx")
    assert "fovLabel(fieldOfView(model, params))" in page and "FOV ≈" not in page
    assert "thetaMaxOf" not in page + src("components/Controls.tsx")


@pytest.mark.req("FR-UI-042")
def test_no_model_is_branded_and_the_labels_are_plain():
    """The Double Sphere card read "WIDE FOV" and its caption "The library's flagship"; the panels
    read "Instrument", "Second-sphere offset", "Sphere mix", "Inside the model - picked ray"."""
    text = "\n".join(src(p) for p in ("lib/cameras.ts", "components/ModelSelector.tsx",
                                      "components/Controls.tsx", "learn/LearnPage.tsx"))
    for word in ("flagship", "wide FOV", "wideFov", "Instrument", "second-sphere offset",
                 "sphere mix", "Inside the model", "captured?", "Watch a 3D world"):
        assert word.lower() not in text.lower(), word
    assert re.search(r"can.t|lacks?", src("lib/cameras.ts").split("export const CAMERAS")[0]) is None
    assert 'symbol: "ξ (xi)", label: "sphere offset"' in src("lib/cameras.ts")


@pytest.mark.req("FR-UI-042")
def test_the_picked_point_has_one_pixel_on_the_whole_page():
    """The 3D label read pixel (415, 284) while the side panel read v 356.4: the panel projected
    the y-up scene point without turning it into the camera's y-down frame, mirroring v about
    cy = 320. Every view now reads the pixel from pickedPixel."""
    got = node(imp("C", "lib/cameras.ts") + imp("V", "lib/lensView.ts") + """
      const ds = C.CAMERA_BY_ID.ds;
      const pp = V.pickedPixel(ds, ds.defaults, [1.3, 0.5, 1.6]);
      console.log(JSON.stringify([pp.u, pp.v, pp.inImage, V.pickedPixel(ds, ds.defaults, [1.3, -0.5, 1.6]).v]));""")
    assert got[0] == pytest.approx(414.53, abs=0.01) and got[1] == pytest.approx(283.64, abs=0.01)
    assert got[2] is True and got[3] == pytest.approx(356.36, abs=0.01)  # the panel's old number
    for f in ("components/Controls.tsx", "components/Viewer3D.tsx", "components/FisheyeImage.tsx"):
        code = src(f)
        assert "pickedPixel(model, params, active)" in code, f
        assert not re.search(r"model\.project\((flipY\()?active", code), f


@pytest.mark.req("FR-UI-042")
def test_the_picked_point_label_moves_off_a_ring_label():
    """The "(415, 284)" label was drawn over the "90°" ring label."""
    got = node(imp("V", "lib/lensView.ts") + """
      const ring = { x: 500, y: 280, w: 40, h: 18 };
      const c = [{ x: 480, y: 270, w: 90, h: 22 }, { x: 480, y: 320, w: 90, h: 22 }];
      console.log(JSON.stringify([V.placeLabel(c, [ring], 640, 640), V.placeLabel(c, [], 640, 640),
        V.placeLabel([{ x: 600, y: 10, w: 90, h: 22 }, { x: 400, y: 10, w: 90, h: 22 }], [], 640, 640)]));""")
    assert got[0]["y"] == 320 and got[1]["y"] == 270 and got[2]["x"] == 400
    assert "placeLabel(" in src("components/FisheyeImage.tsx")


@pytest.mark.req("FR-UI-042")
@pytest.mark.req("NFR-NUM-014")
def test_radtan_unprojects_like_the_library_up_to_the_fold():
    """The page's RadTan port called every pixel valid, so pixels past the fold got rays that do
    not project back and the 3D view drew speckle there. It now has the library's check, and
    both converge near the fold (the fisheye's left edge, 64 deg off axis, was rejected)."""
    import numpy as np

    from ds_msp.models.radtan_math import radtan_unproject
    got = node(imp("L", "lib/lenses.ts") + imp("C", "lib/cameras.ts") + """
      const p = L.presetFor(L.LENSES[0], "radtan");
      const out = [];
      for (let j = 0; j <= 30; j++) for (let i = 0; i <= 40; i++) {
        const u = (i / 40) * p.width, v = (j / 30) * p.height;
        const r = C.CAMERA_BY_ID.radtan.unproject(u, v, p);
        out.push([u, v, r.valid, ...r.ray]);
      }
      console.log(JSON.stringify({ p, out }));""")
    p, out = got["p"], np.array(got["out"], dtype=float)
    rays, valid = radtan_unproject(out[:, :2], *[p[k] for k in
                                                 ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3")])
    assert (out[:, 2] == valid).all()
    assert 0 < valid.sum() < len(valid)  # the fisheye's corners lie past the fold
    assert np.abs(out[valid, 3:] - rays[valid]).max() < 1e-9
    left = out[(out[:, 0] == 0) & (np.abs(out[:, 1] - p["cy"]) < p["height"] / 60)]
    assert left[:, 2].all()


@pytest.mark.req("FR-UI-042")
def test_a_double_sphere_fit_that_is_ucm_says_so():
    """UCM and Double Sphere showed the same picture for the fisheye with no word why: its best
    Double Sphere fit has xi = 0.0012, and Double Sphere with xi = 0 is the Unified model."""
    got = node(imp("L", "lib/lenses.ts") + """
      const n = (i, m) => L.sameAsUcm(L.LENSES[i], m);
      console.log(JSON.stringify([n(0, "ds"), n(0, "ucm"), n(0, "kb"), n(1, "ds"), n(2, "ds")]));""")
    assert got[0] == got[1] and "ξ = 0.0012" in got[0] and "Unified model" in got[0]
    assert got[2] is None and got[3] is None  # the wide fisheye's fit has xi = 0.31
    assert got[4] is not None
    assert "sameAsUcm(lens, model.id)" in src("learn/LearnPage.tsx")


@pytest.mark.req("FR-UI-042")
def test_the_3d_labels_do_not_sit_on_one_spot():
    """With the ball's old start the ray to it pointed 8 deg off the line of sight, so the camera
    centre, bearing and pixel labels were drawn on top of each other."""
    import numpy as np
    got = node(imp("V", "lib/lensView.ts") + "console.log(JSON.stringify([V.VIEW_FROM, V.BALL_START]));")
    view, ball = (np.array(x, float) for x in got)
    cos = view @ ball / np.linalg.norm(view) / np.linalg.norm(ball)
    assert np.degrees(np.arccos(cos)) > 45
    old = np.array([1.3, 0.5, 1.6])
    assert np.degrees(np.arccos(view @ old / np.linalg.norm(view) / np.linalg.norm(old))) < 10
    assert ball[2] > 0 and ball @ (view - ball) > 0  # in front of the camera, on the side seen
    v3 = src("components/Viewer3D.tsx")
    assert "position: VIEW_FROM" in v3 and "useState<Vec3>(BALL_START)" in src("learn/LearnPage.tsx")
    # one label for the bearing and its sphere landing; the centre's label sits below its point
    assert 's !== "sphere" && pixel' in v3 and "<Tag p={[0, 0, 0]} dy={20}>camera centre O</Tag>" in v3


@pytest.mark.req("FR-UI-042")
def test_the_lens_cards_fit_one_line():
    """"KB, synthetic, 1280 x 960" (25 characters) wrapped to two lines in its card at 1400 px;
    "RadTan, 1824 x 1376" (19) fits on one."""
    got = node(imp("L", "lib/lenses.ts") + "console.log(JSON.stringify(L.LENSES.map((l) => [l.label, l.sub])));")
    assert all(len(sub) <= 19 and len(label) <= 19 for label, sub in got), got


@pytest.mark.req("FR-UI-042")
def test_the_drag_handles_sit_on_the_ball():
    """The handles were attached to drei's wrapper group at the origin: they sat on the camera
    centre, and dragging them moved the group while the ball's own position, which the page
    reads, stayed put, so the pixel readout never changed."""
    v3 = src("components/Viewer3D.tsx")
    target = v3[v3.index("function Target("):v3.index("function Rig(")]
    assert "<TransformControls\n      object={ref" in target
    assert "onActiveChange([p.position.x, p.position.y, p.position.z])" in target
