"""Protect the reviewed board-only samples and check the geometry shown in the lesson."""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ds_msp.models import KannalaBrandtModel

ASSETS = Path(__file__).resolve().parents[2] / "docs/assets/edge-board"


@pytest.mark.req("NFR-DOCS-001")
def test_board_interiors():
    # Lock the entire reviewed PNG, including transparent RGB and metadata.
    approved = {
        "a.png": "04248e0ee51e6b8964b8ca8a9666f6470c63c5693d9e476b073e8903947d8b9f",
        "b.png": "c2b7c4ee5da17696932430a362fee350700b2efa2aa46a5afc016c789dc54a25",
    }
    views = json.loads((ASSETS / "views.json").read_text())
    assert [v["pic"] for v in views] == list(approved)
    for name, digest in approved.items():
        assert hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() == digest


@pytest.mark.req("NFR-DOCS-001")
def test_h190_correspondences():
    cv = pytest.importorskip("cv2")
    views = json.loads((ASSETS / "views.json").read_text())
    assert [(v["idx"], len(v["rows"]), v["n"]) for v in views] == [(84, 19, 17), (107, 26, 21)]
    for v in views:
        rows = v["rows"]

        def field(key):
            return np.array([row[key] for row in rows])

        x, y, w, h = v["crop"]
        pixels = cv.imread(str(ASSETS / v["pic"]), cv.IMREAD_UNCHANGED)
        assert pixels.shape == (h, w, 4)
        assert not pixels[pixels[:, :, 3] == 0].any()
        uv = field("uv")
        u, t = np.rint(uv - [x, y]).astype(int).T
        assert (pixels[t, u, 3] == 255).all()
        K = np.array(v["K"])
        plane = cv.fisheye.undistortPoints(uv[None], K, np.zeros(4))[0]
        np.testing.assert_allclose(plane, field("plane"))
        trial = KannalaBrandtModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0, 0, 0, 0)
        np.testing.assert_allclose(trial.unproject(uv)[0], field("same"))
        # Only forward rays have an intersection with the normalized Z = 1 plane.
        rays = field("same")
        forward = rays[:, 2] > 0
        assert forward.sum() == len(rows) - int(v["idx"] == 84)
        np.testing.assert_allclose(plane[forward], rays[forward, :2] / rays[forward, 2:])
        # Invert the same plane-to-texture map used in the viewer. Both masked
        # crops lie entirely in the positive quadrant of the trial image.
        assert x > K[0, 2] and y > K[1, 2]
        xy = plane[forward]
        radius = np.linalg.norm(xy, axis=1, keepdims=True)
        assert radius.max() < 96
        offset = xy * np.arctan(radius) / radius
        source = offset * K.diagonal()[:2] + K[:2, 2]
        np.testing.assert_allclose(source, uv[forward], atol=1e-8, rtol=0)
        assert v["cond"] > 1_000_000
        seed, valid = KannalaBrandtModel(*v["init"]).unproject(uv)
        np.testing.assert_array_equal(valid & (seed[:, 2] > 1e-6), field("front"))
        assert field("front").sum() == v["n"]
        model = KannalaBrandtModel(*v["params"])
        # A physical board is affine, so its largest depth occurs at a vertex.
        scene = (ASSETS / "scene.js").read_text()
        unit = float(re.search(r"const unit = ([0-9.]+)", scene)[1])
        board = np.array([[x, y, 0] for x in (-0.1, 0.6) for y in (-0.1, 0.6)])
        depths = (board @ np.array(v["R"]).T + v["t"])[:, 2]
        assert depths.max() < unit
        np.testing.assert_allclose(unit * xy, rays[forward, :2] * (unit / rays[forward, 2:]))
        xyz = field("local") @ np.array(v["R"]).T + v["t"]
        np.testing.assert_allclose(xyz, field("xyz"))
        np.testing.assert_allclose(model.unproject(uv)[0], field("ray"))
        predicted, valid = model.project(xyz)
        assert valid.all()
        np.testing.assert_allclose(np.linalg.norm(predicted - uv, axis=1), field("err"))

        # The fitted and trial lens may place a pixel on opposite sides of 90°.
        fitted = field("ray")
        positive = fitted[:, 2] > 0
        assert positive.sum() == {84: 17, 107: 21}[v["idx"]]
        np.testing.assert_array_equal(positive, xyz[:, 2] > 0)
        fitted_plane = fitted[positive] / fitted[positive, 2:]
        assert np.linalg.norm(fitted_plane[:, :2], axis=1).max() < 96
        recovered, valid = model.project(fitted_plane)
        assert valid.all()
        np.testing.assert_allclose(recovered, uv[positive], atol=1e-7, rtol=0)
        tilt = np.rad2deg(np.arccos(abs(v["R"][2][2])))
        assert tilt == pytest.approx({84: 78.23, 107: 85.28}[v["idx"]], abs=0.005)


@pytest.mark.req("NFR-DOCS-001")
def test_h190_forward_boundary():
    """Check the visible depth split without using the saved board pose for inversion."""
    for view in json.loads((ASSETS / "views.json").read_text()):
        fx, fy, cx, cy, *k = view["params"]
        theta = np.pi / 2
        # The angular polynomial must increase up to 90 degrees. Check roots
        # of its derivative in squared angle, whose constant coefficient is 1.
        derivative = [1, *(c * (3 + 2 * j) for j, c in enumerate(k))]
        roots = np.polynomial.polynomial.polyroots(derivative)
        assert not any(abs(r.imag) < 1e-8 and 0 < r.real <= theta**2 for r in roots)
        horizon = theta + sum(c * theta ** (3 + 2 * j) for j, c in enumerate(k))
        pixels = np.array([r["uv"] for r in view["rows"]])
        points = np.array([r["xyz"] for r in view["rows"]])
        radius = np.linalg.norm((pixels - [cx, cy]) / [fx, fy], axis=1)
        assert (points[:, :2] > 0).all()
        np.testing.assert_array_equal(radius > horizon, points[:, 2] < 0)
        # Any forward-only prediction misses the outermost measurement by
        # at least this many pixels, even before imposing board rigidity.
        assert min(fx, fy) * (radius.max() - horizon) > {84: 75, 107: 55}[view["idx"]]


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.skipif(not shutil.which("node"), reason="Browser geometry requires Node")
def test_h190_free_rotation(tmp_path):
    """A vertical drag must continue through both poles without changing radius."""
    shutil.copyfile(ASSETS / "three-r169.js", tmp_path / "three-r169.mjs")
    module = (ASSETS / "navigation.js").read_text().replace("three-r169.js", "three-r169.mjs")
    (tmp_path / "navigation.mjs").write_text(module)
    subprocess.run(
        ["node", "--input-type=module"], cwd=tmp_path, check=True, text=True,
        input="""
import assert from 'node:assert/strict';
import { PerspectiveCamera } from './three-r169.mjs';
import { navigation } from './navigation.mjs';

const handlers = {};
const element = {
  clientHeight: 400, classList: {add(){},remove(){}}, querySelector(){return this},
  setPointerCapture(){}, addEventListener(type, fn){handlers[type]=fn}
};
const camera = new PerspectiveCamera(39, 1, .01, 600);
camera.up.set(0,0,1);
camera.position.set(0,-3,0);
const controls = navigation(element,camera,()=>{});
controls.update();
const initial = camera.quaternion.clone();
function pointer(type,y) {
  handlers[type]({target:element,button:0,buttons:1,pointerId:1,clientX:0,clientY:y});
}
pointer('pointerdown',0);
for(let i=1;i<=16;i++){
  const last = camera.quaternion.clone();
  pointer('pointermove',i*50);
  assert.ok(Math.abs(last.angleTo(camera.quaternion)-Math.PI/8)<1e-6);
  assert.ok(Math.abs(camera.position.distanceTo(controls.target)-3)<1e-8);
}
pointer('pointerup',800);
assert.ok(initial.angleTo(camera.quaternion)<1e-6);
handlers.wheel({deltaY:-100,deltaMode:0,preventDefault(){}});
assert.ok(camera.position.length()<3);
handlers.wheel({deltaY:100,deltaMode:0,preventDefault(){}});
assert.ok(Math.abs(camera.position.length()-3)<1e-8);
""",
    )


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.skipif(not shutil.which("node"), reason="Canvas geometry requires Node")
def test_section_only_points_to_a_real_offscreen_intersection():
    """At and beyond 90 degrees there is no forward hit, even off screen."""
    source = (ASSETS / "scene.js").read_text()
    draw = source[source.index("function section()"):source.index("const wsmall")]
    subprocess.run(["node", "--input-type=module"], check=True, text=True, input=draw + """
import assert from 'node:assert/strict';
const red='red', gold='gold', teal='teal', measured=false, wsmall=()=>false;
const ctx=()=>[{fillRect(){},beginPath(){},arc(){},stroke(){},setLineDash(){}},600,315];
const $=()=>({}), fmt=String, text=()=>{};
let simAngle, segments, dots;
function line(g,a,b,color){ if(color===red) segments++; }
function dot(g,x,y,r,color){ if(color===red) dots++; }
for (const [angle,lines,points] of [[30,1,1],[89,3,0],[90,1,0],[95,1,0]]) {
  simAngle=angle;
  segments=dots=0;
  section();
  assert.deepEqual([segments,dots],[lines,points],String(angle));
}
""")
