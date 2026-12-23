"""One camera's intrinsics through the same rig job as every other calibration (FR-UI-027,
ADR-0038): a plain folder of photos becomes camera 1, the rig CLI calibrates it, and the result
is listed, previewed undistorted and offered as a starting lens for a later calibration."""
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.core.lie import so3_exp  # noqa: E402
from ds_msp.detect.charuco import BoardSpec  # noqa: E402
from ds_msp.models.radtan import RadTanModel  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402
from tests.rig import _render  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-027")
SEND = {WRITE_HEADER: "1"}
SIZE = (800, 600)
SPEC = BoardSpec(7, 5, 0.05, 0.037, 0.05)


@pytest.fixture(scope="module")
def shots(tmp_path_factory):
    """16 photos of one ChArUco board by one camera, kept directly in one folder."""
    root = tmp_path_factory.mktemp("studio_single")
    folder = root / "shots"
    folder.mkdir()
    model = RadTanModel(620.0, 618.0, 401.3, 297.8, -0.12, 0.03, 0.0005, -0.0003, 0.0)
    tex = _render.board_textures([SPEC])
    rays = _render.pixel_rays(model, SIZE)
    rng = np.random.default_rng(11)
    for fr in range(16):
        T = np.eye(4)
        T[:3, :3] = so3_exp(rng.normal(0, 0.3, 3))
        T[:3, 3] = [rng.uniform(-0.25, -0.1), rng.uniform(-0.15, -0.05), rng.uniform(0.55, 0.8)]
        cv2.imwrite(str(folder / f"{fr:04d}.png"),
                    _render.render(model, SIZE, {0: T}, [SPEC], tex, noise=1.0, rng=rng, rays=rays))
    return root, folder


def _wait(read, done, timeout=240.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        doc = read()
        if done(doc):
            return doc
        time.sleep(0.25)
    raise AssertionError(f"timed out: {doc}")


def test_one_folder_of_photos_is_calibrated_as_one_camera(shots):
    root, folder = shots
    c = TestClient(create_app([str(root)]))
    scan = c.post("/api/photos/scan", headers=SEND, json={"root_path": str(folder)}).json()
    assert scan["number_camera"] == 0 and scan["direct_images"] == 16

    staged = c.post("/api/photos/lineup", headers=SEND,
                    json={"root_path": str(folder), "folders": ["."]})
    assert staged.status_code == 200, staged.text
    cams = staged.json()["root_path"]
    again = c.post("/api/photos/scan", headers=SEND, json={"root_path": cams}).json()
    assert again["number_camera"] == 1 and again["cameras"][0]["images"] == 16
    assert again["lineup"]["cameras"] == [{"camera": "Cam_001", "folder": "."}]

    values = {"root_path": cams, "number_camera": 1, "number_x_square": 7, "number_y_square": 5,
              "length_square": 0.05, "length_marker": 0.037, "square_size": 0.05,
              "camera_models": ["radtan"]}
    started = c.post("/api/jobs", headers=SEND, json={"root": 0, "name": "lens", "values": values})
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["command"].startswith("ds-msp-calibrate-rig --config ")
    done = _wait(lambda: c.get("/api/job", params={"id": job["id"]}).json(),
                 lambda d: d["state"] not in ("queued", "running"))
    assert done["state"] == "done" and done["has_result"], done["log"][-8:]

    runs = c.get("/api/runs").json()
    assert [(r["name"], r["n_cameras"]) for r in runs] == [("lens", 1)]
    assert runs[0]["median_px"] < 0.5
    doc = c.get("/api/run", params={"id": "0:lens"}).json()
    assert doc["summary"]["n_cameras"] == 1
    assert c.get("/api/run/scene", params={"id": "0:lens"}).status_code == 200

    flat = c.get("/api/run/undistorted", params={"id": "0:lens", "cam": 0, "frame": 3})
    assert flat.status_code == 200 and flat.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(flat.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (600, 800, 3)
    assert c.get("/api/run/undistorted", params={"id": "0:lens", "cam": 4, "frame": 0}).status_code in (404, 422)

    cat = c.get("/api/lens/catalog").json()["results"]
    assert [r["name"] for r in cat] == ["lens"]
    lens = cat[0]["cameras"]
    assert len(lens) == 1 and lens[0]["model"] == "radtan" and lens[0]["size"] == [800, 600]
    assert lens[0]["kind"] in ("saved", "file") and lens[0]["index"] == 0


def test_a_saved_intrinsics_record_is_preferred(tmp_path):
    """A result's ``intrinsics.json`` (``ds_msp.intrinsics.v1``) is offered as a saved lens."""
    import json

    from ds_msp.studio.lens_catalog import cameras_of

    (tmp_path / "intrinsics.json").write_text(json.dumps(
        {"schema": "ds_msp.intrinsics.v1", "camera": 0, "model": "kb", "image_size": [640, 480],
         "status": "provisional"}))
    (tmp_path / "intrinsics_cam1.json").write_text(json.dumps({"schema": "other", "camera": 1}))
    rows = cameras_of(tmp_path)
    assert [(r["camera"], r["kind"], r["model"], r["size"]) for r in rows] == [(0, "saved", "kb", [640, 480])]
    assert rows[0]["path"].endswith("intrinsics.json") and rows[0]["status"] == "provisional"


@pytest.mark.req("FR-UI-028")
def test_saved_lenses_carry_the_result_camera_names(tmp_path):
    """The lens catalog names each camera as its result does (FR-RIG-043), so the starting-lens
    list reads "Cam_002", not a bare number, and a result without names gives ``None``."""
    import json

    from ds_msp.studio.lens_catalog import catalog

    for run, names in (("named", {"0": "front_left", "1": "front_right"}), ("plain", None)):
        folder = tmp_path / run
        folder.mkdir()
        for cam in (0, 1):
            (folder / f"intrinsics_cam{cam}.json").write_text(json.dumps(
                {"schema": "ds_msp.intrinsics.v1", "camera": cam, "model": "radtan",
                 "image_size": [640, 480]}))
        report = {"created_utc": "2026-01-01T00:00:00+00:00"}
        if names:
            report["camera_names"] = names
        (folder / "calibration_report.json").write_text(json.dumps(report))
    got = {r["name"]: [(c["camera"], c["name"]) for c in r["cameras"]] for r in catalog([tmp_path])}
    assert got == {"named": [(0, "front_left"), (1, "front_right")], "plain": [(0, None), (1, None)]}
