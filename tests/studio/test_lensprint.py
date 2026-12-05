"""Studio shows each camera's lens fingerprint (lensinfo + lens.png), opens an uploaded .dsl,
lens.png or QR screenshot, and converts it to another model with ``ds-msp convert`` without
writing into the result folder (FR-UI-038)."""
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.io.lens_png import encode_png  # noqa: E402
from ds_msp.io.lensinfo import build_lensinfo, decode, rodrigues  # noqa: E402
from ds_msp.models.kb import KannalaBrandtModel  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-038")
SEND = {WRITE_HEADER: "1"}
RAW = {**SEND, "content-type": "application/octet-stream"}
W, H = 1280, 960


def _lens_blob(seed=0, n_views=60):
    f = np.hypot(W, H) / 2 / np.radians(95)
    kb = KannalaBrandtModel(f, f, W / 2 + 3, H / 2 - 2, 0.02, -0.01, 0.003, -0.0005)
    rng = np.random.default_rng(seed)
    g = np.mgrid[0:6, 0:6].reshape(2, -1).T * 0.06
    Xb = np.c_[g, np.zeros(len(g))]
    XS, VS, P = [], [], []
    while len(XS) < n_views:
        th = np.arccos(1 - rng.uniform() * (1 - np.cos(np.radians(85))))
        ph = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(0.4, 0.9)
        c = d * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        r = rng.normal(0, 0.3, 3)
        t = c - rodrigues(r) @ Xb.mean(0)
        uv, ok = kb.project(Xb @ rodrigues(r).T + t)
        v = np.asarray(ok, bool) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if v.sum() >= 8:
            XS.append(Xb)
            VS.append(v)
            P.append((r, t))
    return build_lensinfo(kb, XS, VS, P, W, H, robust_scale=0.31)


@pytest.fixture()
def studio(tmp_path):
    run = tmp_path / "rig_run"
    (run / "lensinfo").mkdir(parents=True)
    (run / "calibration_report.json").write_text("{}")
    blob = _lens_blob()
    (run / "lensinfo" / "Cam_000.dsl").write_bytes(blob)
    (run / "lensinfo" / "Cam_000.png").write_bytes(encode_png(blob))
    return run, blob, TestClient(create_app([str(tmp_path)]))


def test_result_lists_each_camera_with_what_its_export_holds(studio):
    run, blob, c = studio
    doc = c.get("/api/run/lensinfo", params={"id": "0:rig_run"}).json()
    (row,) = doc["cameras"]
    assert row["camera"] == "0" and row["dsl"] == "lensinfo/Cam_000.dsl"
    assert row["png"] == "lensinfo/Cam_000.png"
    assert row["model"] == "kb" and row["bytes"] == len(blob) <= 1024
    assert row["param_names"][:4] == ["fx", "fy", "cx", "cy"] and len(row["params"]) == 8
    assert row["n_views"] == len(decode(blob).poses) and row["n_corners"] > 0
    assert abs(row["noise_px"] - 0.31) < 1e-3 and 40 < row["reach_deg"] < 95
    files = c.get("/api/run/lensinfo-file", params={"id": "0:rig_run", "path": row["dsl"]})
    assert files.status_code == 200 and files.content == blob


def test_only_lensinfo_files_are_served(studio):
    run, _blob, c = studio
    (run / "secret.txt").write_text("no")
    for path in ("secret.txt", "../rig_run/secret.txt", "calibration_report.json"):
        r = c.get("/api/run/lensinfo-file", params={"id": "0:rig_run", "path": path})
        assert r.status_code == 404


@pytest.mark.parametrize("kind", ["dsl", "png", "qr_screenshot"])
def test_an_uploaded_export_or_qr_screenshot_opens(studio, kind):
    _run, blob, c = studio
    if kind == "dsl":
        data = blob
    elif kind == "png":
        data = encode_png(blob)
    else:  # a 0.7x screenshot of the shareable picture, saved as JPEG
        img = cv2.imdecode(np.frombuffer(encode_png(blob, qr=True), np.uint8), cv2.IMREAD_COLOR)
        shot = cv2.resize(img, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        data = cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
    doc = c.post("/api/lensinfo/open", content=data, headers=RAW).json()
    assert doc["bytes"] == len(blob) and doc["model"] == "kb"
    assert c.get("/api/lensinfo/file", params={"key": doc["key"]}).content == blob


def test_a_screenshot_without_codes_is_refused_with_the_reason(studio):
    _run, blob, c = studio
    img = cv2.imdecode(np.frombuffer(encode_png(blob), np.uint8), cv2.IMREAD_COLOR)
    data = cv2.imencode(".jpg", img)[1].tobytes()
    r = c.post("/api/lensinfo/open", content=data, headers=RAW)
    assert r.status_code == 422 and "--qr" in r.json()["detail"]
    r = c.post("/api/lensinfo/open", content=b"not a lens", headers=RAW)
    assert r.status_code == 422


def test_pictures_carry_the_payload_and_the_shareable_one_has_codes(studio):
    from ds_msp.io.lens_png import decode_image, decode_png

    _run, blob, c = studio
    key = c.get("/api/run/lensinfo", params={"id": "0:rig_run"}).json()["cameras"][0]["key"]
    art = c.get("/api/lensinfo/picture", params={"key": key}).content
    share = c.get("/api/lensinfo/picture", params={"key": key, "qr": 1, "download": 1})
    assert decode_png(art) == blob
    assert 'filename="lens_share.png"' in share.headers["content-disposition"]
    assert decode_image(cv2.imdecode(np.frombuffer(share.content, np.uint8), 1)) == blob


def test_convert_runs_the_command_and_leaves_the_result_unchanged(studio):
    run, _blob, c = studio
    before = sorted(p.relative_to(run).as_posix() for p in run.rglob("*"))
    key = c.get("/api/run/lensinfo", params={"id": "0:rig_run"}).json()["cameras"][0]["key"]
    doc = c.post("/api/lensinfo/convert", json={"key": key, "target": "eucm"}, headers=SEND).json()
    assert doc["model"] == "eucm" and doc["source_model"] == "kb"
    assert doc["param_names"] == ["fx", "fy", "cx", "cy", "alpha", "beta"]
    assert len(doc["params"]) == 6 and doc["report"]["n_views"] > 10
    # the panel shows the converter's notes: a parameter at a bound, a fit stopped on its cap
    assert {"at_bounds", "hit_max_nfev", "max_nfev", "notes"} <= doc["report"].keys()
    assert isinstance(doc["report"]["notes"], list)
    assert doc["command"][:2] == ["ds-msp", "convert"]
    js = c.get("/api/lensinfo/converted", params={"result": doc["result"], "format": "json"})
    assert json.loads(js.content)["params"] == doc["params"]
    yml = c.get("/api/lensinfo/converted", params={"result": doc["result"], "format": "yaml"})
    assert b"eucm" in yml.content.lower() and "camchain_eucm.yaml" in yml.headers["content-disposition"]
    assert sorted(p.relative_to(run).as_posix() for p in run.rglob("*")) == before


def test_unknown_target_and_read_only_studio_are_refused(studio, tmp_path):
    _run, blob, c = studio
    key = c.post("/api/lensinfo/open", content=blob, headers=RAW).json()["key"]
    r = c.post("/api/lensinfo/convert", json={"key": key, "target": "fisheye9"}, headers=SEND)
    assert r.status_code == 422
    ro = TestClient(create_app([str(tmp_path)], read_only=True))
    key = ro.post("/api/lensinfo/open", content=blob, headers=RAW).json()["key"]
    assert ro.get("/api/lensinfo/targets").json()["convert"] is False
    assert ro.post("/api/lensinfo/convert", json={"key": key, "target": "ds"},
                   headers=SEND).status_code == 403


def test_writes_need_the_studio_page_header(studio):
    _run, blob, c = studio
    assert c.post("/api/lensinfo/open", content=blob,
                  headers={"content-type": "application/octet-stream"}).status_code == 403


def test_targets_say_which_models_are_pinhole(studio):
    _run, _blob, c = studio
    rows = {t["name"]: t for t in c.get("/api/lensinfo/targets").json()["targets"]}
    assert rows["radtan"]["perspective"] is True
    assert not any(rows[n]["perspective"] for n in ("ds", "eucm", "ucm", "kb"))


def test_fisheye_to_pinhole_reports_the_field_of_view(studio):
    """The wide test lens converted to RadTan: the report says what field of view was fitted
    and what was left out, and a field of view the user picks is passed to the command."""
    _run, blob, c = studio
    key = c.post("/api/lensinfo/open", content=blob, headers=RAW).json()["key"]
    doc = c.post("/api/lensinfo/convert", json={"key": key, "target": "radtan"}, headers=SEND).json()
    r = doc["report"]
    assert r["perspective"] and r["converged"] and r["fov_mode"] in ("all", "auto")
    assert r["fit_rms_px"] <= 1.0 or r["fov_mode"] == "auto"
    given = c.post("/api/lensinfo/convert", json={"key": key, "target": "radtan", "max_fov_deg": 100},
                   headers=SEND).json()
    assert given["report"]["fov_mode"] == "given" and given["report"]["max_fov_deg"] == 100
    assert "--max-fov" in given["command"] and given["report"]["fit_reach_deg"] <= 50
    bad = c.post("/api/lensinfo/convert", json={"key": key, "target": "radtan", "max_fov_deg": "wide"},
                 headers=SEND)
    assert bad.status_code == 422


def test_a_fit_the_converter_refuses_is_an_error_with_its_reason(tmp_path):
    """When ds-msp convert refuses a fit (exit 1, "error: ..."), Studio shows that reason."""
    fake = tmp_path / "fake-python"
    fake.write_text("#!/bin/sh\necho 'kb -> radtan'\necho 'error: radtan did not fit this lens'\nexit 1\n")
    fake.chmod(0o755)
    from ds_msp.studio import lensprint as lp

    blob = _lens_blob(n_views=12)
    with pytest.raises(lp.LensprintError, match="^radtan did not fit this lens$"):
        lp.convert(blob, "radtan", python=str(fake))


def test_a_converted_lens_downloads_opens_and_converts_from_the_original(studio):
    """Converting returns the converted lens as a lensinfo. Opened again it presents the
    converted lens and names the calibration it came from, and converting it again gives what
    converting the original gives."""
    _run, blob, c = studio
    key = c.post("/api/lensinfo/open", content=blob, headers=RAW).json()["key"]
    doc = c.post("/api/lensinfo/convert", json={"key": key, "target": "eucm"}, headers=SEND).json()
    lens = doc["lens"]
    assert lens["model"] == "eucm" and lens["source_model"] == "kb" and lens["converted"]
    assert lens["params"] == pytest.approx(doc["params"], rel=1e-6)
    made = c.get("/api/lensinfo/file", params={"key": lens["key"]}).content
    assert decode(made).converted.model == "eucm" and decode(made).model == "kb"
    png = c.get("/api/lensinfo/picture", params={"key": lens["key"]})
    assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"
    again = c.post("/api/lensinfo/open", content=made, headers=RAW).json()
    assert again["model"] == "eucm" and again["source_model"] == "kb"
    via_converted = c.post("/api/lensinfo/convert", json={"key": again["key"], "target": "ds"},
                           headers=SEND).json()
    via_original = c.post("/api/lensinfo/convert", json={"key": key, "target": "ds"},
                          headers=SEND).json()
    assert via_converted["params"] == via_original["params"]
    assert via_converted["report"]["input_converted_to"] == "eucm"
    js = c.get("/api/lensinfo/converted", params={"result": doc["result"], "format": "json"})
    assert "lens" not in json.loads(js.content)
