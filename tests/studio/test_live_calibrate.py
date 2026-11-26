"""A captured live session calibrates through the normal one-camera rig job (ADR-0037,
ADR-0038): the same CLI, the same result files and result page, and the session folder can be
set up again like any photo folder."""
import json
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.studio.live import session as LS  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402
from tests.studio import _live_synth as syn  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-032", "FR-UI-027", "FR-UI-033")
SEND = {WRITE_HEADER: "1"}


def _wait(read, done, timeout=240.0):
    end = time.monotonic() + timeout
    doc = None
    while time.monotonic() < end:
        doc = read()
        if done(doc):
            return doc
        time.sleep(0.3)
    raise AssertionError(f"timed out: {doc}")


def test_a_captured_session_calibrates_as_a_one_camera_rig_job(tmp_path, monkeypatch):
    monkeypatch.setattr(LS, "STEADY_FOR_S", 0.15)
    monkeypatch.setattr(LS, "AUTO_COOLDOWN_S", 0.2)
    replay = tmp_path / "replay"
    replay.mkdir()
    syn.render_frames(replay)
    root = tmp_path / "data"
    root.mkdir()
    c = TestClient(create_app([str(root)], live_replay=[str(replay)], live_cameras=False))
    sid = c.post("/api/live/start", headers=SEND, json={
        "device": "replay:0", "name": "lens-a", "camera_label": "cam-A", "hold_s": 0.7, "fps": 20,
        "values": dict(syn.BOARD), "model": "kb"}).json()["id"]
    _wait(lambda: c.get("/api/live/status", params={"id": sid}).json(),
          lambda d: len(d["frames"]) >= 10, timeout=60)
    assert c.post("/api/live/calibrate", headers=SEND,
                  json={"id": sid, "name": "../x"}).status_code == 400
    r = c.post("/api/live/calibrate", headers=SEND, json={"id": sid, "name": "lens-a-calib"})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["command"].startswith("ds-msp-calibrate-rig --config ")
    assert c.get("/api/live/status", params={"id": sid}).json()["state"] == "stopped"
    done = _wait(lambda: c.get("/api/job", params={"id": job["id"]}).json(),
                 lambda d: d["state"] not in ("queued", "running"))
    assert done["state"] == "done" and done["has_result"], done["log"][-8:]

    runs = {r["name"]: r for r in c.get("/api/runs").json()}
    run = runs["lens-a-calib"]
    assert run["n_cameras"] == 1 and run["models"] == ["kb"]
    assert run["median_px"] < 0.5
    doc = c.get("/api/run", params={"id": run["id"]}).json()
    assert doc["summary"]["n_cameras"] == 1
    result = root / "Intrinsics" / "lens-a-calib"            # next to the capture by default
    assert json.loads((result / "capture_source.json").read_text())["camera_label"] == "cam-A"
    lineup = json.loads((result / "camera_lineup.json").read_text())
    assert lineup["root"] == str((root / "Intrinsics" / "lens-a").resolve())
    assert lineup["cameras"] == [{"camera": "Cam_001", "folder": "frames"}]
    record = json.loads((result / "intrinsics" / "Cam_001.intrinsics.json").read_text())
    assert record["schema"] == "ds_msp.intrinsics.v1" and record["model"] == "kb"
    report = json.loads((result / "calibration_report.json").read_text())
    assert "refined" in json.dumps(report["detector"])

    # the same folder goes through the ordinary setup like any photo folder
    scan = c.post("/api/photos/scan", headers=SEND,
                  json={"root_path": str(root / "Intrinsics" / "lens-a")}).json()
    assert any(f["name"] == "frames" and f["images"] >= 10 for f in scan["folders"])
