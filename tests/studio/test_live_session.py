"""A live capture session through the Studio API, on a replay source (ADR-0039): start and
stop, automatic and manual capture, the session folder and its manifest, deleting a frame,
resuming, the lease, auth and the refusal of anything but a listed /dev/videoN or replay
source."""
import hashlib
import json
import time

import cv2
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.studio.live import manager as M  # noqa: E402
from ds_msp.studio.live import session as LS  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402
from tests.studio import _live_synth as syn  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-030")
SEND = {WRITE_HEADER: "1"}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("replay") / "cam"
    folder.mkdir()
    syn.render_frames(folder)
    return folder


@pytest.fixture()
def quick(monkeypatch):
    monkeypatch.setattr(LS, "AUTO_COOLDOWN_S", 0.2)


def _start(c, name="s1", **extra):
    body = {"device": "replay:0", "name": name, "camera_label": "cam-A", "hold_s": 0.7, "fps": 20,
            "values": dict(syn.BOARD), "model": "kb", **extra}
    return c.post("/api/live/start", headers=SEND, json=body)


def _wait(read, done, timeout=60.0):
    end = time.monotonic() + timeout
    doc = None
    while time.monotonic() < end:
        doc = read()
        if done(doc):
            return doc
        time.sleep(0.3)
    raise AssertionError(f"timed out: {doc and {k: doc.get(k) for k in ('state', 'error', 'current')}}")


def test_capability_lists_the_replay_source(tmp_path, frames):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    cap = c.get("/api/live/capability").json()
    assert cap["available"] is True
    assert cap["replay"] == [{"id": "replay:0", "name": "cam", "images": len(syn.POSES)}]
    devs = c.get("/api/live/devices").json()
    assert devs[-1]["id"] == "replay:0" and devs[-1]["kind"] == "replay"
    ro = TestClient(create_app([str(tmp_path)], read_only=True, live_replay=[str(frames)], live_cameras=False))
    assert ro.get("/api/live/capability").json()["available"] is False
    assert ro.post("/api/live/start", headers=SEND, json={}).status_code == 403


@pytest.mark.parametrize("device", ["/dev/sda", "/dev/video0/../sda", "../../etc/passwd",
                                    "replay:1", "replay:-1", "replay:x", "", "/dev/video",
                                    "/data/frames", "folder", "index:x", "index:100",
                                    "index:-1", "folder:/etc"])
def test_only_listed_sources_are_accepted(tmp_path, frames, device):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    r = c.post("/api/live/start", headers=SEND,
               json={"device": device, "name": "x", "values": dict(syn.BOARD)})
    assert r.status_code == 400, r.text
    assert not (tmp_path / "Intrinsics").exists()


@pytest.mark.parametrize("name", ["../up", ".hidden", "a/b", ""])
def test_session_names_are_folder_names(tmp_path, frames, name):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    assert _start(c, name).status_code == 400


def test_write_header_and_token_are_required(tmp_path, frames):
    c = TestClient(create_app([str(tmp_path)], token="t0k", live_replay=[str(frames)], live_cameras=False))
    assert c.get("/api/live/capability").status_code == 401
    assert c.get("/api/live/devices", headers={"x-dsmsp-token": "t0k"}).status_code == 200
    r = c.post("/api/live/start", headers={"x-dsmsp-token": "t0k"},
               json={"device": "replay:0", "name": "x", "values": dict(syn.BOARD)})
    assert r.status_code == 403
    assert not (tmp_path / "Intrinsics").exists()


def test_a_session_captures_into_its_folder_with_a_manifest(tmp_path, frames, quick):
    app = create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False)
    c = TestClient(app)
    r = _start(c)
    assert r.status_code == 200, r.text
    sid = r.json()["id"]
    assert _start(c, "s2").status_code == 409                    # one camera, one session
    st = _wait(lambda: c.get("/api/live/status", params={"id": sid}).json(),
               lambda d: len(d["frames"]) >= 8)
    assert st["state"] == "running" and st["detector"] == "refined"
    assert all(f["auto"] for f in st["frames"])
    assert st["guidance"]["next"]["text"]
    prev = c.get("/api/live/preview", params={"id": sid})
    assert prev.status_code == 200 and prev.headers["content-type"] == "image/jpeg"

    folder = tmp_path / "Intrinsics" / "s1"
    doc = json.loads((folder / "manifest.json").read_text())
    assert doc["schema"] == "ds_msp.live_capture.v1" and doc["camera_folder"] == "frames"
    assert doc["detector"] == "refined" and doc["image_size"] == [640, 480]
    assert doc["board"]["number_x_square"] == 7 and doc["model"] == "kb"
    assert doc["source"]["kind"] == "replay" and doc["source"]["mode"]["fourcc"] == "FILE"
    first = doc["frames"][0]
    data = (folder / "frames" / first["file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == first["sha256"]
    img = cv2.imread(str(folder / "frames" / first["file"]), cv2.IMREAD_UNCHANGED)
    assert img.shape == (480, 640) and first["corners"] == len(first["ids"]) == len(first["uv"])

    thumb = c.get("/api/live/frame", params={"id": sid, "name": first["file"]})
    assert thumb.status_code == 200
    for bad in ("../manifest.json", "nope.png", "/etc/passwd"):
        assert c.get("/api/live/frame", params={"id": sid, "name": bad}).status_code == 404

    r = c.post("/api/live/delete", headers=SEND, json={"id": sid, "name": first["file"]})
    assert r.status_code == 200
    assert not (folder / "frames" / first["file"]).exists()
    left = json.loads((folder / "manifest.json").read_text())["frames"]
    assert first["file"] not in [f["file"] for f in left]
    assert c.post("/api/live/delete", headers=SEND, json={"id": sid, "name": first["file"]}).status_code == 404

    c.post("/api/live/auto", headers=SEND, json={"id": sid, "auto": False})
    n = len(c.get("/api/live/status", params={"id": sid}).json()["frames"])
    shot = _wait(lambda: c.post("/api/live/capture", headers=SEND, json={"id": sid}),
                 lambda r: r.status_code == 200)
    saved = shot.json()["saved"]
    assert saved["auto"] is False and len(shot.json()["status"]["frames"]) == n + 1

    stopped = c.post("/api/live/stop", headers=SEND, json={"id": sid}).json()
    assert stopped["state"] == "stopped"
    assert c.post("/api/live/capture", headers=SEND, json={"id": sid}).status_code == 409

    # the same name continues the session when asked; a new frame never reuses a saved file's name
    r = _start(c, "s1", auto=False, resume=True)
    assert r.status_code == 200, r.text
    again = r.json()
    assert len(again["frames"]) == n + 1
    c.post("/api/live/stop", headers=SEND, json={"id": again["id"]})
    other = dict(syn.BOARD, number_x_square=9)
    r = c.post("/api/live/start", headers=SEND,
               json={"device": "replay:0", "name": "s1", "values": other,
                     "camera_label": "cam-A", "resume": True})
    assert r.status_code == 400 and "another board" in r.json()["detail"]
    app.state.live.shutdown()


def test_an_unwatched_session_releases_its_source(tmp_path, frames, monkeypatch):
    monkeypatch.setattr(LS, "LEASE_S", 1.0)
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    sid = _start(c, "lease").json()["id"]
    live = c.app.state.live
    s = live.get(sid)
    end = time.monotonic() + 10
    while s.state != "stopped" and time.monotonic() < end:
        time.sleep(0.2)
    assert s.state == "stopped" and "released" in (s.error or "")
    assert live.running() is None


class _FakeDevices:
    def __init__(self):
        self.listed = [
            {"path": "/dev/video2", "name": "cam a", "capture": True, "busy": [], "modes": [
                {"fourcc": "YUYV", "width": 640, "height": 480, "fps": 30.0, "stride": None}],
             "current": {"fourcc": "YUYV", "width": 640, "height": 480, "fps": None, "stride": 1280},
             "profile": None, "streaming": True},
            {"path": "/dev/video3", "name": "meta", "capture": False, "busy": [], "modes": [],
             "current": None, "profile": None, "streaming": True},
            {"path": "/dev/video4", "name": "cam b", "capture": True, "busy": [4242], "modes": [],
             "current": None, "profile": None, "streaming": True}]
        self.probed = []

    def devices(self, _profiles):
        return [dict(d) for d in self.listed]

    def probe(self, path, **kw):
        self.probed.append((path, kw))
        return {"path": path, "ok": True, "frames": 30, "fps": 30.0,
                "order": {"order": "UYVY", "how": "detected from the frames"}}


def test_probe_and_start_check_the_listed_devices(tmp_path):
    fake = _FakeDevices()
    live = M.LiveManager(tmp_path, v4l2=lambda: True, devices=fake.devices, probe=fake.probe)
    assert live.probe("/dev/video2")["ok"] is True
    assert fake.probed == [("/dev/video2", {"stride": 1280, "profile_order": None})]
    assert [d["probe"] is not None for d in live.devices()] == [True, False, False]
    for device, status in (("/dev/video3", 400), ("/dev/video4", 409), ("/dev/video9", 400),
                           ("/dev/sda", 400), ("replay:0", 400)):
        with pytest.raises(M.LiveError) as err:
            live.probe(device)
        assert err.value.status == status
    body = {"name": "x", "values": dict(syn.BOARD), "camera_label": "cam-A"}
    for device, mode, status in (("/dev/video4", None, 409), ("/dev/video3", None, 400),
                                 ("/dev/video2", {"fourcc": "YUYV", "width": 320, "height": 240}, 400)):
        with pytest.raises(M.LiveError) as err:
            live.start({**body, "device": device, "mode": mode})
        assert err.value.status == status, device
    off = M.LiveManager(tmp_path, v4l2=lambda: False, devices=fake.devices)
    # a folder of images is offered on every computer; V4L2 cameras only where they can be read
    cap = off.capability()
    assert cap["available"] is True and cap["v4l2"] is False and cap["folders"] is True
    assert off.devices() == []
    with pytest.raises(M.LiveError):
        off.start({**body, "device": "/dev/video2"})


@pytest.mark.req("FR-UI-035")
def test_a_reopened_page_finds_its_session(tmp_path, frames, quick):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    assert c.get("/api/live/capability").json()["current"] is None
    sid = _start(c).json()["id"]
    cur = c.get("/api/live/capability").json()["current"]
    assert cur["id"] == sid and cur["running"] is True and cur["name"] == "s1"
    # what the page does after a reload: read the status of that session
    assert c.get("/api/live/status", params={"id": cur["id"]}).json()["id"] == sid
    c.post("/api/live/stop", headers=SEND, json={"id": sid})
    cur = c.get("/api/live/capability").json()["current"]
    assert cur["id"] == sid and cur["running"] is False and cur["state"] == "stopped"
