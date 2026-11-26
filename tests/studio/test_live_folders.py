"""Where live capture saves, and that one camera's session never takes another's frames
(FR-UI-033): the folder to save in is chosen, an existing session is added to only when asked,
and only from the camera with the same label, mode and size; a different device or port needs a
confirmation. Each session records the camera label, the device and its /dev/v4l/by-path port,
and the calibration result says which camera and capture folder it came from."""
import json
import time
from types import SimpleNamespace

import cv2
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.studio.live import manager as M  # noqa: E402
from ds_msp.studio.live import session as LS  # noqa: E402
from ds_msp.studio.live import sources as S  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402
from tests.studio import _live_synth as syn  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-033")
SEND = {WRITE_HEADER: "1"}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("replay") / "cam"
    folder.mkdir()
    syn.render_frames(folder, poses=syn.POSES[:6])
    return folder


@pytest.fixture(scope="module")
def small(tmp_path_factory, frames):
    """The same views at half the size: another camera mode."""
    folder = tmp_path_factory.mktemp("replay_small") / "cam_small"
    folder.mkdir()
    for f in sorted(frames.glob("*.png")):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(folder / f.name), cv2.resize(img, (320, 240)))
    return folder


@pytest.fixture()
def quick(monkeypatch):
    monkeypatch.setattr(LS, "STEADY_FOR_S", 0.15)
    monkeypatch.setattr(LS, "AUTO_COOLDOWN_S", 0.2)


def _body(name="s1", label="cam-A", **extra):
    return {"device": "replay:0", "name": name, "camera_label": label, "hold_s": 0.5, "fps": 20,
            "values": dict(syn.BOARD), "model": "kb", **extra}


def _start(c, name="s1", label="cam-A", **extra):
    return c.post("/api/live/start", headers=SEND, json=_body(name, label, **extra))


def _stop(c, sid):
    assert c.post("/api/live/stop", headers=SEND, json={"id": sid}).status_code == 200


def _wait_frames(c, sid, n, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        st = c.get("/api/live/status", params={"id": sid}).json()
        if len(st["frames"]) >= n:
            return st
        time.sleep(0.2)
    raise AssertionError(f"fewer than {n} frames saved: {st.get('state')} {st.get('error')}")


def test_the_default_folder_is_intrinsics_under_the_first_root(tmp_path, frames):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    cap = c.get("/api/live/capability").json()
    default = cap["default_save_in"]
    assert default == str(tmp_path.resolve() / "Intrinsics")
    seen = c.get("/api/live/existing", params={"name": "s1", "save_in": default})
    assert seen.status_code == 200 and seen.json()["exists"] is False     # not made yet: fine
    r = _start(c)
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["folder"] == str(tmp_path.resolve() / "Intrinsics" / "s1")
    _stop(c, st["id"])
    assert (tmp_path / "Intrinsics" / "s1" / "manifest.json").is_file()
    r = _start(c, "s2", save_in=default)                 # the page sends the default it was given
    assert r.status_code == 200, r.text
    _stop(c, r.json()["id"])
    assert (tmp_path / "Intrinsics" / "s2" / "manifest.json").is_file()


def test_a_chosen_folder_is_used_and_checked(tmp_path, frames):
    root = tmp_path / "root"
    (root / "cams" / "batch2").mkdir(parents=True)
    c = TestClient(create_app([str(root)], live_replay=[str(frames)], live_cameras=False))
    chosen = root / "cams" / "batch2"
    r = _start(c, save_in=str(chosen))
    assert r.status_code == 200, r.text
    _stop(c, r.json()["id"])
    assert (chosen / "s1" / "manifest.json").is_file()
    assert not (root / "Intrinsics").exists()
    listed = c.get("/api/live/capability").json()["sessions"]
    assert [(s["name"], s["save_in"]) for s in listed] == [("s1", str(chosen.resolve()))]
    assert listed[0]["camera_label"] == "cam-A"

    for bad, status in (("cams/batch2", 400), (str(root / "nope"), 404), (str(tmp_path), 400)):
        r = _start(c, "s2", save_in=bad)
        assert r.status_code == status, (bad, r.text)
    assert not (root / "cams" / "s2").exists() and not (tmp_path / "s2").exists()
    assert _start(c, "s3", label="  ").status_code == 400            # a label is required
    assert not (root / "Intrinsics" / "s3").exists()


def test_an_existing_session_is_added_to_only_when_asked(tmp_path, frames, quick):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    sid = _start(c).json()["id"]
    _wait_frames(c, sid, 2)
    _stop(c, sid)
    folder = tmp_path / "Intrinsics" / "s1"
    before = json.loads((folder / "manifest.json").read_text())

    r = _start(c)
    assert r.status_code == 409 and "already exists" in r.json()["detail"], r.text
    assert "Continue" in r.json()["detail"]
    assert json.loads((folder / "manifest.json").read_text()) == before

    seen = c.get("/api/live/existing", params={"name": "s1"}).json()
    assert seen["exists"] is True and seen["session"]["frames"] == len(before["frames"])
    assert seen["session"]["camera_label"] == "cam-A" and seen["session"]["device"] == "replay:0"
    assert c.get("/api/live/existing", params={"name": "new"}).json()["exists"] is False

    assert _start(c, "never", resume=True).status_code == 404
    r = _start(c, resume=True, auto=False)
    assert r.status_code == 200, r.text
    assert len(r.json()["frames"]) == len(before["frames"])
    _stop(c, r.json()["id"])


def test_continuing_needs_the_same_camera_label_and_size(tmp_path, frames, small, quick):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames), str(small)],
                              live_cameras=False))
    sid = _start(c, auto=False).json()["id"]
    _stop(c, sid)
    folder = tmp_path / "Intrinsics" / "s1"
    before = (folder / "manifest.json").read_text()

    r = _start(c, label="cam-B", resume=True)
    assert r.status_code == 409 and "cam-A" in r.json()["detail"], r.text
    r = _start(c, resume=True, device="replay:1")                  # another source
    assert r.status_code == 409 and "confirm" in r.json()["detail"], r.text
    r = _start(c, resume=True, device="replay:1", confirm_moved=True)
    assert r.status_code == 409 and "640 x 480" in r.json()["detail"], r.text
    assert (folder / "manifest.json").read_text() == before
    r = _start(c, label="cam-B", resume=True, confirm_moved=True)   # a moved camera keeps its label
    assert r.status_code == 409


def test_by_path_finds_the_port_link_of_a_device(tmp_path):
    dev = tmp_path / "video7"
    dev.write_text("")
    other = tmp_path / "video8"
    other.write_text("")
    links = tmp_path / "by-path"
    links.mkdir()
    (links / "pci-0000:00:14.0-usb-0:2:1.0-video-index0").symlink_to(dev)
    (links / "pci-0000:00:14.0-usb-0:3:1.0-video-index0").symlink_to(other)
    assert S.by_path(str(dev), links) == str(links / "pci-0000:00:14.0-usb-0:2:1.0-video-index0")
    assert S.by_path(str(tmp_path / "video9"), links) is None
    assert S.by_path(str(dev), tmp_path / "absent") is None


class _Cameras:
    """Two listed V4L2 cameras whose frames come from a replay folder."""

    def __init__(self):
        cur = {"fourcc": "YUYV", "width": 640, "height": 480, "fps": None, "stride": 1280}
        self.listed = [{"path": p, "name": "cam", "capture": True, "busy": [], "modes": [],
                        "current": dict(cur), "profile": None, "streaming": True}
                       for p in ("/dev/video0", "/dev/video1")]
        self.ports = {"/dev/video0": "/dev/v4l/by-path/usb-port-1", "/dev/video1": "/dev/v4l/by-path/usb-port-2"}

    def devices(self, _profiles):
        return [dict(d) for d in self.listed]


@pytest.fixture()
def v4l2(monkeypatch, frames):
    class _Fake(S.ReplaySource):
        def __init__(self, device, mode=None, **_kw):
            super().__init__(frames, fps=20.0, hold_s=0.5)
            self.decode = "fake"

    monkeypatch.setattr(S, "V4L2Source", _Fake)
    return _Cameras()


def test_the_manifest_records_the_camera_and_every_start(tmp_path, v4l2, quick):
    live = M.LiveManager(tmp_path, v4l2=lambda: True, devices=v4l2.devices,
                         by_path=lambda d: v4l2.ports.get(d))
    body = {"device": "/dev/video0", "name": "lens1", "camera_label": "front left",
            "values": dict(syn.BOARD), "auto": False}
    live.start(body).stop()
    doc = json.loads((tmp_path / "Intrinsics" / "lens1" / "manifest.json").read_text())
    assert doc["camera_label"] == "front left"
    assert doc["camera"] == {"label": "front left", "device": "/dev/video0",
                             "by_path": "/dev/v4l/by-path/usb-port-1"}
    assert doc["source"]["mode"]["width"] == 640 and doc["created_utc"] and doc["updated_utc"]
    assert [h["action"] for h in doc["sessions"]] == ["start"]
    assert doc["sessions"][0]["by_path"] == "/dev/v4l/by-path/usb-port-1"

    # after a replug the camera is /dev/video0 on another port: never continued silently
    v4l2.ports["/dev/video0"] = "/dev/v4l/by-path/usb-port-2"
    with pytest.raises(M.LiveError) as err:
        live.start({**body, "resume": True})
    assert err.value.status == 409 and "usb-port-1" in str(err.value)
    live.start({**body, "resume": True, "confirm_moved": True}).stop()
    doc = json.loads((tmp_path / "Intrinsics" / "lens1" / "manifest.json").read_text())
    assert [h["action"] for h in doc["sessions"]] == ["start", "continue"]
    assert doc["sessions"][1]["moved"] is True
    assert doc["camera"]["by_path"] == "/dev/v4l/by-path/usb-port-2"
    with pytest.raises(M.LiveError):
        live.start({**body, "resume": True, "device": "/dev/video1", "camera_label": "rear"})


def _fake_jobs(app, monkeypatch):
    jobs = app.state.jobs
    made = []

    def submit(root, name, values, parent=""):
        folder = jobs._target(root, name, parent)
        folder.mkdir(parents=True)
        made.append(folder)
        return SimpleNamespace(id=f"job{len(made)}", folder=folder)

    monkeypatch.setattr(jobs, "submit", submit)
    monkeypatch.setattr(jobs, "snapshot", lambda jid, log_lines=0: {"id": jid})
    return made


def test_a_result_goes_to_the_chosen_folder_and_names_its_camera(tmp_path, frames, quick, monkeypatch):
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    app = create_app([str(root)], live_replay=[str(frames)], live_cameras=False)
    c = TestClient(app)
    made = _fake_jobs(app, monkeypatch)
    sid = _start(c, label="front left").json()["id"]
    _wait_frames(c, sid, 3)

    r = c.post("/api/live/calibrate", headers=SEND,
               json={"id": sid, "name": "calib1", "save_in": str(root / "results")})
    assert r.status_code == 200, r.text
    assert made[-1] == (root / "results" / "calib1").resolve()
    src = json.loads((made[-1] / M.CAPTURE_SOURCE).read_text())
    assert src["camera_label"] == "front left" and src["camera"]["device"] == "replay:0"
    assert src["capture_folder"] == str((root / "Intrinsics" / "s1").resolve())
    assert src["frames"] >= 3 and src["sessions"][0]["action"] == "start"

    r = c.post("/api/live/calibrate", headers=SEND,
               json={"id": sid, "name": "calib1", "save_in": str(root / "results")})
    assert r.status_code == 400 and "already exists" in r.text          # never replaced
    r = c.post("/api/live/calibrate", headers=SEND, json={"id": sid, "name": "calib2"})
    assert r.status_code == 200, r.text
    assert made[-1] == (root / "Intrinsics" / "calib2").resolve()       # next to the capture
    for bad in ("results", str(tmp_path)):
        r = c.post("/api/live/calibrate", headers=SEND,
                   json={"id": sid, "name": "calib3", "save_in": bad})
        assert r.status_code == 400, (bad, r.text)
