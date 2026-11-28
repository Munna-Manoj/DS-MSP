"""Live capture from a camera by number (cv2.VideoCapture(index) with the platform backend, on
every OS) and from a folder of images chosen on the page (every OS); V4L2 devices only on
Linux (ADR-0040). The camera is a fake cv2.VideoCapture; the backend choice per platform and
the folder root check are tested directly."""
import sys
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.studio.live import manager as M  # noqa: E402
from ds_msp.studio.live import session as LS  # noqa: E402
from ds_msp.studio.live import sources as S  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402
from tests.studio import _live_synth as syn  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-029")
SEND = {WRITE_HEADER: "1"}


class FakeCapture:
    """cv2.VideoCapture for camera numbers in ``cams`` ({index: list of BGR frames}). A camera
    may start with ``blank`` failed reads, as real ones do while they start."""

    def __init__(self, cams, blank=0, change_after=None):
        self.cams, self.blank, self.change_after = cams, blank, change_after
        self.opened = []

    def __call__(self, index, api=0, params=None):
        self.opened.append((index, api, list(params or [])))
        return _Cap(self.cams.get(index), self.blank, self.change_after, params)


class _Cap:
    def __init__(self, frames, blank, change_after, params):
        self.frames, self.blank, self.change_after = frames, blank, change_after
        self.k, self.open = 0, frames is not None

    def isOpened(self):
        return self.open

    def read(self):
        if not self.open:
            return False, None
        if self.blank > 0:
            self.blank -= 1
            return False, None
        f = self.frames[self.k % len(self.frames)]
        self.k += 1
        if self.change_after is not None and self.k > self.change_after:
            f = cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2))
        return True, f.copy()

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def release(self):
        self.open = False


def _frames(w=320, h=240, n=3):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]


# -- the source ---------------------------------------------------------------------------------
def test_a_camera_by_number_delivers_grey_frames_at_its_own_size():
    fake = FakeCapture({1: _frames()}, blank=3)
    src = S.IndexSource(1, opener=fake)
    src.open()
    assert (src.mode.width, src.mode.height, src.mode.fps) == (320, 240, 30.0)
    f = src.read()
    assert f.gray.shape == (240, 320) and f.gray.dtype == np.uint8 and f.color is None
    assert src.read().index == 2
    src.close()
    assert src.read() is None


def test_a_camera_that_does_not_open_or_sends_nothing_says_so():
    with pytest.raises(S.SourceError, match="could not be opened"):
        S.IndexSource(0, opener=FakeCapture({})).open()
    with pytest.raises(S.SourceError, match="sent no frame"):
        S.IndexSource(0, opener=FakeCapture({0: _frames()}, blank=10 ** 6)).open()
    with pytest.raises(S.SourceError):
        S.IndexSource(100)


def test_a_size_the_camera_does_not_send_is_refused():
    fake = FakeCapture({0: _frames()})
    with pytest.raises(S.SourceError, match="sends 320 x 240, not the 1920 x 1080"):
        S.IndexSource(0, (1920, 1080), opener=fake).open()
    assert fake.opened[-1][2] == [cv2.CAP_PROP_FRAME_WIDTH, 1920, cv2.CAP_PROP_FRAME_HEIGHT, 1080]
    ok = S.IndexSource(0, (320, 240), opener=fake)
    ok.open()
    assert ok.mode.width == 320


def test_a_frame_of_another_size_stops_the_camera_instead_of_being_used():
    src = S.IndexSource(0, opener=FakeCapture({0: _frames()}, change_after=2))
    src.open()
    src.read()
    src.read()
    with pytest.raises(S.SourceError, match="changed its frame size"):
        src.read()


def test_scanning_opens_each_number_once_and_skips_the_one_in_use():
    fake = FakeCapture({0: _frames(), 2: _frames(640, 480)})
    found = S.scan_indices(4, skip=[0], opener=fake)
    assert [(c["index"], c["width"], c["height"]) for c in found] == [(2, 640, 480)]
    assert [o[0] for o in fake.opened] == [1, 2, 3]


@pytest.mark.parametrize("platform,backend", [("darwin", "AVFOUNDATION"), ("win32", "MSMF"),
                                              ("linux", "V4L2"), ("freebsd14", None)])
def test_each_platform_uses_its_own_camera_backend(monkeypatch, platform, backend):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(cv2.videoio_registry, "hasBackend", lambda code: True)
    got = S.index_backend()
    assert (got[0] if got else None) == backend
    if backend:
        assert got[1] == getattr(cv2, f"CAP_{backend}")
    monkeypatch.setattr(cv2.videoio_registry, "hasBackend", lambda code: False)
    assert S.index_backend() is None


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_v4l2_devices_are_not_offered_off_linux(monkeypatch, platform, tmp_path):
    monkeypatch.setattr(sys, "platform", platform)
    assert S.v4l2_available() is False
    live = M.LiveManager(tmp_path, index=lambda: True, opener=FakeCapture({}))
    cap = live.capability()
    assert cap["v4l2"] is False and cap["v4l2_platform"] is False and cap["index"] is True
    with pytest.raises(M.LiveError, match="Linux only"):
        live.start({"device": "/dev/video0", "name": "x", "camera_label": "a",
                    "values": dict(syn.BOARD)})


# -- through the manager and the server --------------------------------------------------------
@pytest.fixture(scope="module")
def board_frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cam") / "frames"
    folder.mkdir()
    syn.render_frames(folder)
    return [cv2.imread(str(p)) for p in sorted(folder.iterdir())], folder


def _wait(read, done, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        doc = read()
        if done(doc):
            return doc
        time.sleep(0.2)
    raise AssertionError(f"timed out: {doc.get('state')} {doc.get('error')}")


@pytest.mark.req("FR-UI-030")
def test_a_session_runs_on_a_camera_found_by_number(tmp_path, board_frames, monkeypatch):
    monkeypatch.setattr(LS, "AUTO_COOLDOWN_S", 0.2)
    imgs, _ = board_frames
    fake = FakeCapture({0: [im for im in imgs for _ in range(12)], 3: _frames()})
    live = M.LiveManager(tmp_path, index=lambda: True, v4l2=lambda: False, opener=fake)
    assert live.devices() == []                      # nothing is opened until asked
    devs = live.scan()
    assert [(d["id"], d["kind"], d["current"]["width"]) for d in devs] == [
        ("index:0", "index", imgs[0].shape[1]), ("index:3", "index", 320)]
    s = live.start({"device": "index:0", "name": "byindex", "camera_label": "laptop",
                    "values": dict(syn.BOARD), "model": "kb"})
    try:
        assert s.source_info["kind"] == "index" and s.source_info["mode"]["width"] == imgs[0].shape[1]
        doc = _wait(s.status, lambda d: len(d["frames"]) >= 2)
        assert doc["frames"]
        # the camera in use is not opened again by a new scan, and stays listed
        opened = len(fake.opened)
        ids = [d["id"] for d in live.scan()]
        assert "index:0" in ids and all(o[0] != 0 for o in fake.opened[opened:])
    finally:
        live.get(s.id).stop()


@pytest.mark.req("FR-UI-030")
def test_a_folder_under_the_roots_plays_as_a_camera(tmp_path, board_frames, monkeypatch):
    monkeypatch.setattr(LS, "AUTO_COOLDOWN_S", 0.2)
    _, src_folder = board_frames
    inside = tmp_path / "shots"
    inside.mkdir()
    for p in src_folder.iterdir():
        (inside / p.name).write_bytes(p.read_bytes())
    app = create_app([str(tmp_path)], live_cameras=False)
    c = TestClient(app)
    cap = c.get("/api/live/capability").json()
    assert cap["available"] is True and cap["folders"] is True and cap["index"] is False
    assert c.post("/api/live/scan", headers=SEND, json={}).status_code == 409
    body = {"device": "folder", "name": "fromfolder", "camera_label": "cam-A", "hold_s": 0.5,
            "fps": 20, "values": dict(syn.BOARD), "model": "kb"}
    for bad, status in ((None, 400), ("/etc", 400), (str(tmp_path / "nope"), 404),
                        (str(tmp_path), 400)):
        r = c.post("/api/live/start", headers=SEND, json={**body, "folder": bad})
        assert r.status_code == status, (bad, r.text)
    # a client cannot hand the manager an unchecked folder
    r = c.post("/api/live/start", headers=SEND, json={**body, "folder": str(inside), "_folder": "/etc"})
    assert r.status_code == 200, r.text
    st = r.json()
    try:
        info = app.state.live.get(st["id"]).source_info
        assert info["kind"] == "replay" and info["id"] == f"folder:{inside}" and info["images"] > 0
        doc = _wait(lambda: c.get("/api/live/status", params={"id": st["id"]}).json(),
                    lambda d: len(d["frames"]) >= 2)
        assert doc["frames"]
    finally:
        c.post("/api/live/stop", headers=SEND, json={"id": st["id"]})


def test_on_linux_a_camera_number_is_read_as_its_v4l2_device(monkeypatch, tmp_path):
    """Measured on a 2592 x 1800 packed-YUV device: VideoCapture(N) gave 640 x 480 striped noise
    with no error. On Linux a number is therefore never opened that way: it is checked and read
    as /dev/videoN, like a listed V4L2 device (busy check, its own mode, byte-order detection)."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(S, "v4l2_available", lambda: True)
    assert S.index_route() == "v4l2" and S.index_available() is False
    with pytest.raises(S.SourceError, match="read as /dev/video1"):
        S.IndexSource(1).open()
    listed = [{"path": "/dev/video1", "name": "cap", "modes": [], "current": None,
               "capture": True, "busy": [4242], "profile": None}]
    live = M.LiveManager(tmp_path, devices=lambda _p: listed)
    assert live.capability()["index"] is False
    body = {"name": "x", "camera_label": "a", "values": dict(syn.BOARD)}
    with pytest.raises(M.LiveError, match="/dev/video1 is in use by process 4242"):
        live.start({**body, "device": "index:1"})
    with pytest.raises(M.LiveError, match="/dev/video7 is not a camera"):
        live.start({**body, "device": "index:7"})
