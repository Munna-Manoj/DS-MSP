"""The live preview as an MJPEG stream (FR-UI-030): it is drawn from the newest camera frame
on its own thread while a page watches, delivers several JPEG parts, and ends when the session
stops."""
import threading
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.studio.live import session as LS  # noqa: E402
from ds_msp.studio.live.sources import ReplaySource  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402
from tests.studio import _live_synth as syn  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-030")
SEND = {WRITE_HEADER: "1"}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("replay") / "cam"
    folder.mkdir()
    syn.render_frames(folder, poses=syn.POSES[:3])
    return folder


def _jpegs(body: bytes):
    out = []
    for part in body.split(b"--frame\r\n")[1:]:
        head, _sep, rest = part.partition(b"\r\n\r\n")
        n = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
        img = cv2.imdecode(np.frombuffer(rest[:n], np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
        out.append(img)
    return out


def test_the_stream_delivers_jpeg_parts_and_ends_when_the_session_stops(tmp_path, frames):
    c = TestClient(create_app([str(tmp_path)], live_replay=[str(frames)], live_cameras=False))
    sid = c.post("/api/live/start", headers=SEND, json={
        "device": "replay:0", "name": "st", "camera_label": "cam-A", "hold_s": 0.5, "fps": 20,
        "values": dict(syn.BOARD), "model": "kb", "auto": False}).json()["id"]
    threading.Timer(2.0, lambda: c.post("/api/live/stop", headers=SEND, json={"id": sid})).start()
    t0 = time.monotonic()
    r = c.get("/api/live/stream", params={"id": sid, "fps": 10})
    took = time.monotonic() - t0
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
    parts = _jpegs(r.content)
    assert len(parts) >= 3 and parts[0].shape[:2] == (480, 640)
    assert took < 10.0                                  # the stream ended with the session
    assert len(parts) <= 10 * took + 2                  # at most the asked rate


def test_no_preview_is_drawn_while_nobody_watches(tmp_path, frames):
    src = ReplaySource(frames, fps=20.0, hold_s=0.5)
    s = LS.LiveSession("q", "quiet", src, tmp_path / "quiet", dict(syn.BOARD), auto=False)
    s.start()
    try:
        time.sleep(1.5)
        assert s._stats["frames"] > 10 and s._preview_seq == 0
        assert s.preview() is not None                  # asked for: drawn at once
        time.sleep(1.0)
        assert s._preview_seq >= 5                      # and then by the preview thread
    finally:
        s.stop()
