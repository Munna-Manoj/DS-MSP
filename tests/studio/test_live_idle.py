"""A live session that nobody watches stays idle between frames (FR-UI-030): its preview
thread waits for each new camera frame instead of spinning, so the analysis keeps the CPU."""
import time

import pytest

from ds_msp.studio.live import session as LS
from ds_msp.studio.live.sources import ReplaySource
from tests.studio import _live_synth as syn

pytestmark = pytest.mark.req("FR-UI-030")


def test_the_preview_thread_waits_for_frames_when_nobody_watches(tmp_path):
    folder = tmp_path / "replay"
    folder.mkdir()
    syn.render_frames(folder, poses=syn.POSES[:2])
    s = LS.LiveSession("i", "idle", ReplaySource(folder, fps=20.0, hold_s=0.5), tmp_path / "i",
                       dict(syn.BOARD), auto=False)
    s.start()
    try:
        time.sleep(1.5)
        frames, loops = s._stats["frames"], s._preview_loops
    finally:
        s.stop()
    assert frames >= 10 and s._preview_seq == 0       # nobody watched: nothing drawn
    assert loops <= 3 * frames + 10, (loops, frames)   # one pass per frame, plus wait timeouts


def test_the_stream_waits_while_there_is_nothing_new(tmp_path):
    folder = tmp_path / "replay"
    folder.mkdir()
    syn.render_frames(folder, poses=syn.POSES[:1])
    s = LS.LiveSession("w", "wait", ReplaySource(folder, fps=5.0, hold_s=0.5), tmp_path / "w",
                       dict(syn.BOARD), auto=False)
    s.start()
    try:
        gen = s.stream(max_fps=50.0)
        t0 = time.thread_time()
        got = [next(gen) for _ in range(3)]            # 5 fps camera: about 0.6 s of waiting
        cpu = time.thread_time() - t0
    finally:
        s.stop()
    assert all(got) and cpu < 0.3, cpu
