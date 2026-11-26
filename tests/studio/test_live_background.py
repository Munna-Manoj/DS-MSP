"""The live lens from the background calibration (FR-UI-037) and the rough lens before it
(FR-UI-034): the saved detections are calibrated by the normal one-camera rig job in its own
process, and a board pose exists from the first kept view."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ds_msp.detect.charuco import board_object_points
from ds_msp.studio.live import background as BG
from ds_msp.studio.live import guidance as G
from ds_msp.studio.live import session as LS
from ds_msp.studio.live.sources import Frame
from ds_msp.studio.photos import board_specs
from tests.studio import _live_synth as syn

W, H = syn.SIZE
X = board_object_points(syn.SPEC)


@pytest.mark.req("FR-UI-034")
def test_a_rough_pose_exists_after_one_view(tmp_path):
    from tests.rig import _render

    model = syn.camera()
    img = _render.render(model, syn.SIZE, {0: syn.board_pose(*syn.POSES[9])}, [syn.SPEC],
                         _render.board_textures([syn.SPEC]), noise=1.0,
                         rng=np.random.default_rng(1), rays=_render.pixel_rays(model, syn.SIZE))
    s = LS.LiveSession("r", "r", SimpleNamespace(order={}), tmp_path / "r", dict(syn.BOARD),
                       model="kb", auto=True)
    s.size = syn.SIZE
    (s.folder / LS.FRAMES_DIR).mkdir(parents=True)
    s._analyse(Frame(gray=img, t=100.0, index=1))
    assert len(s.views) == 1 and s._fit_wanted.is_set()
    s.refit()
    assert (s.fit_id, s.lens_source) == (0, "rough")
    assert s.prov.model.params[0] == pytest.approx(250.0, rel=0.25)   # true focal 250 px
    s._analyse(Frame(gray=img, t=100.1, index=2))
    fe = s.status()["live_error"]["this_frame"]
    assert fe is not None and fe["pose"]["distance_m"] == pytest.approx(syn.POSES[9][2], rel=0.25)
    assert s._strip_text({"fit": 0, "views": 1})[0].startswith("rough lens from 1 view |")


@pytest.mark.req("FR-UI-037")
def test_the_background_run_is_the_normal_calibration_on_the_saved_detections(tmp_path):
    views = [(f"{k:04d}.png", ids, uv) for k, (_T, ids, uv) in enumerate(syn.views(noise_px=0.1))]
    frames = tmp_path / "frames"
    frames.mkdir()
    got, done = {}, threading.Event()
    bc = BG.BackgroundCalibration(tmp_path, dict(syn.BOARD, charuco_detector="refined"), "kb",
                                  board_specs(syn.BOARD)[0],
                                  lambda r: (got.update(r=r), done.set()))
    assert not bc.wanted(BG.MIN_VIEWS - 1) and bc.wanted(BG.MIN_VIEWS)
    assert bc.start(views, syn.SIZE, frames)
    assert bc.running and not bc.wanted(len(views))
    assert done.wait(120), bc.error
    r = got["r"]
    assert r.run == 1 and len(r.views) == len(views) and r.seconds > 0
    assert r.stats["median_px"] < 0.3
    assert np.allclose(r.model.params[:4], syn.camera().params[:4], rtol=0.01, atol=1.0)
    assert not bc.wanted(len(views) + BG.EVERY - 1) and bc.wanted(len(views) + BG.EVERY)
    assert bc.status()["last"]["run"] == 1


@pytest.mark.req("FR-UI-037")
def test_a_running_session_takes_its_lens_from_the_background_calibration(tmp_path):
    from ds_msp.studio.live.sources import ReplaySource

    folder = tmp_path / "replay"
    folder.mkdir()
    syn.render_frames(folder)
    s = LS.LiveSession("b", "b", ReplaySource(folder, fps=20.0, hold_s=0.4),
                       tmp_path / "b", dict(syn.BOARD), model="kb", auto=True)
    s.start()
    try:
        end = time.monotonic() + 90
        while time.monotonic() < end and s.lens_source != "calibration":
            s.touch()
            time.sleep(0.3)
        st = s.status()
        assert s.lens_source == "calibration", st["background"]
        assert st["live_error"]["fit"] >= 1 and not st["live_error"]["rough"]
        assert st["background"]["last"]["views"] >= BG.MIN_VIEWS
        assert G.MIN_FIT_VIEWS == BG.MIN_VIEWS
    finally:
        s.stop()
