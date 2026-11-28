"""Live reprojection error of the provisional lens (FR-UI-034): the per-frame residual against a
known synthetic camera and pose, the audit's centre / periphery split, held-out bookkeeping
(saved frames excluded, one record per fit version) and the preview overlay."""
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ds_msp.detect.charuco import board_object_points
from ds_msp.models.kb import KannalaBrandtModel
from ds_msp.rig.audit import _field_coverage, periphery_mask
from ds_msp.studio.live import guidance as G
from ds_msp.studio.live import live_error as LE
from ds_msp.studio.live import session as LS
from ds_msp.studio.live.sources import Frame
from tests.studio import _live_synth as syn

pytestmark = pytest.mark.req("FR-UI-034")
W, H = syn.SIZE
X = board_object_points(syn.SPEC)
TILTED = (10, 5, 0.4, 25, 20)


def _exact(pose=TILTED, model=None):
    """Noise-free corners of one board pose through the synthetic camera."""
    model = model or syn.camera()
    T = syn.board_pose(*pose)
    uv = LE.project_board(model, X, T)
    ids = np.flatnonzero(np.all(np.isfinite(uv), axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < W)
                         & (uv[:, 1] >= 0) & (uv[:, 1] < H))
    return T, ids, uv[ids]


def test_true_lens_and_pose_give_zero_error():
    T, ids, uv = _exact()
    fe = LE.frame_error(syn.camera(), X, ids, uv, T, (W, H))
    assert fe["all"]["n"] == len(ids) >= 12
    assert fe["all"]["max_px"] < 1e-9
    T_pnp = G.pose_of(syn.camera(), X, ids, uv)          # the pose the session uses: robust PnP
    fe = LE.frame_error(syn.camera(), X, ids, uv, T_pnp, (W, H))
    assert fe["all"]["max_px"] < 1e-6
    assert fe["projected"].shape == (len(X), 2)


def test_a_wrong_focal_leaves_a_residual():
    T, ids, uv = _exact()
    p = syn.camera().params
    wrong = KannalaBrandtModel(*(p * np.r_[1.04, 1.04, 1, 1, 1, 1, 1, 1]))
    T_pnp = G.pose_of(wrong, X, ids, uv)
    fe = LE.frame_error(wrong, X, ids, uv, T_pnp, (W, H))
    assert fe["all"]["median_px"] > 0.05
    assert fe["all"]["p95_px"] >= fe["all"]["median_px"] > 0


def test_centre_edge_split_is_the_audit_periphery_band():
    uv = np.vstack([v[2] for v in syn.views(noise_px=0.0)])
    model = syn.camera()
    edge, ref_deg = periphery_mask(model, uv, (W, H))
    _occ, frac, ref = _field_coverage(model, uv, (W, H))
    assert ref_deg == pytest.approx(ref)
    assert 0 < edge.sum() < len(uv)
    assert edge.mean() == pytest.approx(frac)
    T, ids, uv1 = _exact((-55, 0, 0.4, 0, -20))
    fe = LE.frame_error(model, X, ids, uv1, T, (W, H))
    want = periphery_mask(model, uv1, (W, H))[0]
    assert fe["edge"]["n"] == int(want.sum()) and fe["centre"]["n"] == int((~want).sum())


def test_tracker_excludes_saved_frames_and_repeats():
    tr = LE.LiveErrorTracker(window_s=3.0)
    tr.new_fit(1, views=4, saved_views=4, median_px=0.2)
    for k in range(5):
        assert tr.add(k, 10.0 + 0.1 * k, 1, [0.1 * (k + 1)] * 10)
    tr.mark_saved(2)                                  # scored first, saved after
    assert not tr.add(7, 10.6, 1, [1.0] * 10, repeat=True)
    tr.mark_saved(8)                                  # saved before it is scored
    assert not tr.add(8, 10.7, 1, [5.0] * 10)
    win = tr.window(now=10.8)
    assert win["frames"] == 4 and win["median_px"] == pytest.approx(np.median([0.1, 0.2, 0.4, 0.5]))
    (h,) = tr.history()
    assert h["samples"] == 4 and h["corners"] == 40
    assert tr.is_saved(2) and tr.is_saved(8) and not tr.is_saved(1)
    assert tr.window(now=20.0)["frames"] == 0         # older than the window


def test_tracker_history_rolls_over_per_fit_version():
    tr = LE.LiveErrorTracker()
    tr.new_fit(1, 4, 4, 0.3)
    tr.add(0, 1.0, 1, [2.0, 2.0])
    tr.new_fit(2, 7, 7, 0.25)
    tr.add(1, 1.1, 2, [0.5, 0.5])
    tr.add(2, 1.2, 2, [0.7, 0.7])
    h = tr.history()
    assert [r["fit"] for r in h] == [1, 2]
    assert (h[0]["samples"], h[0]["held_out_median_px"]) == (1, pytest.approx(2.0))
    assert (h[1]["samples"], h[1]["views"]) == (2, 7)
    assert h[1]["held_out_median_px"] == pytest.approx(0.6)
    assert not tr.add(3, 1.3, 9, [0.1])               # an unknown fit is not counted


# -- the session ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def images():
    from tests.rig import _render

    model = syn.camera()
    tex = _render.board_textures([syn.SPEC])
    rays = _render.pixel_rays(model, syn.SIZE)
    rng = np.random.default_rng(5)
    return [_render.render(model, syn.SIZE, {0: syn.board_pose(*p)}, [syn.SPEC], tex, noise=1.0,
                           rng=rng, rays=rays) for p in syn.POSES[:6]]


def _session(tmp_path: Path) -> LS.LiveSession:
    s = LS.LiveSession("t", "t", SimpleNamespace(order={}), tmp_path / "s", dict(syn.BOARD),
                       model="kb", auto=False)
    s.size = syn.SIZE
    (s.folder / LS.FRAMES_DIR).mkdir(parents=True)
    return s


def _set_truth(s: LS.LiveSession) -> None:
    """A provisional lens equal to the synthetic camera, as fit version 1."""
    s.prov = G.Provisional(syn.camera(), {}, 0.1, 4)
    s.fit_id = 1
    s.live_error.new_fit(1, 4, 4, 0.1)


def _jpg(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_overlay_draws_with_and_without_a_lens(tmp_path, images):
    s = _session(tmp_path)
    s._analyse(Frame(gray=images[0], t=1.0, index=1))
    plain = _jpg(s.preview())
    assert plain.shape[:2] == (H, W)
    assert s.status()["live_error"]["this_frame"] is None
    assert s._strip_text(None)[0].startswith("a rough lens and the board pose come with")
    _set_truth(s)
    s._analyse(Frame(gray=images[0], t=1.1, index=2))
    over = _jpg(s.preview())
    assert over.shape == plain.shape and np.abs(over.astype(int) - plain).mean() > 0.5
    le = s.status()["live_error"]
    f = le["this_frame"]
    assert le["fit"] == 1 and f["fit"] == 1 and f["n"] >= 12
    assert f["median_px"] < 1.0                     # true lens, detector noise only
    assert f["pose"]["distance_m"] == pytest.approx(syn.POSES[0][2], rel=0.05)
    assert f["held_out"] and not f["in_sample"]
    assert "projected" not in f and "residual" not in f


def test_a_saved_frame_is_in_sample(tmp_path, images):
    s = _session(tmp_path)
    _set_truth(s)
    s._analyse(Frame(gray=images[1], t=time.monotonic(), index=1))
    assert s.status()["live_error"]["held_out"]["frames"] == 1
    s.capture()
    le = s.status()["live_error"]
    assert le["this_frame"]["in_sample"] and not le["this_frame"]["held_out"]
    assert le["held_out"]["frames"] == 0 and le["history"][0]["samples"] == 0
    s._analyse(Frame(gray=images[1], t=time.monotonic(), index=2))    # the saved view again
    le = s.status()["live_error"]
    assert le["this_frame"]["repeat"] and le["held_out"]["frames"] == 0
    s._analyse(Frame(gray=images[2], t=time.monotonic(), index=3))    # a new view
    assert s.status()["live_error"]["held_out"]["frames"] == 1


def test_the_rough_lens_is_fit_0_and_a_calibration_replaces_it(tmp_path, images):
    """Before the first background calibration the lens is the rough fit 0; each new rough fit
    restarts that one record; a finished calibration becomes fit #run, never mixed with it."""
    from ds_msp.studio.live import background as BG

    s = _session(tmp_path)
    fit_views = syn.views(poses=syn.POSES[6:])            # none of them repeats images[3:6]
    s.views = [G.View(f"{k:04d}.png", ids, uv) for k, (_T, ids, uv) in enumerate(fit_views)]
    s.meta = {v.name: {} for v in s.views}
    s.refit()
    assert (s.fit_id, s.lens_source) == (0, "rough") and s.prov is not None
    s._analyse(Frame(gray=images[3], t=time.monotonic(), index=1))
    assert s._strip_text({"fit": 0, "views": s.prov.views})[0].startswith("rough lens from")
    s.fitted_on = 0
    s.refit()
    assert s.fit_id == 0
    s._analyse(Frame(gray=images[4], t=time.monotonic(), index=2))
    h = s.status()["live_error"]["history"]
    assert [(r["fit"], r["rough"]) for r in h] == [(0, True)] and h[0]["samples"] == 1
    s._on_background(BG.Result(1, [v.name for v in s.views], syn.camera(),
                               {"median_px": 0.2, "p95_px": 0.5}, "2026-01-01T00:00:00+00:00",
                               1.0, str(tmp_path)))
    assert (s.fit_id, s.lens_source) == (1, "calibration")
    s.refit()                                             # no rough fit after a calibration
    assert s.fit_id == 1
    s._analyse(Frame(gray=images[5], t=time.monotonic(), index=3))
    st = s.status()
    assert [(r["fit"], r["rough"]) for r in st["live_error"]["history"]] == [(0, True), (1, False)]
    assert st["live_error"]["history"][1]["held_out_median_px"] < 1.0
    assert st["lens"]["source"] == "calibration"
    lens_check = next(c for c in st["guidance"]["checks"] if c["id"] == "lens")
    assert lens_check["ok"]
