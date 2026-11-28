"""Which live views are kept automatically (FR-UI-036): the lens-free view-diversity rule keeps
every view that differs from the kept ones, whatever the guidance suggests, and refuses a near
repeat. No provisional lens exists in any of these tests."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from ds_msp.core.lie import so3_exp
from ds_msp.detect.charuco import board_object_points
from ds_msp.studio.live import session as LS
from ds_msp.studio.live.sources import Frame
from tests.studio import _live_synth as syn

pytestmark = pytest.mark.req("FR-UI-036")
W, H = syn.SIZE
X = board_object_points(syn.SPEC)

FACE_ON = (0, 0, 0.45, 0, 0)
TILTED = (0, 0, 0.45, 0, 35)          # same image region, right edge nearer
NEARER = (0, 0, 0.30, 0, 0)           # same region and angle, larger in the image


def _rolled(deg):
    """The face-on board turned in its own plane by ``deg`` about the line of sight."""
    T = syn.board_pose(*FACE_ON)
    Rz = so3_exp(np.array([0.0, 0.0, np.radians(deg)]))
    T2 = np.eye(4)
    T2[:3, :3] = Rz @ T[:3, :3]
    T2[:3, 3] = Rz @ T[:3, 3]
    return T2


def _render(folder: Path, poses):
    """One image per pose (a tuple for :func:`syn.board_pose` or a 4 x 4 pose)."""
    from tests.rig import _render as R

    model = syn.camera()
    tex = R.board_textures([syn.SPEC])
    rays = R.pixel_rays(model, syn.SIZE)
    rng = np.random.default_rng(7)
    out = []
    for p in poses:
        T = p if isinstance(p, np.ndarray) else syn.board_pose(*p)
        out.append(R.render(model, syn.SIZE, {0: T}, [syn.SPEC], tex, noise=1.0, rng=rng, rays=rays))
    return out


def _session(tmp_path):
    s = LS.LiveSession("t", "keep", object(), tmp_path / "keep", dict(syn.BOARD), model="kb")
    s.size = (W, H)
    (s.folder / LS.FRAMES_DIR).mkdir(parents=True)
    return s


def _feed(s, images, per_image=10, fps=10.0):
    """Show each image ``per_image`` frames in a row, as a still board; returns the kept count
    after each image."""
    kept, k = [], 0
    for img in images:
        for _ in range(per_image):
            k += 1
            s._analyse(Frame(gray=img, t=100.0 + k / fps, index=k))
        kept.append(len(s.views))
    return kept


def test_a_tilted_view_in_the_same_region_is_kept(tmp_path):
    s = _session(tmp_path)
    assert _feed(s, _render(tmp_path, [FACE_ON, TILTED])) == [1, 2]
    assert s.prov is None
    reasons = s.meta[s.views[1].name]["reasons"]
    assert reasons and any("tilt" in r.lower() or "edge closer" in r.lower() for r in reasons), reasons


def test_an_in_plane_rotation_is_kept(tmp_path):
    s = _session(tmp_path)
    assert _feed(s, _render(tmp_path, [FACE_ON, _rolled(30.0)])) == [1, 2]
    assert "Different in-plane angle" in s.meta[s.views[1].name]["reasons"]


def test_a_size_change_is_kept(tmp_path):
    s = _session(tmp_path)
    assert _feed(s, _render(tmp_path, [FACE_ON, NEARER])) == [1, 2]
    assert s.prov is None


def test_a_near_identical_view_is_not_kept(tmp_path):
    s = _session(tmp_path)
    a, b = _render(tmp_path, [FACE_ON, FACE_ON])      # same pose, other sensor noise
    assert _feed(s, [a, b]) == [1, 1]
    assert s._analysed["cur"]["why_not"].startswith("Similar to a kept view")


def test_a_moving_board_waits_but_a_still_one_is_kept_at_once(tmp_path):
    s = _session(tmp_path)
    img = _render(tmp_path, [FACE_ON])[0]
    shifted = np.roll(img, 120, axis=1)                 # 120 px in 0.1 s: visibly moving
    s._analyse(Frame(gray=img, t=100.0, index=1))
    assert len(s.views) == 1                            # the first frame: no hold needed
    s._analyse(Frame(gray=shifted, t=100.1, index=2))
    assert len(s.views) == 1 and "moving" in s._analysed["cur"]["why_not"]


def test_a_small_low_contrast_board_is_kept(tmp_path):
    """No sharpness gate: a small peripheral board with a much lower Laplacian variance than
    the views kept before it is still kept."""
    s = _session(tmp_path)
    *big, small = _render(tmp_path, [FACE_ON, NEARER, TILTED, (30, 20, 0.6, 0, 0)])
    small = cv2.GaussianBlur(small, (0, 0), 0.8)
    assert _feed(s, [*big, small]) == [1, 2, 3, 4]
    sharp = [s.meta[v.name]["sharpness"] for v in s.views]
    assert sharp[3] < 0.5 * float(np.median(sharp[:3]))


def test_view_gain_needs_no_lens_and_matches_the_rule():
    from ds_msp.studio.live import diversity as D

    model = syn.camera()

    def view(p):
        T = p if isinstance(p, np.ndarray) else syn.board_pose(*p)
        uv, _ok = model.project(X @ T[:3, :3].T + T[:3, 3])
        return D.describe(X, np.asarray(uv, float), W, H)

    first = view(FACE_ON)
    assert D.view_gain(first, [])["reasons"] == ["First valid board view"]
    for other in (TILTED, NEARER, _rolled(30.0)):
        assert D.view_gain(view(other), [first])["useful"]
    nudged = (first.center[0] + 0.01, first.center[1])
    again = D.view_gain(D.View(nudged, first.coverage, first.span, first.projective_skew,
                               first.pixels, first.roll), [first])
    assert not again["useful"] and again["reasons"] == [D.SIMILAR]
