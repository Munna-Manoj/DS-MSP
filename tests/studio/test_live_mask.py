"""The suggested view stays inside the image (FR-UI-031): the image circle of a fisheye is found
from the frames without a lens, regions mostly outside it are never suggested, and a suggestion
not reached for a while gives way to the next one."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ds_msp.studio.live import guidance as G
from ds_msp.studio.live import session as LS
from tests.studio import _live_synth as syn

pytestmark = pytest.mark.req("FR-UI-031")
W, H = 640, 480


def _circle_frames(lo, hi, n=40, radius=230):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx - W / 2) ** 2 + (yy - H / 2) ** 2 < radius ** 2
    frames = [np.where(inside, rng.integers(lo, hi, (H, W)), rng.integers(0, 3, (H, W)))
              .astype(np.uint8) for _ in range(n)]
    return inside, frames


@pytest.mark.parametrize("lo, hi", [(40, 220), (3, 25)])     # a lit room and a dark one
def test_the_image_circle_is_found_from_the_frames(lo, hi):
    inside, frames = _circle_frames(lo, hi)
    m = G.ImageMask()
    assert m.cell_fraction((6, 8)) is None
    for f in frames:
        m.offer(f)
    ok = m.valid()
    truth = cv2.resize(inside.astype(np.uint8), ok.shape[::-1],
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    assert (ok == truth).mean() > 0.95
    cells = m.cell_fraction((6, 8))
    assert cells[0, 0] < 0.1 and cells[0, -1] < 0.1 and cells[2, 3] == pytest.approx(1.0)


def test_no_region_mostly_outside_the_image_is_suggested():
    inside, frames = _circle_frames(40, 220)
    m = G.ImageMask()
    for f in frames:
        m.offer(f)
    cells = m.cell_fraction(G.grid_shape(W, H))
    corner_regions = {"top left", "top right", "bottom left", "bottom right"}
    view = G.View("0000.png", np.arange(6), np.array([[300.0 + 10 * k, 240.0] for k in range(6)]))
    named = set()
    skip = []
    for _ in range(12):                                 # every suggestion, one after the other
        doc = G.summarize([view], W, H, None, {}, None, image_cells=cells, skip=skip)
        named.add(doc["next"]["target"].get("region"))
        skip.append(G.target_key(doc["next"]["target"]))
    assert named and not (named & corner_regions), named
    assert doc["grid"]["visible"][0][0] is False


def test_an_unreached_suggestion_gives_way_after_a_while(tmp_path):
    s = LS.LiveSession("h", "h", SimpleNamespace(order={}), tmp_path / "h", dict(syn.BOARD),
                       model="kb", auto=False)
    s.size = syn.SIZE
    (s.folder / LS.FRAMES_DIR).mkdir(parents=True)
    _T, ids, uv = syn.views()[0]
    s.views = [G.View("0000.png", ids, uv)]
    s.meta = {"0000.png": {}}
    s._refresh_summary()
    first = s.status()["guidance"]["next"]["target"]
    s._hint_since -= LS.HINT_ROTATE_S + 1
    second = s.status()["guidance"]["next"]["target"]
    assert G.target_key(second) != G.target_key(first)
    assert s._skip == [G.target_key(first)]
