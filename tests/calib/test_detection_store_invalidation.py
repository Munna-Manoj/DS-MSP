"""A stored detection is never reused after something that changes detection has changed
(ds_msp.detect.store): every setting, constant and function a detection goes through is in
the key, and the detectors used are the ones the key describes."""
import inspect
import linecache

import cv2
import numpy as np
import pytest

from ds_msp.detect import charuco, store
from ds_msp.detect.charuco import BoardSpec, detect_rig, make_detectors, single_board_object
from ds_msp.rig import reconstruct
from ds_msp.markers import aruco_dictionary

pytestmark = pytest.mark.req("FR-CALIB-013")

SPEC = BoardSpec(n_x=6, n_y=5, length_square=0.04, length_marker=0.03, square_size=0.04)


def _key(spec=SPEC, **kw):
    args = dict(legacy=False, detector="refined", subpix=True)
    args.update(kw)
    return store.settings_key([spec], **args)


def _photo(path, spec=SPEC, blur=0.0):
    """The board seen at a slant, with every marker id shifted by the spec's offset."""
    ids = np.arange(spec.n_markers, dtype=np.int32) + (spec.id_offset or 0)
    board = cv2.aruco.CharucoBoard((spec.n_x, spec.n_y), spec.length_square, spec.length_marker,
                                   aruco_dictionary(spec.dictionary), ids)
    flat = board.generateImage((600, 500), marginSize=30)
    src = np.float32([[0, 0], [600, 0], [600, 500], [0, 500]])
    dst = np.float32([[70, 50], [560, 80], [590, 480], [40, 450]])
    img = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (660, 540),
                              borderValue=255)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return str(path)


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(store.ENV, str(tmp_path / "store"))


def test_changed_subpixel_criteria_detect_again(tmp_path, monkeypatch):
    """The regression: a photo detected, the sub-pixel stopping rule changed, and the photo
    detected again must give the corners of the new rule, not the stored ones."""
    path = _photo(tmp_path / "0001.png", blur=1.5)
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    _, old, _ = store.detect_photo(path, dets, _key(), subpix=True)

    monkeypatch.setattr(charuco, "_SUBPIX_CRITERIA", (cv2.TERM_CRITERIA_MAX_ITER, 1, 0.0))
    want = charuco.detect_image(dets, cv2.imread(path, cv2.IMREAD_GRAYSCALE), subpix=True)
    assert not np.array_equal(want[0][2], old[0][2])           # the rule does move the corners
    _, got, stored = store.detect_photo(path, dets, _key(), subpix=True)
    assert not stored
    assert np.array_equal(got[0][2], want[0][2])


@pytest.mark.parametrize("name, value", [
    ("_SUBPIX_CRITERIA", (1, 2, 3.0)),
    ("aruco_dictionary", lambda name=None: cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)),
    ("_canonical_charuco_corners", lambda corners: np.asarray(corners) + 1.0),
    ("_make_board", lambda spec, dictionary, offset, legacy: None),
    ("detect_image", lambda *a, **k: []),
    ("make_detectors", lambda *a, **k: []),
])
def test_every_constant_and_function_of_detection_is_in_the_key(monkeypatch, name, value):
    before = _key()
    monkeypatch.setattr(charuco, name, value)
    assert _key() != before


def test_marker_count_rule_is_in_the_key(monkeypatch):
    """Which marker ids a board has follows from ``BoardSpec.n_markers``."""
    before = _key()
    monkeypatch.setattr(BoardSpec, "n_markers", property(lambda s: s.n_x * s.n_y // 2 - 1))
    assert _key() != before


def test_opencv_runtime_setting_is_in_the_key():
    """OpenCV's optimised code paths can be switched off while the program runs."""
    before, was = _key(), cv2.useOptimized()
    try:
        cv2.setUseOptimized(not was)
        assert _key() != before
    finally:
        cv2.setUseOptimized(was)
    assert _key() == before


def test_key_describes_the_running_code_not_the_file_on_disk(monkeypatch):
    """A package upgraded under a running Studio: its old code must not store results under
    the key of the new source, where the next start would find them."""
    before = _key()
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda o: real(o) + "\n# upgraded on disk\n")
    linecache.checkcache()
    assert _key() == before


def test_key_is_the_same_in_another_process():
    import os
    import subprocess
    import sys

    code = ("from ds_msp.detect import store; from ds_msp.detect.charuco import BoardSpec; "
            "print(store.settings_key([BoardSpec(6, 5, 0.04, 0.03, 0.04)], legacy=False, "
            "detector='refined', subpix=True))")
    for seed in ("1", "2"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, env={**os.environ, "PYTHONHASHSEED": seed})
        assert out.stdout.strip() == _key()


@pytest.mark.parametrize("module", [charuco, reconstruct])
def test_thread_detectors_follow_the_boards_not_their_address(module):
    """Python may give a new board list the address of a freed one. The detectors kept per
    thread must still be rebuilt, or another board's corners are stored under this key."""
    specs = [SPEC]
    first = module._thread_detectors(specs, False, "refined")
    assert module._thread_detectors(specs, False, "refined") is first
    specs[0] = BoardSpec(n_x=6, n_y=5, length_square=0.04, length_marker=0.03, square_size=0.04,
                         id_offset=100)                         # same list, so the same id()
    second = module._thread_detectors(specs, False, "refined")
    assert second is not first
    assert second[0].getBoard().getIds().ravel()[0] == 100


def test_second_rig_with_other_boards_gets_its_own_detections(tmp_path):
    """The same through `detect_rig`: one thread, one reused list, two boards."""
    other = BoardSpec(n_x=6, n_y=5, length_square=0.04, length_marker=0.03, square_size=0.04,
                      id_offset=100)
    _photo(tmp_path / "a" / "Cam_001" / "0000.png")
    _photo(tmp_path / "b" / "Cam_001" / "0000.png", other)
    specs = [SPEC]
    obs, _ = detect_rig(str(tmp_path / "a"), [0], specs, single_board_object(SPEC),
                        legacy=False, detector="refined", workers=1)
    assert len(obs) == 1
    specs[0] = other
    obs, _ = detect_rig(str(tmp_path / "b"), [0], specs, single_board_object(other),
                        legacy=False, detector="refined", workers=1)
    assert len(obs) == 1 and len(obs[0].point_rows) == other.n_corners
