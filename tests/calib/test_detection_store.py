"""The detection store (ds_msp.detect.store): a photo detected once is not detected again,
and a stored detection is used only when it equals a new one."""
import os

import cv2
import numpy as np
import pytest

from ds_msp.detect import store
from ds_msp.detect.charuco import (BoardSpec, detect_image, detect_rig, make_detectors,
                                   single_board_object)

pytestmark = pytest.mark.req("FR-CALIB-013")

SPEC = BoardSpec(n_x=6, n_y=5, length_square=0.04, length_marker=0.03, square_size=0.04)


def _board_image(seed: int) -> np.ndarray:
    """The board, rendered and seen at a slant (non-legacy pattern, detect with legacy=False)."""
    board = cv2.aruco.CharucoBoard((SPEC.n_x, SPEC.n_y), SPEC.length_square, SPEC.length_marker,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000))
    flat = board.generateImage((600, 500), marginSize=30)
    rng = np.random.default_rng(seed)
    src = np.float32([[0, 0], [600, 0], [600, 500], [0, 500]])
    dst = src * 0.8 + 60 + rng.uniform(-30, 30, (4, 2)).astype(np.float32)
    warp = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(flat, warp, (720, 620), borderValue=255)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "store"
    monkeypatch.setenv(store.ENV, str(path))
    return path


@pytest.fixture
def photos(tmp_path):
    root = tmp_path / "photos"
    for cam in range(2):
        d = root / f"Cam_{cam + 1:03d}"
        d.mkdir(parents=True)
        for k in range(3):
            cv2.imwrite(str(d / f"{k:04d}.png"), _board_image(10 * cam + k))
    cv2.imwrite(str(root / "Cam_001" / "0003.png"), np.full((620, 720), 255, np.uint8))  # no board
    return root


def _key(**kw):
    args = dict(legacy=False, detector="refined")
    args.update(kw)
    return store.settings_key([SPEC], **args)


def _files(path):
    return sorted(p for p in path.rglob("*") if p.is_file())


def test_stored_detection_equals_a_new_one(cache, photos):
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    path = str(photos / "Cam_001" / "0000.png")
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    want = detect_image(dets, gray, min_corners=4)
    assert want and len(want[0][1]) >= 10

    for expect_stored in (False, True):
        size, hits, stored = store.detect_photo(path, dets, _key(), min_corners=4)
        assert stored is expect_stored and size == (gray.shape[1], gray.shape[0])
        assert len(hits) == len(want)
        for (b, ids, pts), (wb, wids, wpts) in zip(hits, want):
            assert b == wb and np.array_equal(ids, wids) and np.array_equal(pts, wpts)
            assert pts.dtype == wpts.dtype


def test_min_corners_filtered_like_the_detector(cache, photos):
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    path = str(photos / "Cam_002" / "0001.png")
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    n = len(detect_image(dets, gray, min_corners=0)[0][1])
    store.detect_photo(path, dets, _key(), min_corners=n + 1)          # stored with every board
    for m in (4, n, n + 1):
        _, hits, stored = store.detect_photo(path, dets, _key(), min_corners=m)
        assert stored
        assert len(hits) == len(detect_image(dets, gray, min_corners=m))


def test_key_follows_every_detection_setting():
    base = _key()
    assert _key(detector="standard") != base
    assert _key(legacy=True) != base
    assert _key(subpix=True) != base
    assert store.settings_key([BoardSpec(7, 5, 0.04, 0.03, 0.04)], legacy=False,
                              detector="refined") != base
    assert store.settings_key([BoardSpec(6, 5, 0.04, 0.03, 0.04, id_offset=15)], legacy=False,
                              detector="refined") != base
    # the metric square size only scales the 3-D points: same detection
    assert store.settings_key([BoardSpec(6, 5, 0.04, 0.03, 0.5)], legacy=False,
                              detector="refined") == base
    # an id offset equal to the default cumulative one is the same board
    assert store.settings_key([BoardSpec(6, 5, 0.04, 0.03, 0.04, id_offset=0)], legacy=False,
                              detector="refined") == base


def test_changed_photo_is_detected_again(cache, photos):
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    path = photos / "Cam_001" / "0000.png"
    store.detect_photo(str(path), dets, _key())
    cv2.imwrite(str(path), _board_image(99))                            # same name, new photo
    _, hits, stored = store.detect_photo(str(path), dets, _key())
    assert not stored
    want = detect_image(dets, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
    assert np.array_equal(hits[0][2], want[0][2])


def test_damaged_entry_is_detected_again(cache, photos):
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    path = str(photos / "Cam_001" / "0001.png")
    store.detect_photo(path, dets, _key())
    (entry,) = _files(cache)
    entry.write_bytes(entry.read_bytes()[:40])
    _, hits, stored = store.detect_photo(path, dets, _key())
    assert not stored and hits
    _, _, stored = store.detect_photo(path, dets, _key())
    assert stored                                                       # rewritten whole


def test_store_off_writes_nothing(tmp_path, monkeypatch, photos):
    monkeypatch.setenv(store.ENV, "off")
    assert store.cache_dir() is None
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    _, hits, stored = store.detect_photo(str(photos / "Cam_001" / "0000.png"), dets, _key())
    assert hits and not stored
    assert store.prefetch([str(photos / "Cam_001" / "0000.png")],
                          lambda: dets, _key()) == 0


def test_unreadable_photo(cache, tmp_path):
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not a picture")
    dets = make_detectors([SPEC], legacy=False)
    assert store.detect_photo(str(bad), dets, _key()) == (None, [], False)
    assert store.detect_photo(str(tmp_path / "missing.png"), dets, _key()) == (None, [], False)
    assert not cache.exists() or not _files(cache)


def test_rig_detection_reuses_and_matches(cache, photos):
    """A rig run after the store is filled finds the same observations, and the photo
    folders are not written to."""
    before = {p: p.stat().st_mtime_ns for p in _files(photos)}
    obj = single_board_object(SPEC)
    cold, cold_size = detect_rig(str(photos), [0, 1], [SPEC], obj, legacy=False,
                                 detector="refined", workers=2)
    n_entries = len(_files(cache))
    assert n_entries == 7                                               # every photo, once
    warm, warm_size = detect_rig(str(photos), [0, 1], [SPEC], obj, legacy=False,
                                 detector="refined", workers=2)
    assert len(_files(cache)) == n_entries and warm_size == cold_size
    key = lambda o: (o.cam_id, o.frame_id)                               # noqa: E731
    assert sorted(map(key, cold)) == sorted(map(key, warm)) and len(cold) == 6
    for a, b in zip(sorted(cold, key=key), sorted(warm, key=key)):
        assert np.array_equal(a.point_rows, b.point_rows) and np.array_equal(a.pts_2d, b.pts_2d)
    assert {p: p.stat().st_mtime_ns for p in _files(photos)} == before


def test_prefetch_then_steps_read_the_store(cache, photos):
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    paths = [str(p) for p in _files(photos)]
    assert store.prefetch(paths, lambda: make_detectors([SPEC], legacy=False,
                                                        detector="refined"), _key(), workers=3) == 7
    assert store.prefetch(paths, lambda: dets, _key()) == 0             # nothing left to do
    assert all(store.detect_photo(p, dets, _key())[2] for p in paths)


def test_studio_checks_and_calibration_share_detections(cache, photos):
    from ds_msp.studio import photos as studio_photos
    from ds_msp.studio.advisor import sample_views

    values = {"number_camera": 2, "cam_prefix": "Cam_", "number_x_square": 6,
              "number_y_square": 5, "length_square": 0.04, "length_marker": 0.03,
              "square_size": 0.04, "charuco_legacy": False}
    key = studio_photos.board_store_key(values, studio_photos.board_specs(values))
    assert key == store.settings_key([SPEC], legacy=False, detector="refined")
    check = studio_photos.check_board(str(photos), values, per_camera=1)
    assert check["found"] >= 2
    points, _pixels, size, _tried = sample_views(str(photos), 1, values, per_camera=2)
    assert points and size == (720, 620)
    studio_photos.warm_detections(str(photos), values, background=False)
    assert len(_files(cache)) == 7
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    assert all(store.detect_photo(str(p), dets, key)[2] for p in _files(photos))


def test_detection_code_is_in_the_key():
    assert len(store._code_hash()) == 64
    assert os.environ.get(store.ENV)                    # the test run never uses ~/.cache


def test_photo_rewritten_during_detection_is_not_stored(cache, photos, monkeypatch):
    dets = make_detectors([SPEC], legacy=False, detector="refined")
    stamps = iter([(1, 1, 1), (2, 2, 2)])                     # before and after detecting
    monkeypatch.setattr(store, "_stamp", lambda _p: next(stamps))
    _, hits, stored = store.detect_photo(str(photos / "Cam_001" / "0000.png"), dets, _key())
    assert hits and not stored
    assert not cache.exists() or not _files(cache)


def test_background_detection_stores_only_the_photos_a_run_reads(cache, photos):
    """The background detection after a board check reads the photos the calibration will
    read (ADR-0047): readable pictures of another kind in a camera folder (here preview
    images beside the numbered photos) are neither detected nor stored, nor is a notes file."""
    from ds_msp.studio import photos as studio_photos

    cam = photos / "Cam_002"
    (cam / "notes.txt").write_text("board 6 x 5")
    for k in range(2):
        cv2.imwrite(str(cam / f"preview_{'ab'[k]}.png"), np.full((62, 72), 128, np.uint8))
    values = {"number_camera": 2, "cam_prefix": "Cam_", "number_x_square": 6,
              "number_y_square": 5, "length_square": 0.04, "length_marker": 0.03,
              "square_size": 0.04, "charuco_legacy": False}
    studio_photos.warm_detections(str(photos), values, background=False)
    assert len(_files(cache)) == 7                      # the 7 photos, nothing else
