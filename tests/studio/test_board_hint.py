"""A board check that finds nothing says why when the photos show it, and counts boards."""

import cv2
import numpy as np
import pytest

from ds_msp.data.boards import BoardSpec
from ds_msp.markers import CHARUCO_DICT, make_charuco_board
from ds_msp.studio import photos

pytestmark = pytest.mark.req("FR-BOARDS-001")


def _photo(path, n_x, n_y, *, id_offset=0, legacy=True, two=False):
    """A flat, sharp view of one board (or two side by side), 40 px per square."""
    spec = BoardSpec(n_x, n_y, 0.03, 0.0225, 0.03)
    dictionary = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT)
    sheets = []
    for k in range(2 if two else 1):
        board = make_charuco_board(spec, dictionary, id_offset + k * spec.n_markers, legacy)
        sheets.append(board.generateImage((n_x * 40, n_y * 40), marginSize=0, borderBits=1))
    img = np.full((n_y * 40 + 120, sum(s.shape[1] for s in sheets) + 60 * (len(sheets) + 1)), 255, np.uint8)
    x = 60
    for s in sheets:
        img[60:60 + s.shape[0], x:x + s.shape[1]] = s
        x += s.shape[1] + 60
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def _values(**extra):
    return dict(number_camera=1, number_x_square=6, number_y_square=8, square_size=0.03,
                length_square=0.03, length_marker=0.0225, charuco_detector="standard", **extra)


@pytest.fixture(autouse=True)
def _no_store(monkeypatch):
    monkeypatch.setenv("DS_MSP_DETECTION_CACHE", "off")


def test_other_layout_is_named(tmp_path):
    _photo(tmp_path / "Cam_001/frame001.png", 6, 8, legacy=False)
    out = photos.check_board(str(tmp_path), _values(charuco_legacy=True))
    assert out["found"] == 0
    assert "OpenCV 4.6+ layout" in out["hint"] and "Turn off" in out["hint"]
    assert photos.check_board(str(tmp_path), _values(charuco_legacy=False))["found"] == 1


def test_board_from_later_in_a_set_is_numbered(tmp_path):
    _photo(tmp_path / "Cam_001/frame001.png", 6, 8, id_offset=48)
    out = photos.check_board(str(tmp_path), _values())
    assert out["found"] == 0
    assert "numbered 48 to 71" in out["hint"] and "set its number to 2" in out["hint"]
    assert photos.check_board(str(tmp_path), _values(boards_index=[2]))["found"] == 1


def test_smaller_board_is_named(tmp_path):
    """A 5 x 5 board (12 markers) checked as 7 x 7 squares (24 markers)."""
    _photo(tmp_path / "Cam_001/frame001.png", 5, 5)
    out = photos.check_board(str(tmp_path), {**_values(), "number_x_square": 7, "number_y_square": 7})
    assert out["found"] == 0
    assert "numbered 0 to 11 only" in out["hint"] and "7 × 7 squares has 24 markers" in out["hint"]


def test_no_markers_gives_no_hint(tmp_path):
    path = tmp_path / "Cam_001/frame001.png"
    path.parent.mkdir(parents=True)
    cv2.imwrite(str(path), np.full((400, 400), 200, np.uint8))
    out = photos.check_board(str(tmp_path), _values())
    assert out["found"] == 0 and "hint" not in out


def test_boards_seen_of_two(tmp_path):
    """The best-board corner count alone reads 35 of 35 when only one of two is in view."""
    _photo(tmp_path / "Cam_001/frame001.png", 6, 8)
    one, = photos.check_board(str(tmp_path), _values(number_board=2, boards_index=[0, 1]))["cameras"]
    assert (one["corners_max"], one["corners_of"]) == (35, 35)
    assert (one["boards_seen"], one["boards_of"]) == ([0], 2)
    _photo(tmp_path / "Cam_001/frame001.png", 6, 8, two=True)
    both, = photos.check_board(str(tmp_path), _values(number_board=2, boards_index=[0, 1]))["cameras"]
    assert both["boards_seen"] == [0, 1]
