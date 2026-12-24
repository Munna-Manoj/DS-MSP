"""OpenCV marker definitions shared by the detector and the print renderer.

A board names its marker dictionary by OpenCV's name, such as ``DICT_6X6_1000`` or
``DICT_APRILTAG_36h11``. :func:`dictionary_name` accepts the name in any case, with or without
the ``DICT_`` prefix, and returns the one spelling used in settings, labels and the detection
store; :func:`aruco_dictionary` gives OpenCV's dictionary for it.
"""

from __future__ import annotations

import functools

import cv2
import numpy as np

from .data.boards import DEFAULT_DICTIONARY, BoardSpec

#: OpenCV's predefined dictionaries, by the name settings use. AprilTag families appear once,
#: in their usual lower-case spelling (OpenCV also defines upper-case aliases).
DICTIONARIES = tuple(
    name for name in (
        *(f"DICT_{n}X{n}_{k}" for n in (4, 5, 6, 7) for k in (50, 100, 250, 1000)),
        "DICT_ARUCO_ORIGINAL", "DICT_ARUCO_MIP_36h12",
        "DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9", "DICT_APRILTAG_36h10", "DICT_APRILTAG_36h11",
    ) if hasattr(cv2.aruco, name))

_BY_KEY = {name.upper(): name for name in DICTIONARIES}

#: One dictionary of each kind of marker, the largest: a smaller dictionary of the same kind
#: holds the first markers of the largest, numbered alike, so the largest reads them all.
MARKER_KINDS = tuple(d for d in DICTIONARIES if not any(
    d.startswith(f"DICT_{n}X{n}_") and not d.endswith("_1000") for n in (4, 5, 6, 7)))

#: AprilGrid tag families: printed from OpenCV's dictionary of the same family and detected by
#: the ``aprilgrid`` package, which number every tag alike (``tests/test_boards.py``). The
#: package also reads 25h7, which OpenCV cannot print, and OpenCV prints 36h10, which the
#: package cannot read; neither is offered.
APRILGRID_FAMILIES = {"t16h5": "DICT_APRILTAG_16h5", "t25h9": "DICT_APRILTAG_25h9",
                      "t36h11": "DICT_APRILTAG_36h11"}

#: OpenCV's constant for the default dictionary, the one of MC-Calib's boards.
CHARUCO_DICT = getattr(cv2.aruco, DEFAULT_DICTIONARY)


def dictionary_name(name=None) -> str:
    """The settings spelling of a dictionary name, or ValueError naming the choices. An empty
    name is the default, ``DICT_6X6_1000``."""
    text = str(name).strip() if name not in (None, "") else DEFAULT_DICTIONARY
    key = text.upper()
    found = _BY_KEY.get(key) or _BY_KEY.get("DICT_" + key)
    if found is None:
        raise ValueError(f"Unknown marker dictionary {text!r}; choose one of "
                         + ", ".join(DICTIONARIES))
    return found


@functools.lru_cache(maxsize=None)
def _dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def aruco_dictionary(name=None):
    """OpenCV's predefined dictionary for a name :func:`dictionary_name` accepts."""
    return _dictionary(dictionary_name(name))


def marker_count(name=None) -> int:
    """How many distinct markers the dictionary holds (IDs 0 to this minus one)."""
    return len(aruco_dictionary(name).bytesList)


def make_charuco_board(spec: BoardSpec, dictionary, id_offset: int, legacy: bool):
    count = len(dictionary.bytesList)
    if id_offset < 0 or id_offset + spec.n_markers > count:
        raise ValueError(f"ChArUco marker IDs must fit in the {spec.dictionary} dictionary "
                         f"(0 through {count - 1}); this board needs {spec.n_markers} IDs "
                         f"from {id_offset}")
    ids = np.arange(spec.n_markers, dtype=np.int32) + id_offset
    board = cv2.aruco.CharucoBoard(
        (spec.n_x, spec.n_y), spec.length_square, spec.length_marker, dictionary, ids)
    # Blender benchmark images were rendered with the pre-4.7 ("legacy") corner pattern;
    # the modern constructor flips it. setLegacyPattern realigns marker/corner ids so the
    # detected charuco ids match MC-Calib's (and the legacy renderer's).
    if legacy and hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(True)
    return board


def aprilgrid_family(name=None) -> str:
    """The settings spelling of an AprilGrid family (``t36h11`` and so on), or ValueError."""
    text = str(name).strip().lower() if name not in (None, "") else "t36h11"
    key = "t" + text.removeprefix("tag").removeprefix("t")      # tag36h11, t36h11, 36h11
    if key not in APRILGRID_FAMILIES:
        raise ValueError(f"Unknown AprilGrid family {text!r}; choose one of "
                         + ", ".join(APRILGRID_FAMILIES))
    return key
