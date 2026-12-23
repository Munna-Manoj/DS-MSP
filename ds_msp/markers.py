"""OpenCV marker definitions shared by the detector and the print renderer."""

import cv2
import numpy as np

from .data.boards import BoardSpec

CHARUCO_DICT = cv2.aruco.DICT_6X6_1000


def make_charuco_board(spec: BoardSpec, dictionary, id_offset: int, legacy: bool):
    if id_offset < 0 or id_offset + spec.n_markers > len(dictionary.bytesList):
        raise ValueError("ChArUco marker IDs must fit in the dictionary (0 through 999)")
    ids = np.arange(spec.n_markers, dtype=np.int32) + id_offset
    board = cv2.aruco.CharucoBoard(
        (spec.n_x, spec.n_y), spec.length_square, spec.length_marker, dictionary, ids)
    # Blender benchmark images were rendered with the pre-4.7 ("legacy") corner pattern;
    # the modern constructor flips it. setLegacyPattern realigns marker/corner ids so the
    # detected charuco ids match MC-Calib's (and the legacy renderer's).
    if legacy and hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(True)
    return board
