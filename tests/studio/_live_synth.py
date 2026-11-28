"""Synthetic board views for the live-capture tests: a wide Kannala-Brandt camera, a 7 x 5
ChArUco board and a fixed set of poses that cover the image, four tilt directions and three
distances."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ds_msp.core.lie import so3_exp
from ds_msp.detect.charuco import BoardSpec, board_object_points
from ds_msp.models.kb import KannalaBrandtModel

SIZE = (640, 480)
SPEC = BoardSpec(7, 5, 0.04, 0.03, 0.05)
BOARD = {"number_x_square": 7, "number_y_square": 5, "length_square": 0.04,
         "length_marker": 0.03, "square_size": 0.05}


def camera() -> KannalaBrandtModel:
    return KannalaBrandtModel(250.0, 250.5, 321.0, 239.0, 0.03, -0.01, 0.004, -0.001)


def board_pose(az_deg: float, el_deg: float, dist: float, tilt_x_deg: float = 0.0,
               tilt_y_deg: float = 0.0) -> np.ndarray:
    """Board-to-camera pose with the board centre at ``dist`` along the direction (``az``
    right, ``el`` down) and the board turned by ``tilt_y`` about the camera y axis (positive:
    its right edge comes nearer) and ``tilt_x`` about the x axis (positive: its top edge comes
    nearer)."""
    X = board_object_points(SPEC)
    centre = X.mean(axis=0)
    az, el = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    R = so3_exp(np.array([np.radians(tilt_x_deg), 0.0, 0.0])) @ so3_exp(
        np.array([0.0, np.radians(tilt_y_deg), 0.0]))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = dist * d - R @ centre
    return T


#: (az, el, dist, tilt_x, tilt_y): a grid of positions, four tilt directions, near and far.
POSES: List[Tuple[float, float, float, float, float]] = [
    (0, 0, 0.45, 0, 0), (-40, -28, 0.42, 5, -8), (0, -30, 0.42, -6, 4), (40, -28, 0.42, 5, 8),
    (-45, 0, 0.42, 0, -10), (45, 0, 0.42, 0, 10), (-40, 28, 0.42, -5, -8), (0, 30, 0.42, 6, -4),
    (40, 28, 0.42, -5, 8), (0, 0, 0.45, 0, 35), (0, 0, 0.45, 0, -35), (0, 0, 0.45, 35, 0),
    (0, 0, 0.45, -35, 0), (10, 5, 0.3, 10, 10), (-10, -5, 0.75, -10, 10),
    (-55, 0, 0.4, 0, -20), (55, 0, 0.4, 0, 20), (0, -40, 0.4, -20, 0), (0, 40, 0.4, 20, 0),
]


def views(noise_px: float = 0.1, poses=POSES, seed: int = 3):
    """Projected corners of every pose that keeps at least 12 corners in the image:
    ``[(T, ids, uv)]``."""
    model = camera()
    X = board_object_points(SPEC)
    rng = np.random.default_rng(seed)
    out = []
    for p in poses:
        T = board_pose(*p)
        Xc = X @ T[:3, :3].T + T[:3, 3]
        uv, ok = model.project(Xc)
        uv = np.asarray(uv, float)
        ok = np.asarray(ok, bool).ravel() & (uv[:, 0] >= 2) & (uv[:, 0] < SIZE[0] - 2) \
            & (uv[:, 1] >= 2) & (uv[:, 1] < SIZE[1] - 2) & (Xc[:, 2] > 0)
        ids = np.flatnonzero(ok)
        if len(ids) < 12:
            continue
        out.append((T, ids, uv[ids] + rng.normal(0, noise_px, (len(ids), 2))))
    return out


def render_frames(folder, poses=POSES, seed: int = 5) -> int:
    """Render each pose's view into ``folder`` as ``NNNN.png``; returns how many were written."""
    import cv2

    from tests.rig import _render

    model = camera()
    tex = _render.board_textures([SPEC])
    rays = _render.pixel_rays(model, SIZE)
    rng = np.random.default_rng(seed)
    for k, p in enumerate(poses):
        img = _render.render(model, SIZE, {0: board_pose(*p)}, [SPEC], tex, noise=1.0, rng=rng,
                             rays=rays)
        cv2.imwrite(str(folder / f"{k:04d}.png"), img)
    return len(poses)
