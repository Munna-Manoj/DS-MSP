"""Per-camera ``lensinfo`` export for a rig calibration (see :mod:`ds_msp.io.lensinfo`).

Every board seen by a camera in a frame becomes one view: the board's own (planar) corners and
the board->camera pose ``T_c_b = T_c_g[cam] @ T_g_o[frame] @ T_o_b[board]`` from the solved rig.
So a rig calibration writes, per camera, the same 1 KB file ``ds-msp-calibrate`` writes, and
``ds-msp convert --lensinfo`` re-derives that camera as another model. Each file also records
the camera's robust corner noise from the rig residuals.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..io.lensinfo import build_lensinfo, residual_scale, write_lensinfo


def _rvec(R: np.ndarray) -> np.ndarray:
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-12:
        return np.zeros(3)
    if np.pi - ang < 1e-6:  # near pi: axis from R + I
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        return V[:, -1] * ang
    return (
        ang
        / (2 * np.sin(ang))
        * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    )


def camera_views(rig, object_obs, cam: int):
    """Board-frame corners, visibility, board->camera poses and detected pixels of every board
    ``cam`` saw."""
    X_list, V_list, poses, U_list = [], [], [], []
    for o in object_obs:
        key = (o.object_id, o.frame_id)
        if o.cam_id != cam or key not in rig.object_poses or cam not in rig.T_c_g:
            continue
        obj = rig.objects.get(o.object_id) if isinstance(rig.objects, dict) else None
        obj = obj if obj is not None else next(iter(rig.objects.values()))
        rows = np.asarray(o.point_rows, int)
        bids = obj.pts_obj_2_board[rows, 0]
        T_c_o = np.asarray(rig.T_c_g[cam], float) @ np.asarray(rig.object_poses[key], float)
        for b in np.unique(bids):
            T_o_b = np.asarray(obj.T_co_b[int(b)], float)
            sel = rows[bids == b]
            uv = np.asarray(o.pts_2d, float).reshape(-1, 2)[bids == b]
            P_o = obj.pts_3d[sel]
            T_b_o = np.linalg.inv(T_o_b)
            P_b = P_o @ T_b_o[:3, :3].T + T_b_o[:3, 3]
            ext = max(np.ptp(P_b[:, 0]), np.ptp(P_b[:, 1]), 1e-9)
            if np.abs(P_b[:, 2]).max() > 1e-3 * ext:  # refined structure left the plane
                continue
            P_b[:, 2] = 0.0
            T_c_b = T_c_o @ T_o_b
            X_list.append(P_b)
            V_list.append(np.ones(len(P_b), bool))
            poses.append((_rvec(T_c_b[:3, :3]), T_c_b[:3, 3]))
            U_list.append(uv)
    return X_list, V_list, poses, U_list


def write_rig_lensinfo(
    rig, object_obs, save_dir: str, *, cam_prefix: str = "Cam_", png: bool = True, qr: bool = False,
    camera_names: Optional[Dict[int, str]] = None,
) -> Dict[int, str]:
    """Write ``<save_dir>/lensinfo/<camera name>.dsl`` (+ ``.png``, with QR codes if
    ``qr``) for every camera; without ``camera_names`` the file keeps its established name
    ``<cam_prefix><cam:03d>`` (``Cam_000.dsl`` for camera 0).
    A camera whose boards do not lie on one planar lattice is skipped with a warning."""
    from .camera_names import file_stems

    stems = file_stems(camera_names) if camera_names else {}
    out_dir = Path(save_dir) / "lensinfo"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[int, str] = {}
    for cam in sorted(rig.cameras):
        w, h = rig.img_size.get(cam, (0, 0))
        X, V, P, U = camera_views(rig, object_obs, cam)
        if not X or not w or not h:
            continue
        scale = residual_scale(rig.cameras[cam], X, U, V, P)
        try:
            blob = build_lensinfo(rig.cameras[cam], X, V, P, int(w), int(h), robust_scale=scale)
        except ValueError as exc:
            warnings.warn(
                f"lensinfo not written for camera {cam}: {exc}", RuntimeWarning, stacklevel=2
            )
            continue
        stem = stems.get(cam, f"{cam_prefix}{cam:03d}")
        path = write_lensinfo(out_dir / f"{stem}.dsl", blob)
        if png:
            from ..io.lens_png import encode_png

            encode_png(blob, out_dir / f"{stem}.png", qr=qr)
        written[cam] = str(path)
    return written
