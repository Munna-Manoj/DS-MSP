"""A result's photo seen through its fitted lens as a plain pinhole camera.

Straight lines in the scene come out straight when the lens values are right, so the preview is
a quick visual check of a calibration (any camera count). The pinhole view keeps the fitted
focal length; ``balance`` trades field of view (0) against border (1), as in
:func:`ds_msp.core.pinhole.balanced_pinhole_K`, and ``zoom`` scales the focal length.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Optional, Sequence, Tuple

MAX_SIDE = 1600
_renders = BoundedSemaphore(2)


@lru_cache(maxsize=4)
def _maps(model_name: str, params: Tuple[float, ...], w: int, h: int, balance: float,
          zoom: float):
    """Remap tables from the full-size photo to a pinhole view at most ``MAX_SIDE`` wide."""
    import numpy as np

    from ..core.pinhole import balanced_pinhole_K
    from ..models.registry import model_class
    from ..ops.undistort import Undistorter

    model = model_class(model_name).from_params(np.asarray(params, dtype=np.float64))
    scale = min(1.0, MAX_SIDE / max(w, h))
    ow, oh = max(2, round(w * scale)), max(2, round(h * scale))
    fx, fy = float(model.K[0, 0]), float(model.K[1, 1])
    if not (fx > 0 and fy > 0 and math.isfinite(fx) and math.isfinite(fy)):
        raise ValueError("the fitted focal length is not usable")
    target = balanced_pinhole_K(fx * scale, fy * scale, ow, oh, balance)
    target[0, 0] *= zoom
    target[1, 1] *= zoom
    mapx, mapy, _ = Undistorter(model, ow, oh).maps(target)      # output size, source pixels
    return mapx, mapy


def undistorted_jpeg(folder: Path, cam: int, frame: int, readable: Optional[Sequence[Path]],
                     balance: float = 0.5, zoom: float = 1.0) -> bytes:
    """JPEG of photo ``frame`` of camera ``cam`` of the result in ``folder``, undistorted.
    Raises ``FileNotFoundError`` when the photo or lens is not there, ``ValueError`` when they
    cannot be used, and ``BlockingIOError`` when two previews are already being drawn."""
    import cv2

    from ..io.mccalib import load_camera
    from .scene import photo_path
    from .sources import scan_intrinsics

    cams_file = folder / "calibrated_cameras_data.yml"
    if not cams_file.is_file():
        raise FileNotFoundError("this result has no lens file")
    path = photo_path(folder, cam, frame, readable)
    if path is None:
        raise FileNotFoundError("this photo is not under the folders Studio was started with")
    model = load_camera(str(cams_file), cam)
    sizes = {c["index"]: (c["width"], c["height"]) for c in scan_intrinsics(cams_file)["cameras"]}
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not read the photo")
    h, w = img.shape[:2]
    want = sizes.get(cam)
    if want and want[0] and (want[0], want[1]) != (w, h):
        raise ValueError(f"the photo is {w} x {h}, but the lens was fitted at {want[0]} x {want[1]}")
    if not _renders.acquire(blocking=False):
        raise BlockingIOError("busy drawing another preview")
    try:
        mapx, mapy = _maps(model.name, tuple(float(p) for p in model.params), w, h,
                           round(float(balance), 3), round(float(zoom), 3))
        out = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    except cv2.error as exc:
        raise ValueError(f"could not draw the preview: {exc}") from None
    finally:
        _renders.release()
    ok, data = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the preview")
    return data.tobytes()
