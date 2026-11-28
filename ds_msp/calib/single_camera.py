"""Config-agnostic single-camera calibration driver — the literal realization of "front end
produces correspondences, backend is the same": :func:`calibrate_camera` is the same three
lines regardless of whether ``board`` is a checkerboard, ChArUco, or AprilGrid target.

A single camera is seeded exactly as each camera of a rig is
(:func:`ds_msp.calib.camera_seed.fit_camera`), then refined over every detected corner by
:func:`ds_msp.calib.bundle.calibrate`. There is no second, single-camera-only init path. An
earlier version seeded from a pinhole ``K`` of
:func:`~ds_msp.geometry.resection.intrinsics_seed`, which is degenerate on a single planar board
and returns its ``f = W`` fallback; from there Kannala-Brandt refined to a wrong basin with
``k4`` on its bound.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Type, Union

import numpy as np

from ..core.contracts import CameraModel
from ..models.registry import model_class
from .board import Board, ProgressCB, to_correspondences
from .bundle import calibrate
from .camera_seed import fit_camera


def calibrate_views(model: Union[str, Type[CameraModel]], X_world_list: Sequence[np.ndarray],
                    keypoints_list: Sequence[np.ndarray],
                    visibility_list: Optional[Sequence[np.ndarray]], width: int, height: int,
                    **calib_kwargs) -> Dict:
    """Calibrate one camera from single-board views with no prior intrinsics. Deterministic.

    Seeds with :func:`~ds_msp.calib.camera_seed.fit_camera` (the rig front end's per-camera
    seed: lens-independent radial seed with enumerated shape basins, else the robust pinhole
    two-start), then refines intrinsics and every view's pose over all visible corners with
    :func:`~ds_msp.calib.bundle.calibrate`. ``calib_kwargs`` go to ``calibrate`` unchanged,
    except that ``multi_start`` defaults to ``False``: the seed has already enumerated the shape
    basins. The result is ``calibrate``'s dict plus ``init`` (the seed's ``fit`` record).
    """
    cls = model_class(model) if isinstance(model, str) else model
    X = [np.asarray(x, float) for x in X_world_list]
    U = [np.asarray(u, float) for u in keypoints_list]
    V = ([np.ones(len(x), bool) for x in X] if visibility_list is None
         else [np.asarray(v, bool) for v in visibility_list])
    covs = calib_kwargs.get("pixel_covariances")
    seed = fit_camera(cls, [x[v] for x, v in zip(X, V)], [u[v] for u, v in zip(U, V)],
                      None if covs is None else [None if c is None else np.asarray(c)[v]
                                                 for c, v in zip(covs, V)],
                      width, height)
    calib_kwargs.setdefault("multi_start", False)
    result = calibrate(seed["model"], X, U, V, **calib_kwargs)
    result["init"] = seed["fit"]
    return result


def calibrate_camera(board: Board, image_paths: Sequence[str], model_name: str,
                     width: int, height: int, *,
                     progress_cb: Optional[ProgressCB] = None, **calib_kwargs) -> Dict:
    """Detect ``board`` in every image and calibrate the named camera model with
    :func:`calibrate_views` (the rig front end's lens seed, then
    :func:`ds_msp.calib.bundle.calibrate` over every detected corner). ``calib_kwargs`` are
    forwarded to ``calibrate`` verbatim (``robust``, ``robust_scale``, ``gnc``, ``multi_start``,
    ``n_restarts``, ``seed``, ``max_nfev``, ``verbose``, ...). Adds ``n_images_detected``/
    ``n_images_total`` to the result so a caller can report detection yield. ``progress_cb``
    (if given) fires once per completed image during detection — see ``ds_msp.calib.report``
    for a terminal-line implementation."""
    obs = board.detect(image_paths, progress_cb=progress_cb)
    if not obs:
        raise ValueError("no board detected in any of the given images")
    X_world_list, keypoints_list, visibility_list = to_correspondences(obs)
    calib_kwargs.setdefault("pixel_covariances", [o.pixel_covariances for o in obs])
    result = calibrate_views(model_class(model_name), X_world_list, keypoints_list,
                             visibility_list, width, height, **calib_kwargs)
    # Kept so a caller can write the conversion-ready export (ds_msp.io.lensinfo) from the
    # same views and solved poses; plain arrays, no images.
    result["X_world_list"] = X_world_list
    result["visibility_list"] = visibility_list
    result["keypoints_list"] = keypoints_list
    result["n_images_detected"] = len(obs)
    result["n_images_total"] = len(image_paths)
    return result
