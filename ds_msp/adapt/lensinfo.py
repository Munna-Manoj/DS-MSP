"""Convert a calibrated camera to another model from its ``lensinfo`` export.

:func:`convert_from_lensinfo` reproduces what a direct calibration of the target model on the
original data would give, without the data: it renders the export's representative board views
through the source lens (noise-free) and re-fits the target with every view's pose free — the
freedom a real calibration has and a lens-only :func:`~ds_msp.adapt.convert` lacks. Only the
detected corners of each view are used, so the target is never pulled toward regions where the
source lens was extrapolating. The target needs only ``project``/``from_params``/
``param_bounds``, so models added after the file was written work too.
"""

from __future__ import annotations

import time
from typing import Tuple, Type, Union

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ..core.contracts import CameraModel
from ..io.lensinfo import LensInfo, decode, read_lensinfo, rodrigues
from ..models.registry import model_class
from .convert import convert


def _as_info(lensinfo) -> LensInfo:
    if isinstance(lensinfo, LensInfo):
        return lensinfo
    if isinstance(lensinfo, (bytes, bytearray)):
        return decode(bytes(lensinfo))
    return read_lensinfo(lensinfo)


def convert_from_lensinfo(
    lensinfo: Union[LensInfo, bytes, str],
    target: Union[str, Type[CameraModel]],
    *,
    max_nfev: int = 100,
) -> Tuple[CameraModel, dict]:
    """Fit ``target`` to the calibration summarised by ``lensinfo``.

    Parameters
    ----------
    lensinfo : LensInfo or bytes or str
        The decoded export, its raw payload bytes, or a path (``.dsl`` or ``lens.png``).
    target : str or type
        Target model class or registry name (``"ds"``, ``"eucm"``, ``"kb"``, ...).
    max_nfev : int
        Evaluation cap of the bundle adjustment (100 converged on every measured case).

    Returns
    -------
    model : CameraModel
        The fitted target model.
    report : dict
        Rendered-corner RMS of the fit, the number of views and corners used, and the wall
        time.
    """
    t_start = time.perf_counter()
    info = _as_info(lensinfo)
    target_cls = model_class(target) if isinstance(target, str) else target
    src = info.source_model()
    W, H = int(info.width), int(info.height)
    Xb = info.board_points()

    XS, US, WS, P0 = [], [], [], []
    for p, w, m in info.views():
        X = Xb[m]
        uv, v = src.project(X @ rodrigues(p[:3]).T + p[3:])
        v = np.asarray(v, bool) & np.all(np.isfinite(uv), 1)
        if v.sum() < 4:
            continue
        XS.append(X[v])
        US.append(uv[v])
        WS.append(np.full(v.sum(), np.sqrt(w)))
        P0.append(p)
    if not XS:
        raise ValueError("lensinfo has no usable views")
    K = len(XS)
    vid = np.concatenate([np.full(len(x), k) for k, x in enumerate(XS)])
    Xa, Ua, Wa = np.vstack(XS), np.vstack(US), np.concatenate(WS)[:, None]
    N = len(Xa)

    t0, _ = convert(src, target_cls, width=W, height=H)
    npi = len(t0.params)
    lb, ub = target_cls.param_bounds()

    def res(z):
        t = target_cls.from_params(z[:npi])
        q = z[npi:].reshape(K, 6)[vid]
        th = np.linalg.norm(q[:, :3], axis=1, keepdims=True)
        k_ = q[:, :3] / np.maximum(th, 1e-12)
        c, s = np.cos(th), np.sin(th)
        Pc = (
            Xa * c
            + np.cross(k_, Xa) * s
            + k_ * (k_ * Xa).sum(1, keepdims=True) * (1 - c)
            + q[:, 3:]
        )
        uv, _ = t.project(Pc)
        r = (uv - Ua) * Wa
        return np.where(np.isfinite(r), r, 1e3).ravel()

    S = lil_matrix((2 * N, npi + 6 * K), dtype=int)
    S[:, :npi] = 1
    rows = np.repeat(2 * np.arange(N), 2) + np.tile([0, 1], N)
    cols = npi + 6 * np.repeat(vid, 2)
    for j in range(6):
        S[rows, cols + j] = 1
    z0 = np.r_[np.clip(t0.params, lb, ub), np.concatenate(P0)]
    L = np.r_[lb, [-np.inf] * 6 * K]
    U = np.r_[ub, [np.inf] * 6 * K]
    # Unbounded TRF converges in tens of evaluations; bounds with x_scale="jac" crawl. If the
    # model leaves its valid range, re-solve bounded from there and from the seed.
    s = least_squares(res, z0, jac_sparsity=S, method="trf", x_scale="jac", max_nfev=max_nfev)
    if np.any(s.x[:npi] < lb) or np.any(s.x[:npi] > ub):
        z1 = s.x.copy()
        z1[:npi] = np.clip(z1[:npi], lb + 1e-9 * (ub - lb), ub - 1e-9 * (ub - lb))
        cands = [
            least_squares(
                res,
                z,
                bounds=(L, U),
                jac_sparsity=S,
                method="trf",
                x_scale="jac",
                max_nfev=max_nfev,
            )
            for z in (z1, z0)
        ]
        s = min(cands, key=lambda q: q.cost)
    p = np.clip(s.x[:npi], lb, ub)
    model = target_cls.from_params(p)
    rr = res(np.r_[p, s.x[npi:]]).reshape(-1, 2) / Wa
    report = {
        "source": info.model,
        "target": getattr(target_cls, "name", target_cls.__name__),
        "n_views": K,
        "n_corners": int(N),
        "fit_rms_px": float(np.sqrt(np.mean(np.sum(rr**2, 1)))),
        "nfev": int(s.nfev),
        "seconds": time.perf_counter() - t_start,
        "lensinfo_bytes": info.n_bytes,
    }
    return model, report
