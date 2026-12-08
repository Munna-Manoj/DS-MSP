"""Convert a calibrated camera to another model from its ``lensinfo`` export.

:func:`convert_from_lensinfo` reproduces what a direct calibration of the target model on the
original data would give, without the data: it renders the export's representative board views
through the source lens (noise-free) and re-fits the target with every view's pose free — the
freedom a real calibration has and a lens-only :func:`~ds_msp.adapt.convert` lacks. Only the
detected corners of each view are used, so the target is never pulled toward regions where the
source lens was extrapolating. The target needs only ``project``/``from_params``/
``param_bounds``, so models added after the file was written work too.

A pinhole (perspective) target such as ``radtan`` divides by depth: a ray at or beyond 90 deg
off the optical axis has no image, and near 90 deg its image radius ``f*tan(theta)`` grows
without bound. Converting a wide fisheye into one therefore fits only a central field of view.
The converter leaves out the corners the target cannot image and, unless told otherwise, picks
the widest field of view that the target fits within a tolerance (:func:`fov_sweep`); the
report says what was left out. Converting a pinhole calibration into a fisheye model needs no
limit: the fit uses only the corners the pinhole calibration saw, so it covers exactly the
field of view that calibration had data for.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple, Type, Union

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ..core.contracts import CameraModel
from ..io.lensinfo import LensInfo, decode, read_lensinfo, rodrigues, with_conversion
from ..models.registry import model_class
from .convert import SANE_FIT_FRACTION, convert

#: Default tolerance for the field of view a pinhole target is fitted over (px RMS).
DEFAULT_FOV_TOL_PX = 1.0
#: Step of the field-of-view sweep (full angle, degrees).
FOV_STEP_DEG = 10.0
#: Narrowest field of view the sweep tries (full angle, degrees).
MIN_FOV_DEG = 40.0


def _as_info(lensinfo) -> LensInfo:
    if isinstance(lensinfo, LensInfo):
        return lensinfo
    if isinstance(lensinfo, (bytes, bytearray)):
        return decode(bytes(lensinfo))
    return read_lensinfo(lensinfo)


def _is_perspective(target_cls) -> bool:
    return bool(getattr(target_cls, "perspective", False))


class _Views:
    """The export's views rendered through the source lens, once: per corner its board point,
    its rendered pixel, its weight, its view and its angle off the optical axis."""

    def __init__(self, info: LensInfo):
        src = info.source_model()
        Xb = info.board_points()
        X, U, Wt, V, A, P = [], [], [], [], [], []
        for p, w, m in info.views():
            Xw = Xb[m]
            Xc = Xw @ rodrigues(p[:3]).T + p[3:]
            uv, v = src.project(Xc)
            v = np.asarray(v, bool) & np.all(np.isfinite(uv), 1)
            if v.sum() < 4:
                continue
            k = len(P)
            P.append(np.asarray(p, float))
            X.append(Xw[v])
            U.append(uv[v])
            Wt.append(np.full(v.sum(), np.sqrt(w)))
            V.append(np.full(v.sum(), k))
            A.append(np.degrees(np.arccos(np.clip(Xc[v, 2] / np.linalg.norm(Xc[v], axis=1), -1, 1))))
        if not P:
            raise ValueError("lensinfo has no usable views")
        self.src, self.info = src, info
        self.X, self.U = np.vstack(X), np.vstack(U)
        self.w, self.view = np.concatenate(Wt), np.concatenate(V)
        self.angle, self.poses = np.concatenate(A), np.array(P)
        self.reach_deg = float(self.angle.max())


def _fit(D: _Views, target_cls, keep: np.ndarray, max_fov_deg, max_nfev: int):
    """Bundle-adjust ``target_cls`` to the kept corners, each kept view's pose free."""
    W, H = int(D.info.width), int(D.info.height)
    used = np.unique(D.view[keep])
    used = [k for k in used if np.sum(keep & (D.view == k)) >= 4]
    if not used:
        raise ValueError("no view keeps 4 corners inside this field of view")
    sel = keep & np.isin(D.view, used)
    remap = {k: i for i, k in enumerate(used)}
    vid = np.array([remap[k] for k in D.view[sel]])
    Xa, Ua, Wa = D.X[sel], D.U[sel], D.w[sel][:, None]
    K, N = len(used), int(sel.sum())

    t0, _ = convert(D.src, target_cls, width=W, height=H, max_fov_deg=max_fov_deg)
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
        uv, ok = t.project(Pc)
        r = (uv - Ua) * Wa
        # a corner the target cannot image -- no finite pixel, or outside its valid range even
        # when the formula still gives a finite one -- costs a constant, never its pixel
        ok = np.asarray(ok, bool)[:, None] & np.isfinite(r)
        return np.where(ok, r, 1e3).ravel()

    S = lil_matrix((2 * N, npi + 6 * K), dtype=int)
    S[:, :npi] = 1
    rows = np.repeat(2 * np.arange(N), 2) + np.tile([0, 1], N)
    cols = npi + 6 * np.repeat(vid, 2)
    for j in range(6):
        S[rows, cols + j] = 1
    z0 = np.r_[np.clip(t0.params, lb, ub), D.poses[used].ravel()]
    L = np.r_[lb, [-np.inf] * 6 * K]
    U = np.r_[ub, [np.inf] * 6 * K]
    # Unbounded TRF converges in tens of evaluations; bounds with x_scale="jac" crawl. If the
    # model leaves its valid range, re-solve bounded from there and from the seed. The bounded
    # solve runs with both Jacobian and unit scaling and keeps the lowest cost: with a parameter
    # held at its bound, the Jacobian-scaled solve can stop well above the bounded optimum (KB to
    # EUCM with alpha at 1: 0.28% above it even at 3000 evaluations, where the unit-scaled solve
    # reached it in 10; one RadTan field-of-view step: 177 times the unit-scaled cost).
    s = least_squares(res, z0, jac_sparsity=S, method="trf", x_scale="jac", max_nfev=max_nfev)
    if np.any(s.x[:npi] < lb) or np.any(s.x[:npi] > ub):
        z1 = s.x.copy()
        z1[:npi] = np.clip(z1[:npi], lb + 1e-9 * (ub - lb), ub - 1e-9 * (ub - lb))
        cands = [
            least_squares(res, z, bounds=(L, U), jac_sparsity=S, method="trf", x_scale=xs,
                          max_nfev=max_nfev)
            for z in (z1, z0)
            for xs in ("jac", 1.0)
        ]
        s = min(cands, key=lambda q: q.cost)
    p = np.clip(s.x[:npi], lb, ub)
    e = np.linalg.norm(res(np.r_[p, s.x[npi:]]).reshape(-1, 2) / Wa, axis=1)
    stats = {
        "n_views": K,
        "n_corners": N,
        "fit_rms_px": float(np.sqrt(np.mean(e**2))),
        "median_px": float(np.median(e)),
        "p95_px": float(np.percentile(e, 95)),
        "fit_reach_deg": float(D.angle[sel].max()),
        "nfev": int(s.nfev),
        "max_nfev": int(max_nfev),
        # the returned solve stopped on the cap, not on a convergence test (least_squares status 0)
        "hit_max_nfev": bool(s.status == 0),
        "at_bounds": _at_bounds(target_cls, p, lb, ub),
    }
    return target_cls.from_params(p), stats


#: A fitted parameter within this fraction of its bound range of a bound is reported at that bound.
BOUND_TOL_FRACTION = 1e-4


def _at_bounds(target_cls, p: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> List[dict]:
    """The fitted parameters that end at (within :data:`BOUND_TOL_FRACTION` of the range of) a
    ``param_bounds`` limit: name, value, the bound it sits at and the valid range."""
    names = list(getattr(target_cls, "param_names", ())) or [f"p{i}" for i in range(len(p))]
    out = []
    for i, (v, lo, hi) in enumerate(zip(p, lb, ub)):
        tol = BOUND_TOL_FRACTION * (hi - lo) if np.isfinite(hi - lo) else 0.0
        for side, b in (("lower", lo), ("upper", hi)):
            if np.isfinite(b) and abs(v - b) <= tol:
                out.append({"param": names[i], "value": float(v), "bound": float(b), "side": side,
                            "lower": float(lo), "upper": float(hi)})
                break
    return out


def _fov_keep(D: _Views, perspective: bool, max_fov_deg: Optional[float]) -> np.ndarray:
    keep = np.ones(len(D.angle), bool)
    if perspective:
        keep &= D.angle < 90.0                  # no pinhole image at or beyond 90 deg
    if max_fov_deg is not None:
        keep &= D.angle <= max_fov_deg / 2.0
    return keep


def fov_sweep(
    lensinfo: Union[LensInfo, bytes, str],
    target: Union[str, Type[CameraModel]],
    *,
    tol_px: float = DEFAULT_FOV_TOL_PX,
    max_nfev: int = 100,
) -> List[dict]:
    """Fit ``target`` over narrowing fields of view, widest first, until the fit is within
    ``tol_px`` RMS.

    Parameters
    ----------
    lensinfo : LensInfo or bytes or str
        The decoded export, its raw payload bytes, or a path.
    target : str or type
        Target model class or registry name.
    tol_px : float
        Stop at the first (widest) field of view whose fit RMS is at most this.
    max_nfev : int
        Evaluation cap of each bundle adjustment.

    Returns
    -------
    list of dict
        One row per field of view tried: ``max_fov_deg`` (full angle; ``None`` for all the
        corners the target can image), ``fit_rms_px``, ``p95_px``, ``n_corners``,
        ``fit_reach_deg``. The last row is the widest within ``tol_px`` when one was found.
    """
    info = _as_info(lensinfo)
    target_cls = model_class(target) if isinstance(target, str) else target
    return _sweep(_Views(info), target_cls, tol_px, max_nfev)[0]


def _sweep(D: _Views, target_cls, tol_px: float, max_nfev: int, widest=None):
    """The rows of :func:`fov_sweep` and the fit it picks. ``widest`` is the ``_fit`` result for
    all the corners (``max_fov_deg=None``) when the caller already has it: the fit is
    deterministic, so it is reused instead of solved a second time."""
    perspective = _is_perspective(target_cls)
    top = 2.0 * min(D.reach_deg, 89.999 if perspective else D.reach_deg)
    fovs: List[Optional[float]] = [None]
    f = np.floor(top / FOV_STEP_DEG) * FOV_STEP_DEG
    if f >= top:
        f -= FOV_STEP_DEG
    while f >= MIN_FOV_DEG:
        fovs.append(float(f))
        f -= FOV_STEP_DEG
    rows, best, lowest = [], None, None
    for fov in fovs:
        if fov is None and widest is not None:
            model, st = widest
        else:
            try:
                model, st = _fit(D, target_cls, _fov_keep(D, perspective, fov), fov, max_nfev)
            except ValueError:
                continue
        rows.append({"max_fov_deg": fov, "fit_rms_px": st["fit_rms_px"], "p95_px": st["p95_px"],
                     "n_corners": st["n_corners"], "fit_reach_deg": st["fit_reach_deg"]})
        if lowest is None or st["fit_rms_px"] < lowest[2]["fit_rms_px"]:
            lowest = (fov, model, st)
        if st["fit_rms_px"] <= tol_px:
            best = (fov, model, st)
            break
    return rows, best if best is not None else lowest


def convert_from_lensinfo(
    lensinfo: Union[LensInfo, bytes, str],
    target: Union[str, Type[CameraModel]],
    *,
    max_nfev: int = 100,
    max_fov_deg: Optional[float] = None,
    fov_tol_px: float = DEFAULT_FOV_TOL_PX,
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
    max_fov_deg : float, optional
        Fit only the corners within this full field of view (half of it off the optical axis).
        By default every corner the target can image is used; for a pinhole target whose fit
        over all of them is worse than ``fov_tol_px``, the widest field of view within
        ``fov_tol_px`` is chosen (:func:`fov_sweep`) and reported.
    fov_tol_px : float
        Fit RMS the automatic field of view for a pinhole target must reach.

    Returns
    -------
    model : CameraModel
        The fitted target model.
    report : dict
        Fit RMS, median and 95th percentile of the rendered corners (px); the views and
        corners used and left out; how far off axis the source data and the fit reach;
        ``max_fov_deg`` and ``fov_mode`` (``"all"``, ``"auto"`` or ``"given"``); for a pinhole
        target the sweep tried (``fov_sweep``); ``converged`` and, when false or when corners
        were left out, ``warning``; ``at_bounds`` (each fitted parameter that ends at a
        ``param_bounds`` limit: ``param``, ``value``, ``bound``, ``side``, ``lower``, ``upper``);
        ``nfev``, ``max_nfev`` and ``hit_max_nfev`` (the returned fit stopped on the evaluation
        cap, not on convergence); ``notes``, one plain sentence for each of those findings; ``input_converted_to`` (the lens a converted input
        held, which is not used); and the wall time.

    The fit always starts from the original calibration in ``lensinfo``, also when the file
    was itself written by a conversion (:func:`converted_lensinfo`).
    """
    t_start = time.perf_counter()
    info = _as_info(lensinfo)
    target_cls = model_class(target) if isinstance(target, str) else target
    D = _Views(info)
    perspective = _is_perspective(target_cls)
    sweep = None
    if max_fov_deg is not None:
        mode = "given"
        model, st = _fit(D, target_cls, _fov_keep(D, perspective, max_fov_deg), max_fov_deg,
                         max_nfev)
    else:
        mode = "all"
        model, st = _fit(D, target_cls, _fov_keep(D, perspective, None), None, max_nfev)
        if perspective and st["fit_rms_px"] > fov_tol_px:
            sweep, best = _sweep(D, target_cls, fov_tol_px, max_nfev, widest=(model, st))
            if best is not None and best[0] is not None:     # widest within tol, else lowest
                mode = "auto"
                max_fov_deg, model, st = best

    diag = float(np.hypot(info.width, info.height))
    n_total = len(D.angle)
    n_beyond_90 = int((D.angle >= 90.0).sum()) if perspective else 0
    name = getattr(target_cls, "name", target_cls.__name__)
    report = {
        "source": info.model,
        "input_converted_to": info.converted.model if info.converted else None,
        "target": name,
        "perspective": perspective,
        **st,
        "n_corners_total": n_total,
        "n_left_out": n_total - st["n_corners"],
        "n_beyond_90deg": n_beyond_90,
        "reach_deg": D.reach_deg,
        "max_fov_deg": max_fov_deg,
        "fov_mode": mode,
        "fov_tol_px": fov_tol_px,
        "converged": bool(np.isfinite(st["fit_rms_px"]) and st["fit_rms_px"] < SANE_FIT_FRACTION * diag),
        "seconds": time.perf_counter() - t_start,
        "lensinfo_bytes": info.n_bytes,
    }
    if sweep is not None:
        report["fov_sweep"] = sweep
    report["warning"] = _warning(report, diag)
    report["notes"] = _notes(report)
    return model, report


def converted_lensinfo(lensinfo: Union[LensInfo, bytes, str], model: CameraModel,
                       report: dict) -> bytes:
    """The ``lensinfo`` payload for a conversion's result: the original calibration, unchanged,
    plus ``model`` with the fit and the field of view from ``report``. Converting that payload
    again starts from the original calibration, so a chain of conversions gives what one
    conversion of the original gives."""
    return with_conversion(_as_info(lensinfo), model, fit_rms_px=report["fit_rms_px"],
                           max_fov_deg=report["max_fov_deg"],
                           fit_reach_deg=report["fit_reach_deg"])


def _warning(r: dict, diag: float) -> Optional[str]:
    if not r["converged"]:
        return (f"{r['target']} did not fit this lens: {r['fit_rms_px']:.3g} px RMS is more than "
                f"{SANE_FIT_FRACTION:.0%} of the {diag:.0f} px image diagonal. Fit a narrower "
                f"field of view (max_fov_deg).")
    if r["n_left_out"] == 0:
        return None
    parts = []
    if r["n_beyond_90deg"]:
        parts.append(f"{r['n_beyond_90deg']} lie 90 deg or more off the optical axis, where a "
                     f"pinhole model has no image")
    rest = r["n_left_out"] - r["n_beyond_90deg"]
    if rest and r["max_fov_deg"] is not None:
        why = (f"to keep the fit within {r['fov_tol_px']:g} px" if r["fov_mode"] == "auto"
               else "as asked")
        parts.append(f"{rest} lie outside the {r['max_fov_deg']:g} deg field of view it was "
                     f"fitted over, {why}")
    return (f"{r['target']} is fitted only up to {r['fit_reach_deg']:.1f} deg off axis; this lens "
            f"has data up to {r['reach_deg']:.1f} deg. Of {r['n_corners_total']} corners, "
            + "; ".join(parts) + ". Do not use the model beyond that field of view.")


def _notes(r: dict) -> List[str]:
    """One plain sentence per parameter at a bound, and one for a fit stopped on its cap."""
    notes = [f"{b['param']}={b['value']:.4f} is at the edge of {r['target']}'s valid range "
             f"[{b['lower']:.4g}, {b['upper']:.4g}]: this is the best {r['target']} fit within it"
             for b in r.get("at_bounds", [])]
    if r.get("hit_max_nfev"):
        notes.append(f"The fit stopped at its cap of {r['max_nfev']} evaluations before it "
                     f"converged; raise the cap with --max-nfev (for example --max-nfev "
                     f"{2 * r['max_nfev']}) to let it finish")
    return notes
