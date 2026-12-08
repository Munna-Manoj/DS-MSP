"""One camera's from-scratch intrinsic initialization, shared by every calibration entry point.

The rig front end (:mod:`ds_msp.rig.calibrate`), single-camera calibration
(:mod:`ds_msp.calib.single_camera`) and the Studio lens check (:mod:`ds_msp.studio.advisor`) seed
a camera with the same two stages:

1. :func:`fit_lens_seeded` -- a lens-independent radial seed whose shape basins are enumerated
   before refinement (:func:`ds_msp.calib.lens_seed.calibrate_from_views`);
2. :func:`fit_pinhole_seeded` -- a robust pinhole pre-calibration, the model's own closed-form
   shape solve on GNC-TLS pose inliers, a two-start refine and a focal-collapse guard.

Both run, and :func:`fit_camera_views` keeps the one with the lower median error on the same
views. The radial seed assumes square pixels (Tsai 1987), so on its own it can keep a wrong lens
when ``fy / fx`` is far from 1. Keeping both stages here means a one-camera calibration follows the
same steps as each camera of a rig.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.contracts import CameraModel
from ..geometry.bearing import projection_bearing_whiteners
from ..geometry.resection import gnc_pnp_bearings, intrinsics_seed
from ..models.radtan import RadTanModel
from ..models.registry import seed_from_K as _seed_from_K
from .bundle import calibrate as _calibrate_single
from .lens_seed import MAX_SEED_MEDIAN_PX, calibrate_from_views
from .seed_memo import memoized


def robust_pinhole(objpts, imgpts, w, h):
    """From-scratch robust pinhole intrinsic seed — RANSAC DLT resection, **no OpenCV**.

    Plain ``cv2.calibrateCamera`` is L2: a few 40 px blunders drag the focal to garbage,
    and the post-hoc residual gate keys off that already-corrupted fit, so robustness
    collapses past ~6-10 % gross outliers. Here the robustness lives in the *seed*: each
    view's 3x4 camera matrix is fit by RANSAC over a linear DLT on the genuinely-3D target
    (:func:`calib.robust_init.intrinsics_seed`), which rejects blunders by construction, and
    the focal/principal-point seed is the robust median of the inlier views' RQ-decomposed
    ``K``. The downstream per-model ``calibrate`` jointly refines focal+distortion under
    IRLS. Returns ``(K, dist)`` with ``dist`` zeroed (distortion is fit per-model later).
    """
    op = [np.asarray(o, float) for o in objpts]
    ip = [np.asarray(p, float) for p in imgpts]

    def fit():
        K, _poses = intrinsics_seed(op, ip, w, h)              # robust focal/pp seed (DLT RANSAC)
        # Refine the pinhole seed with a robust RadTan bundle on the same correspondences. The
        # linear DLT fits *no* distortion, so its focal is biased for anything but a pinhole;
        # a Brown/RadTan refine (which `calibrate` does from-scratch under a Cauchy kernel)
        # removes that bias — matching what cv2.calibrateCamera gave but without its L2 fragility.
        # This preliminary RadTan fit intentionally sees every correspondence: the projective
        # RANSAC seed supplies a robust focal basin and its Cauchy kernel limits surviving blunders.
        # Model-aware bearing GNC-TLS filtering happens only after this provisional K exists.
        seed = RadTanModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0.0, 0.0, 0.0, 0.0, 0.0)
        vis = [np.ones(len(o), bool) for o in op]
        try:
            # force_multistart=True: RadTan's own accuracy doesn't need multi-start (that's
            # exactly what lets the front-end's Two-start step skip it — NFR-PERF-001), but THIS
            # seed feeds every downstream model, including the sphere models whose fit is
            # documented to be chaotically sensitive to which "equally good" focal a restart
            # lands on (measured: a skipped restart here flipped a DS fit between the UCM-collapse
            # basin and a genuine xi solution on real synthetic data). Keep the full sweep.
            res = _calibrate_single(seed, op, ip, vis, loss="cauchy", f_scale=1.0, max_nfev=80,
                                    force_multistart=True)
            Kr = res["model"].K
            if np.isfinite(Kr).all() and Kr[0, 0] > 0 and Kr[1, 1] > 0:
                K = Kr
        except (np.linalg.LinAlgError, ValueError):
            pass
        return K, np.zeros(5)

    # Fitting several lens types to the same views shares this lens-independent seed
    # (:func:`ds_msp.calib.seed_memo.shared_seed_work`).
    return memoized("robust_pinhole", [op, ip, w, h], fit)


def paraxial_focal(model: CameraModel) -> Tuple[float, float]:
    """The *model-independent* focal length f_eff = dr/dθ|₀ (paraxial focal), in pixels.

    A model's stored ``fx`` is model-relative — `fx` means different things in different
    projections, so two correct calibrations of the same lens have different `fx`
    (docs/learn/are_two_models_the_same_camera.md). For Double Sphere the axial sphere
    shift gives ``f_eff = fx / (1 + xi)``; KB/UCM/EUCM/RadTan/pinhole have ``f_eff = fx``
    at the optical axis. Compare cameras (and seed focals) by this, never by raw ``fx``.
    """
    p = dict(zip(model.param_names, model.params))
    if "fx" not in p or "fy" not in p:  # model without explicit fx/fy: use K
        K = model.K
        return float(K[0, 0]), float(K[1, 1])
    fx, fy = p["fx"], p["fy"]
    if "xi" in p:                       # Double Sphere: paraxial = fx / (1 + xi)
        s = 1.0 + p["xi"]
        if abs(s) > 1e-9:
            return fx / s, fy / s
    return fx, fy


def model_aware_seed(model_cls, Kp, points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
                     covariances: Optional[Sequence] = None, *, return_covariances=False):
    """Seed ``model_cls`` using each model's OWN intrinsic geometry.

    The pinhole pre-calibration gives the paraxial focal + principal point in ``Kp``. Each
    model then solves its native distortion from true ray↔pixel correspondences via
    ``initialize_from_correspondences`` (KB: LS on the θ-polynomial; DS/UCM/EUCM: linear
    α-solve from the projection equation), rather than a generic ``alpha=0.5`` guess that
    would seed a sub-optimal basin. The per-view pose + **inlier mask** come from deterministic
    full-sphere :func:`geometry.resection.gnc_pnp_bearings` (pixels converted to provisional
    pinhole bearings through ``Kp``), so gross outliers neither corrupt the linear α/k solve
    nor poison the downstream ``calibrate`` pose seeding. This provisional solve uses a 5 px
    TLS bound rather than the public 3 px feature-noise default: it must cover both measurement
    noise and the deliberate pinhole-versus-unknown-fisheye model mismatch. A 3 px bound was
    measured to discard enough clean peripheral KB correspondences to move the recovered rig
    baseline by 1.86%; 5 px restores the clean-data result while remaining well below the 40 px
    planted-blunder regime. The seed only needs to be good enough; the downstream robust
    ``calibrate`` refines from it. ``points[i]``/``pixels[i]`` are one view's target points and
    detections; ``covariances[i]`` its optional per-point pixel covariances."""
    if covariances is None:
        covariances = [None] * len(points)
    X64 = [np.asarray(X, np.float64) for X in points]
    uv64 = [np.asarray(uv, np.float64) for uv in pixels]
    per_view = memoized("pinhole_inliers", [np.asarray(Kp, float), X64, uv64],
                        lambda: _pinhole_inliers(Kp, X64, uv64))
    rays, pix, Xcal, uvcal, covcal = [], [], [], [], []
    for X, uv, cov, found in zip(X64, uv64, covariances, per_view):
        if found is None:
            continue
        inlier_rows, view_rays = found
        rays.append(view_rays)
        pix.append(uv[inlier_rows])
        Xcal.append(X[inlier_rows])
        covcal.append(None if cov is None else np.asarray(cov)[inlier_rows])
        uvcal.append(uv[inlier_rows])         # inlier set for calibrate
    seed = _seed_from_K(model_cls, Kp)
    if rays and sum(len(r) for r in rays) >= 6:
        seed.initialize_from_correspondences(Kp, np.vstack(rays), np.vstack(pix))
    return (seed, Xcal, uvcal, covcal) if return_covariances else (seed, Xcal, uvcal)


def _pinhole_inliers(Kp, points: Sequence[np.ndarray], pixels: Sequence[np.ndarray]) -> List:
    """Per view of :func:`model_aware_seed`: ``(inlier_rows, rays)`` from GNC-TLS on the
    provisional pinhole bearings through ``Kp``, or ``None`` when the view is not used. It does
    not depend on the lens type."""
    fx, fy, cx, cy = Kp[0, 0], Kp[1, 1], Kp[0, 2], Kp[1, 2]
    provisional_model = RadTanModel(fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0, 0.0)
    out: List = []
    for X, uv in zip(points, pixels):
        pn = np.column_stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy])
        provisional_rays = np.column_stack([pn, np.ones(len(pn))])
        provisional_rays /= np.linalg.norm(provisional_rays, axis=1, keepdims=True)
        _, J_point, _, projection_valid = provisional_model.project_jacobian(provisional_rays)
        whiteners, metric_valid = projection_bearing_whiteners(
            provisional_rays, J_point, projection_valid
        )
        T, inl = gnc_pnp_bearings(
            X[metric_valid], provisional_rays[metric_valid], noise_bound_px=5.0,
            whiteners=whiteners[metric_valid],
        )
        if T is None or inl.sum() < 6:
            out.append(None)
            continue
        metric_rows = np.flatnonzero(metric_valid)
        inlier_rows = metric_rows[inl]
        R, t = T[:3, :3], T[:3, 3]
        Xc = X[inlier_rows] @ R.T + t
        out.append((inlier_rows, Xc / np.linalg.norm(Xc, axis=1, keepdims=True)))
    return out


def fit_pinhole_seeded(model_cls, points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
                       covariances: Optional[Sequence], w: int, h: int,
                       init_K: Optional[np.ndarray], loss: str, f_scale: float,
                       max_nfev: int) -> Dict:
    """Stage 2 of the shared seed: pinhole pre-calibration, model-aware seed, two-start refine
    and focal-collapse guard. ``points``/``pixels``/``covariances`` are the views usable for
    intrinsics (6+ points each). Returns ``dict(model=.., cls=.., fit=..)``; ``fit["fallback"]``
    is ``None`` for a fitted model, ``"no_correspondences"`` when fewer than 3 views survive the
    seed (the model-aware seed is used unfitted), or ``"focal_collapse"`` when every candidate
    failed the focal check or had a non-finite RMS (seed focal, neutral distortion)."""
    objpts = [np.asarray(x).astype(np.float32) for x in points]
    imgpts = [np.asarray(u).astype(np.float32) for u in pixels]
    # Focal / principal-point seed: the provided intrinsics if given (MC-Calib's
    # cam_params_path init), else a from-scratch robust pinhole pre-calibration.
    if init_K is not None:
        Kp = np.asarray(init_K, float)
    else:
        Kp, _distp = robust_pinhole(objpts, imgpts, w, h)
    # Model-aware seed + GNC-TLS-inlier correspondences (so gross outliers neither
    # corrupt the per-model distortion solve nor wreck calibrate()'s pose seeding).
    seed_ma, Xcal, uvcal, covcal = model_aware_seed(
        model_cls, Kp, points, pixels, covariances, return_covariances=True)
    if len(Xcal) < 3:
        return dict(model=seed_ma, cls=model_cls,
                    fit={"status": None, "rms_px": None, "excluded": None,
                         "fallback": "no_correspondences"})
    vis = [np.ones(len(x), bool) for x in Xcal]
    # Two-start: the model-aware distortion solve helps low-order models (DS/
    # UCM/EUCM α) but a high-order fit (KB's 4-term θ-polynomial) from slightly
    # biased pinhole bearings can seed *worse* than neutral. Calibrate from both
    # and keep the lower-RMS fit, so the geometry-aware seed is used only when it
    # actually helps and never degrades a model whose fx is already paraxial.
    # A model whose ``initialize_from_correspondences`` is a neutral-distortion
    # no-op (RadTan) makes ``seed_ma`` byte-identical to
    # ``_seed_from_K`` — solving that seed twice is deterministic, wasted work,
    # not a second opinion, so skip the duplicate candidate entirely.
    start_seeds = [seed_ma]
    seed_k = _seed_from_K(model_cls, Kp)
    if not np.array_equal(seed_ma.params, seed_k.params):
        start_seeds.append(seed_k)
    cands = [_calibrate_single(s, Xcal, uvcal, vis, loss=loss, f_scale=f_scale,
                               max_nfev=max_nfev, pixel_covariances=covcal)
             for s in start_seeds]
    # Focal-collapse anchor: the robust pinhole pre-calibration (RANSAC DLT) gives
    # a reliable paraxial focal even under gross outliers, but the per-model robust
    # refine can still slide into a tiny-focal local minimum that absorbs surviving
    # blunders into distortion (a low-RMS but wrong fit). Reject any candidate whose
    # paraxial focal departs the seed by >2x; if both collapse, fall back to the
    # seed focal with neutral distortion and let the global BA fit distortion
    # through the rigid-rig constraint. The band is wide enough never to fire on a
    # genuine fisheye (its f_eff still tracks the perspective seed near the axis),
    # and being per-camera + absolute it survives an all-cameras collapse that the
    # median-based consensus guard below cannot.
    foc_seed = 0.5 * (Kp[0, 0] + Kp[1, 1])

    def _focal_ok(m):
        fx, fy = paraxial_focal(m)
        return (0.5 * foc_seed < fx < 2.0 * foc_seed
                and 0.5 * foc_seed < fy < 2.0 * foc_seed)

    ok = [r for r in cands if _focal_ok(r["model"]) and np.isfinite(r["rms_px"])]
    if ok:
        best = min(ok, key=lambda r: r["rms_px"])
        return dict(model=best["model"], cls=model_cls,
                    fit={"status": best["status"], "rms_px": float(best["rms_px"]),
                         "excluded": best.get("excluded", 0), "fallback": None})
    return dict(model=_seed_from_K(model_cls, Kp), cls=model_cls,
                fit={"status": None, "rms_px": None, "excluded": None,
                     "fallback": "focal_collapse"})


#: Most single-board views the pinhole seed is fitted on, and both seeds are scored on, when it
#: checks a radial seed (:func:`fit_camera_views`). The pinhole fit costs time linear in the
#: views; it is most of a camera's seed time.
CHECK_VIEWS = 12
#: The pinhole seed replaces the radial seed only when its median is below this fraction of the
#: radial median. Where both seeds reach the same lens their medians differ by well under 1%
#: (0.3% at most on the guide samples), and a wrong radial lens is several times worse
#: (0.17 to 0.61 px against about 0.04 px on the sample rig); the tie goes to the radial seed.
REPLACE_BELOW = 0.9


def spread_views(n: int, k: Optional[int]) -> List[int]:
    """``min(n, k)`` indices spread evenly over ``range(n)``, first and last included; all of
    them when ``k`` is ``None``. Deterministic."""
    if k is None or n <= k:
        return list(range(n))
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, k)})


def fit_lens_seeded(model_cls, points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
                    covariances: Optional[Sequence], w: int, h: int,
                    init_K: Optional[np.ndarray], loss: str, f_scale: float,
                    max_nfev: int, *, max_median_px: Optional[float] = MAX_SEED_MEDIAN_PX
                    ) -> Optional[Dict]:
    """Stage 1 of the shared seed: the lens-independent radial seed on printed-board views
    (``points[i]`` exact up to that view's pose). ``None`` when fewer than 3 views are given, the
    seed does not apply, or its median exceeds ``max_median_px`` (``None``: no limit). Besides
    ``model``/``cls``/``fit`` the record keeps the fit's ``view_indices`` and per-view ``poses``
    (``(rvec, tvec)``)."""
    if len(points) < 3:
        return None
    pp = None if init_K is None else (float(init_K[0, 2]), float(init_K[1, 2]))
    res = calibrate_from_views(model_cls, points, pixels, w, h, principal_point=pp, loss=loss,
                               f_scale=f_scale, max_nfev=max_nfev, pixel_covariances=covariances)
    if res is None or not np.isfinite(res["median_px"]):
        return None
    if max_median_px is not None and res["median_px"] > max_median_px:
        return None
    return dict(model=res["model"], cls=model_cls,
                fit={"status": res["status"], "rms_px": float(res["rms_px"]),
                     "median_px": float(res["median_px"]),
                     "excluded": res.get("excluded", 0), "fallback": None,
                     "seed": "radial_boards", "views": len(res["view_indices"]),
                     "basins": res["basins"]},
                view_indices=res["view_indices"], poses=res["poses"])


def posed_errors(model: CameraModel, points: Sequence[np.ndarray],
                 pixels: Sequence[np.ndarray]) -> np.ndarray:
    """Pixel error of every point with the lens held as ``model`` and each view posed on its own.

    Each view's pose comes from deterministic GNC-TLS on the bearings ``model`` gives its pixels
    (:func:`~ds_msp.geometry.resection.gnc_pnp_bearings`, in the model's local pixel metric), and
    every point of the view is then projected; a point the lens cannot project, or a view that
    cannot be posed, counts as an infinite error. The lens is not refined, so two seeds are
    compared as they are."""
    errs = _posed_view_errors(model, points, pixels)
    return np.concatenate(errs) if errs else np.empty(0)


def _posed_view_errors(model: CameraModel, points: Sequence[np.ndarray],
                       pixels: Sequence[np.ndarray]) -> List[np.ndarray]:
    """:func:`posed_errors` of each view; a view's errors do not depend on the other views."""
    errs = []
    for X, uv in zip(points, pixels):
        X = np.asarray(X, np.float64)
        uv = np.asarray(uv, np.float64)
        e = np.full(len(X), np.inf)
        rays, ok = model.unproject(uv)
        rays = np.asarray(rays, float).reshape(-1, 3)
        ok = np.asarray(ok, bool).ravel() & np.isfinite(rays).all(axis=1)
        if ok.sum() >= 6:
            unit = rays[ok] / np.linalg.norm(rays[ok], axis=1, keepdims=True)
            _, J_point, _, valid = model.project_jacobian(unit)
            whiteners, metric_ok = projection_bearing_whiteners(unit, J_point, valid)
            rows = np.flatnonzero(ok)[metric_ok]
            T, _inl = (gnc_pnp_bearings(X[rows], unit[metric_ok], whiteners=whiteners[metric_ok])
                       if len(rows) >= 6 else (None, None))
            if T is not None:
                pred, valid = model.project(X @ T[:3, :3].T + T[:3, 3])
                valid = np.asarray(valid, bool).ravel()
                e[valid] = np.linalg.norm(np.asarray(pred, float)[valid] - uv[valid], axis=1)
        errs.append(e)
    return errs


def _median(errors: np.ndarray) -> float:
    return float(np.median(errors)) if len(errors) else float("inf")


def fit_camera_views(model_cls, board_points: Sequence[np.ndarray],
                     board_pixels: Sequence[np.ndarray], board_covariances: Optional[Sequence],
                     points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
                     covariances: Optional[Sequence], w: int, h: int,
                     init_K: Optional[np.ndarray], loss: str, f_scale: float, max_nfev: int,
                     *, max_radial_median_px: Optional[float] = MAX_SEED_MEDIAN_PX,
                     check_views: Optional[int] = -1,
                     replace_below: float = REPLACE_BELOW,
                     pinhole_alone: bool = True) -> Optional[Dict]:
    """One camera's seed: the radial seed checked against the pinhole seed, the lower median
    error kept. ``board_*`` are the single-board views (8+ points each) and
    ``points``/``pixels``/``covariances`` the views with 6+ points. Deterministic.

    The radial seed (:func:`fit_lens_seeded`) rests on the radial alignment constraint (Tsai
    1987), which assumes square pixels, so with ``fy / fx`` far from 1 it can settle in a wrong
    lens at a sub-pixel median that its 5 px check (``max_radial_median_px``; ``None``: none)
    passes. The pinhole seed (:func:`fit_pinhole_seeded`) fits ``fx`` and ``fy`` separately.

    1. No radial seed: the pinhole seed on every 6+ point view is the camera's seed, or, with
       ``pinhole_alone=False``, the result is ``None``.
    2. Otherwise both seeds are compared on the same views ``A``: every board view when there
       are at most ``check_views`` (default :data:`CHECK_VIEWS`; ``None``: no limit), else that
       many spread over them. With all views, the pinhole seed is fitted on the 6+ point views;
       with a spread subset, it is fitted on ``A``.
    3. Each lens is held fixed and scored by :func:`posed_errors` on ``A``; the radial seed is
       kept unless the pinhole median is below ``replace_below`` (default
       :data:`REPLACE_BELOW`) times the radial one.
    4. A pinhole seed that wins on a subset is fitted again on every 6+ point view and must win
       again against the radial seed as fitted, scored on every board view. A subset fit can
       look better than it is on its own views when the lens type does not suit the lens.

    Returns ``dict(model=.., cls=.., fit=..)``: the winning seed as fitted (the radial record as
    fitted on every board view), with ``fit["seed"]`` and, when compared,
    ``fit["seed_median_px"]``. ``fit["fallback"]`` is set only when no seed fitted."""
    radial = fit_lens_seeded(model_cls, board_points, board_pixels, board_covariances, w, h,
                             init_K, loss, f_scale, max_nfev, max_median_px=max_radial_median_px)
    if radial is None:
        if not pinhole_alone:
            return None
        only = fit_pinhole_seeded(model_cls, points, pixels, covariances, w, h, init_K, loss,
                                  f_scale, max_nfev)
        if only["fit"]["fallback"] is None:
            only["fit"]["seed"] = "pinhole"
        return only
    n = len(board_points)
    keep = spread_views(n, CHECK_VIEWS if check_views == -1 else check_views)
    subset = len(keep) < n
    XA = [board_points[i] for i in keep]
    UA = [board_pixels[i] for i in keep]
    CA = None if board_covariances is None else [board_covariances[i] for i in keep]
    try:
        pinhole = (fit_pinhole_seeded(model_cls, XA, UA, CA, w, h, init_K, loss, f_scale,
                                      max_nfev) if subset else
                   fit_pinhole_seeded(model_cls, points, pixels, covariances, w, h, init_K, loss,
                                      f_scale, max_nfev))
    except (np.linalg.LinAlgError, ValueError):
        return radial
    if pinhole["fit"]["fallback"] is not None:
        return radial
    pinhole["fit"]["seed"] = "pinhole"
    radial_errs = dict(zip(keep, _posed_view_errors(radial["model"], XA, UA)))
    scores = {"radial_boards": _median(np.concatenate([radial_errs[i] for i in keep])),
              "pinhole": _median(posed_errors(pinhole["model"], XA, UA))}
    best = radial
    if scores["pinhole"] < replace_below * scores["radial_boards"]:
        best = pinhole
        if subset:   # confirm with the pinhole seed on every view, scored on every board view
            best = radial
            try:
                full = fit_pinhole_seeded(model_cls, points, pixels, covariances, w, h, init_K,
                                          loss, f_scale, max_nfev)
            except (np.linalg.LinAlgError, ValueError):
                full = None
            if full is not None and full["fit"]["fallback"] is None:
                full["fit"]["seed"] = "pinhole"
                # the radial lens is the same, so its errors on the checked views carry over
                rest = [i for i in range(n) if i not in radial_errs]
                radial_errs.update(zip(rest, _posed_view_errors(
                    radial["model"], [board_points[i] for i in rest],
                    [board_pixels[i] for i in rest])))
                scores = {"radial_boards": _median(np.concatenate([radial_errs[i]
                                                                   for i in range(n)])),
                          "pinhole": _median(posed_errors(full["model"], board_points,
                                                          board_pixels))}
                if scores["pinhole"] < replace_below * scores["radial_boards"]:
                    best = full
    return dict(best, fit=dict(best["fit"], seed_median_px=scores))


def fit_camera(model_cls, points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
               covariances: Optional[Sequence], w: int, h: int, *,
               init_K: Optional[np.ndarray] = None, loss: str = "soft_l1",
               f_scale: float = 1.0, max_nfev: int = 150, min_board_points: int = 8) -> Dict:
    """One camera's intrinsic pre-calibration from single-board views, the steps the rig front
    end runs per camera (:func:`fit_camera_views`). Returns ``dict(model=.., cls=.., fit=..)``."""
    covs = [None] * len(points) if covariances is None else list(covariances)
    board = [i for i, x in enumerate(points) if len(x) >= min_board_points]
    ge6 = [i for i, x in enumerate(points) if len(x) >= 6]
    return fit_camera_views(model_cls, [points[i] for i in board], [pixels[i] for i in board],
                            [covs[i] for i in board], [points[i] for i in ge6],
                            [pixels[i] for i in ge6], [covs[i] for i in ge6], w, h, init_K,
                            loss, f_scale, max_nfev)
