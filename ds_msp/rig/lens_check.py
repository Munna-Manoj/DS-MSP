"""Per-camera lens checks after a rig calibration: is each camera's lens actually known?

Three checks, each reported per camera:

1. **Lens uncertainty in pixels.** The classical covariance ``σ² S⁻¹`` of the shared
   parameters (:func:`bundle.bread_factor`, mrcal's ``σ² (JᵀJ)⁻¹``) is propagated to the
   projection of a 24 x 18 grid of pixels: ``σ_u = σ ‖G_u L_c‖`` with ``G_u`` the projection
   Jacobian in that camera's lens parameters after the best camera rotation is taken out
   (:func:`_realigned`, as mrcal does). Median and 95th percentile over the grid. The
   residual scale ``σ`` comes from about ``G`` independent frames for a camera that sees ``G``
   frames, so the median is widened by ``t_{0.975, G-1} / z_{0.975}`` (unbounded at one frame).
2. **Lens parameters at an optimizer bound** (``param_bounds``): the estimate there is not a
   free minimum, and its covariance does not describe it.
3. **Split cross-validation** (mrcal's ``cross-validation`` check): the rig is re-solved on two
   halves of the frames, each made of alternate contiguous blocks in capture order, warm-started
   from the full solution, and each camera's two lenses are compared after the best-fitting
   rotation between them (mrcal ``projection_diff`` at infinity), over the grid cells both
   halves observed. Blocks, not even and odd frames, because neighbouring video frames share
   their errors. Each half has half the data, so its error
   is ``√2`` times the full-data error and the two independent errors subtract: the difference is
   about twice the full-data lens error. Half the median difference is therefore the split's
   estimate of the full-data lens error. Unlike the covariance it assumes no model and no
   linearity, so it also exposes model misfit, per-view bias and flat, nonlinear valleys.

A camera fails a check when the widened median sigma, or the split's error estimate, exceeds
``limit_px`` (the caller's ``max_lens_sigma_px``, by default the configured ``noise_bound``,
else 1 px). That limit is the user's own pixel tolerance; nothing here is tuned per dataset.
"""

from __future__ import annotations

import copy
from typing import Collection, Dict, List, Optional

import numpy as np

from . import bundle
from .types import Object3D, ObjectObs, RigState

GRID = (24, 18)


def frames_per_camera(rig: RigState, object_obs: List[ObjectObs]) -> Dict[int, int]:
    """Distinct frames each camera observes with a solved object pose."""
    seen: Dict[int, set] = {}
    for o in object_obs:
        if (o.object_id, o.frame_id) in rig.object_poses:
            seen.setdefault(o.cam_id, set()).add(o.frame_id)
    return {c: len(seen.get(c, ())) for c in rig.cameras}


def t_widening(frames: int) -> Optional[float]:
    """``t_{0.975, G-1} / z_{0.975}`` for ``G`` frames; ``None`` (unbounded) below two."""
    if frames < 2:
        return None
    from scipy import stats
    return float(stats.t.ppf(0.975, frames - 1) / stats.norm.ppf(0.975))


def params_at_bound(model, rtol: float = 1e-6) -> List[str]:
    """Lens parameters within ``rtol`` of the span of a finite optimizer bound."""
    lo, hi = type(model).param_bounds()
    names = list(type(model).param_names)
    x = np.array([float(getattr(model, p)) for p in names])
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = np.where(np.isfinite(hi - lo), hi - lo, np.maximum(1.0, np.abs(x)))
    out = []
    for i, p in enumerate(names):
        if (np.isfinite(lo[i]) and x[i] - lo[i] <= rtol * span[i]) or \
           (np.isfinite(hi[i]) and hi[i] - x[i] <= rtol * span[i]):
            out.append(p)
    return out


def _grid(w: float, h: float, n: int = GRID[0], m: int = GRID[1]) -> np.ndarray:
    u, v = np.meshgrid((np.arange(n) + 0.5) * w / n, (np.arange(m) + 0.5) * h / m)
    return np.c_[u.ravel(), v.ravel()]


def _rays(model, uv: np.ndarray):
    X, ok = model.unproject(uv)
    X = np.asarray(X, float).reshape(-1, 3)
    ok = np.asarray(ok, bool).ravel() & np.isfinite(X).all(axis=1)
    return X, ok


def _observed_cells(rig: RigState, object_obs: List[ObjectObs], cam: int,
                    w: float, h: float, n: int = GRID[0], m: int = GRID[1]) -> np.ndarray:
    """Mask over the grid of cells containing at least one observed corner of ``cam``."""
    mask = np.zeros(n * m, bool)
    for o in object_obs:
        if o.cam_id != cam:
            continue
        uv = np.asarray(o.pts_2d, float)
        i = np.clip((uv[:, 0] / w * n).astype(int), 0, n - 1)
        j = np.clip((uv[:, 1] / h * m).astype(int), 0, m - 1)
        mask[j * n + i] = True
    return mask


def _realigned(G: np.ndarray, Jx: np.ndarray, X: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Lens Jacobians ``G (n, 2, P)`` with the part a camera rotation absorbs removed.

    A lens change that a small rotation of the camera undoes (a principal-point shift against a
    pan, for one) moves no projected ray relative to the others, and the rig's extrinsics take
    it up. mrcal therefore reports projection uncertainty after the best rigid realignment
    (``projection_uncertainty``; at infinity only the rotation matters). Linearised: a parameter
    change ``δθ`` moves pixel ``u`` by ``G_u δθ``, the best rotation over the ``fit`` pixels is
    ``δω = −(Σ R_vᵀR_v)⁻¹ Σ R_vᵀ G_v δθ`` with ``R_u = ∂q/∂X · (−[X_u]×)``, and the realigned
    Jacobian is ``G_u − R_u (Σ R_vᵀR_v)⁻¹ Σ R_vᵀ G_v``. Measured on synthetic 3-camera rigs
    (0.3 px noise, 25 frames): the median over the image went from 3.6-4.5 px without it to
    1.1-1.6 px with it, against a true lens error of 0.7-2.3 px."""
    if fit.sum() < 3:
        fit = np.ones(len(X), bool)
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    skew = np.zeros((len(X), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -z, y, -x
    skew[:, 1, 0], skew[:, 2, 0], skew[:, 2, 1] = z, -y, x
    R = -np.einsum("nij,njk->nik", Jx, skew)                    # ∂q/∂ω, (n, 2, 3)
    A = np.einsum("nij,nik->jk", R[fit], R[fit])
    B = np.einsum("nij,nik->jk", R[fit], G[fit])
    try:
        W = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return G
    return G - np.einsum("nij,jk->nik", R, W)


#: Largest share of a camera's (realigned, equilibrated) lens Jacobian that may lie along the
#: bread's null directions before its lens is called unbounded. Eigenvectors are accurate to
#: about eps / gap, so an unrelated camera's share is ~1e-10 or less; a lens the null direction
#: moves has a share of order one.
_NULL_RTOL = 1e-6


def _null_share(G: np.ndarray, N_c: np.ndarray, BD_c: np.ndarray) -> float:
    """Largest over the grid of ``‖G_u N_c‖ / ‖G_u BD_c‖``: the part of this camera's lens
    projection that lies along unidentified directions."""
    if N_c.shape[1] == 0 or len(G) == 0:
        return 0.0
    GN = np.einsum("nip,pk->nik", G, N_c)
    GB = np.einsum("nip,pk->nik", G, BD_c)
    num = np.sqrt(np.einsum("nik,nik->n", GN, GN))
    den = np.sqrt(np.einsum("nik,nik->n", GB, GB))
    return float(np.max(num / np.maximum(den, 1e-300)))


def _json(x):
    return None if x is None or not np.isfinite(x) else float(x)


def lens_uncertainty(rig: RigState, object_obs: List[ObjectObs], unc: Dict, *,
                     limit_px: float) -> Dict:
    """Checks 1 and 2 from a :func:`bundle.shared_covariance` result ``unc`` (computed with
    free intrinsics). JSON-safe; ``cameras`` is keyed by ``str(cam_id)``."""
    fac = bundle.bread_factor(unc)
    sigma = float(unc.get("sigma_px", float("nan")))
    frames = frames_per_camera(rig, object_obs)
    cams = {}
    for c in sorted(rig.cameras):
        m = rig.cameras[c]
        ic = unc["intr_col"].get(c)
        if ic is None:
            continue
        G_c = frames.get(c, 0)
        tf = t_widening(G_c)
        bound = params_at_bound(m)
        med = p95 = med_obs = float("inf")
        null_share = None
        if fac is not None and np.isfinite(sigma):
            g = _sigma_on_grid(rig, object_obs, c, fac, ic, sigma)
            if g is not None:
                s_u, obs_sel, null_share = g["s_u"], g["observed"], g["null_share"]
                if s_u.size and null_share <= _NULL_RTOL:
                    med, p95 = float(np.median(s_u)), float(np.percentile(s_u, 95))
                    so = s_u[obs_sel]
                    med_obs = float(np.median(so)) if so.size else med
        wid = med * tf if tf is not None else float("inf")
        reasons = []
        if not np.isfinite(wid) or wid > limit_px:
            reasons.append("sigma")
        if bound:
            reasons.append("at_bound")
        cams[str(c)] = {"frames": G_c, "sigma_median_px": _json(med), "sigma_p95_px": _json(p95),
                        "sigma_median_observed_px": _json(med_obs),
                        "t_factor": tf, "sigma_median_widened_px": _json(wid),
                        "null_share": _json(null_share) if null_share is not None else None,
                        "params_at_bound": bound, "ok": not reasons, "reasons": reasons}
    n_null = 0 if fac is None else int(fac["N"].shape[1])
    return {"method": "sigma^2 S^-1 (bread) by square-root propagation, 24x18 pixel grid, best "
                      "camera rotation removed; median widened by t(0.975, frames-1)/z(0.975)",
            "sigma_px": _json(sigma), "factor_ok": fac is not None, "n_null_directions": n_null,
            "limit_px": float(limit_px),
            "cameras": cams, "failed": [c for c, v in cams.items() if not v["ok"]]}


def _sigma_on_grid(rig: RigState, object_obs: List[ObjectObs], c: int, fac: Dict, ic: int,
                   sigma: float, observed_cells: Optional[np.ndarray] = None) -> Optional[Dict]:
    """Realigned lens 1-sigma (px) of camera ``c`` over the 24 x 18 grid: ``s_u`` and
    ``observed`` on the cells whose rays unproject and project validly, ``index`` of those cells
    in the full grid, and ``null_share``. ``None`` when no cell unprojects."""
    m = rig.cameras[c]
    P = len(type(m).param_names)
    w, h = rig.img_size[c]
    X, ok = _rays(m, _grid(w, h))
    if observed_cells is None:
        observed_cells = _observed_cells(rig, object_obs, c, w, h)
    observed = observed_cells[ok]
    if not ok.any():
        return None
    _q, Jx, Gm, val = m.project_jacobian(X[ok])
    val = np.asarray(val, bool).ravel()
    Gm = _realigned(np.asarray(Gm, float)[val], np.asarray(Jx, float)[val],
                    X[ok][val], observed[val])
    null_share = _null_share(Gm, fac["N"][ic:ic + P], fac["BD"][ic:ic + P])
    GL = np.einsum("nip,pk->nik", Gm, fac["L"][ic:ic + P])
    s_u = sigma * np.sqrt(np.einsum("nik,nik->n", GL, GL))
    return {"s_u": s_u, "observed": observed[val], "index": np.flatnonzero(ok)[val],
            "null_share": null_share}


def lens_sigma_grids(rig: RigState, object_obs: List[ObjectObs],
                     unc: Dict) -> Dict[int, Dict[str, np.ndarray]]:
    """Per camera with free intrinsics, the full grid behind :func:`lens_uncertainty`'s
    median, for heatmaps and per-pixel noise priors: ``u``, ``v`` (cell centres, px, row-major
    24 x 18), ``observed`` (cell holds a detected corner) and ``sigma_px`` (432,) -- NaN where
    the ray does not project, ``inf`` everywhere when the lens lies along a null direction of
    ``S``. Not widened for few frames (``lens_uncertainty`` reports the factor).

    The sigma is that of the lens alone, at infinity. With the best camera rotation fitted out
    over the queried rays, it does not depend on range for a central model: a range-dependent
    error needs the extrinsics too."""
    fac = bundle.bread_factor(unc)
    sigma = float(unc.get("sigma_px", float("nan")))
    out: Dict[int, Dict[str, np.ndarray]] = {}
    if fac is None or not np.isfinite(sigma):
        return out
    for c in sorted(rig.cameras):
        ic = unc["intr_col"].get(c)
        if ic is None:
            continue
        w, h = rig.img_size[c]
        uv = _grid(w, h)
        cells = _observed_cells(rig, object_obs, c, w, h)
        grid = np.full(GRID[0] * GRID[1], np.nan)
        g = _sigma_on_grid(rig, object_obs, c, fac, ic, sigma, observed_cells=cells)
        if g is not None:
            if g["null_share"] > _NULL_RTOL:
                grid[:] = np.inf
            else:
                grid[g["index"]] = g["s_u"]
        out[c] = {"u": uv[:, 0], "v": uv[:, 1], "observed": cells, "sigma_px": grid}
    return out


def _fit_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimising ``Σ ‖R a_i − b_i‖²`` (Kabsch)."""
    U, _s, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def projection_diff(ma, mb, uv: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Pixel difference between lens ``ma`` and ``mb`` at ``uv`` after the rotation that best
    maps ``ma``'s rays onto ``mb``'s over the pixels in ``fit`` (mrcal ``projection_diff`` at
    infinity). Pixels either model cannot unproject/project give NaN."""
    Xa, oka = _rays(ma, uv)
    Xb, okb = _rays(mb, uv)
    both = oka & okb
    use = both & fit
    if use.sum() < 3:
        use = both
    out = np.full(len(uv), np.nan)
    if use.sum() < 3:
        return out
    R = _fit_rotation(Xa[use], Xb[use])
    q, v = mb.project((R @ Xa[oka].T).T)
    v = np.asarray(v, bool).ravel()
    d = np.linalg.norm(np.asarray(q, float) - uv[oka], axis=1)
    d[~v] = np.nan
    out[oka] = d
    return out


def held_lens_shift(rig: RigState, free: RigState, object_obs: List[ObjectObs], unc_free: Dict,
                    cams: Collection[int], *, alpha: float = 0.01) -> Dict[int, Dict]:
    """Test each held lens in ``cams`` against the photos. ``rig`` held it; ``free`` is the same
    rig re-solved with every lens free, and ``unc_free`` its :func:`bundle.shared_covariance`.

    If the held lens is right, both solves estimate the same lens, so the parameter change
    ``d = theta_free - theta_held`` has covariance bounded by the free solve's (the
    nested-estimator argument of :func:`ds_msp.rig.validate.lens_consistency`). The test is the
    Mahalanobis ``d^2`` under that lens block of the frame-clustered covariance, on its
    identified directions (``k`` of them), against Hotelling's T^2 with the frame count:
    ``k nu / (nu - k + 1) F(k, nu - k + 1)`` with ``nu = frames - 1``, Bonferroni over ``cams``
    at ``alpha`` (chi-square(k) when the frame count is unknown). Too few frames, or no
    covariance for the camera, give ``unknown``.

    For reading, ``shift_px`` is how far the lens moves its projection when freed (median over
    the grid cells the camera observed, best rotation removed) and ``sigma_px`` the free solve's
    lens 1-sigma there. Returns ``{cam: {"d2", "dof", "threshold", "shift_px", "sigma_px",
    "status"}}``."""
    from scipy import stats

    cams = sorted(int(c) for c in cams if int(c) in rig.cameras and int(c) in free.cameras)
    cov = np.asarray(unc_free.get("cov"), float) if unc_free.get("cov") is not None else None
    n_clusters = unc_free.get("n_clusters")
    a = alpha / max(1, len(cams))
    fac = bundle.bread_factor(unc_free)
    sigma = float(unc_free.get("sigma_px", float("nan")))
    out: Dict[int, Dict] = {}
    for c in cams:
        row: Dict = {"d2": None, "dof": None, "threshold": None, "shift_px": None,
                     "sigma_px": None, "status": "unknown"}
        out[c] = row
        w, h = free.img_size[c]
        uv = _grid(w, h)
        obs = _observed_cells(free, object_obs, c, w, h)
        dpx = projection_diff(rig.cameras[c], free.cameras[c], uv, obs)
        ic = unc_free["intr_col"].get(c)
        if ic is not None and fac is not None and np.isfinite(sigma):
            g = _sigma_on_grid(free, object_obs, c, fac, ic, sigma, observed_cells=obs)
            if g is not None:
                dd = dpx[g["index"][g["observed"]]]
                su = g["s_u"][g["observed"]]
                use = np.isfinite(dd) & np.isfinite(su)
                if use.any():
                    row["shift_px"] = float(np.median(dd[use]))
                    row["sigma_px"] = float(np.median(su[use]))
        if ic is None or cov is None or not np.isfinite(cov).all():
            continue
        th0 = np.asarray(rig.cameras[c].params, float)
        d = np.asarray(free.cameras[c].params, float) - th0
        C = cov[ic:ic + d.size, ic:ic + d.size]
        lam, V = np.linalg.eigh(0.5 * (C + C.T))
        keep = lam > max(float(lam.max()), 0.0) * 1e-12
        k = int(keep.sum())
        if k == 0:
            continue
        z = V[:, keep].T @ d
        d2 = float(np.sum(z * z / lam[keep]))
        if n_clusters is None:
            thr: Optional[float] = float(stats.chi2.ppf(1.0 - a, k))
        else:
            nu = int(n_clusters) - 1
            thr = (float(k * nu / (nu - k + 1) * stats.f.ppf(1.0 - a, k, nu - k + 1))
                   if nu - k + 1 >= 1 else None)
        row.update(d2=d2, dof=k, threshold=thr)
        if thr is not None:
            row["status"] = "rejected" if d2 > thr else "ok"
    return out


SPLIT_BLOCKS = 8
_SPLIT_METHOD = (f"{SPLIT_BLOCKS} contiguous blocks of frames in capture order, alternate blocks "
                 "to each half; warm-started joint BA per half; lens difference after the best "
                 "rotation (mrcal projection_diff at infinity) over the grid cells both halves "
                 "observed")


def split_halves(frames: List[int], blocks: int = SPLIT_BLOCKS) -> List[set]:
    """Cut ``frames`` (sorted, capture order) into ``blocks`` contiguous blocks and give the
    even-numbered blocks to one half and the odd-numbered blocks to the other."""
    n = len(frames)
    k = max(1, min(blocks, n))
    idx = [i * k // n for i in range(n)]
    return [{f for f, b in zip(frames, idx) if b % 2 == h} for h in (0, 1)]


def crossval_lens(rig: RigState, object_obs: List[ObjectObs], *, structure_mode: str,
                  limit_px: float, lens: Optional[Dict] = None, min_frames: int = 3,
                  initial_objects: Optional[Dict[int, Object3D]] = None,
                  structure_prior_sigma: Optional[float] = None,
                  structure_rounds: int = 3, held: Collection[int] = ()) -> Dict:
    """Check 3: re-solve on two halves of the frames and compare each camera's two lenses over
    the grid cells both halves observed.

    The halves are alternate contiguous blocks (:func:`split_halves`), not even and odd frames:
    frames taken from video are near-duplicates of their neighbours, so even/odd halves share
    their errors and agree too well. On the 8 TUM-VI calibration recordings, even/odd gave 0.001
    to 0.014 px where the lenses of separate recordings differ by 0.27 to 0.35 px; 8 blocks gave
    0.055 to 0.34 px (4 blocks 0.030 to 0.44, 16 blocks 0.024 to 0.30). One block per half
    (first and second half) would leave a camera that saw the target only early in the capture
    out of one half, as on rigs calibrated by walking the target past the cameras.
    ``frame_id`` order is taken as capture order.

    Cameras that see fewer than ``min_frames`` frames in either half are reported as not
    applicable (check 1 already covers them). ``lens`` (a :func:`lens_uncertainty` result) adds
    the expected difference, ``2 x`` the full-data median sigma, for reference.

    With ``structure_mode`` ``"bend"`` or ``"free"`` the full fit has learned the target's
    shape from every frame, held-out ones included; reusing it would let the two halves share
    that information and agree too well. Given ``initial_objects`` (the target before the
    shape was refined), each half instead starts from that geometry and learns the shape from
    its own frames only (bow per board, or every corner with ``structure_prior_sigma``);
    ``structure`` in the result records which was done.

    ``held`` names cameras whose lenses the rig solve held fixed: each half holds them too,
    and they are reported as not applicable (``"held": true``), since both halves share them."""
    held = frozenset(int(c) for c in held)
    fix = held if held else False
    frames = sorted({o.frame_id for o in object_obs
                     if (o.object_id, o.frame_id) in rig.object_poses})
    halves = split_halves(frames)
    multi_board = any(len(o.board_ids) > 1 for o in rig.objects.values())
    refine_boards = multi_board and structure_mode in ("rigid", "bend")
    relearn = structure_mode in ("bend", "free") and initial_objects is not None
    start_objects = dict(rig.objects)
    if relearn:
        for oid, obj in rig.objects.items():
            init = initial_objects.get(oid)
            if init is None or np.shape(init.pts_3d) != np.shape(obj.pts_3d):
                relearn = False                 # objects were merged/reshaped: cannot restore
                break
            start_objects[oid] = init
    structure = ("relearned per half" if relearn else
                 "shared from the full fit" if structure_mode in ("bend", "free") else "not refined")
    solved, statuses, counts = [], [], []
    for half in halves:
        obs_h = [o for o in object_obs if o.frame_id in half]
        counts.append(frames_per_camera(rig, obs_h))
        if counts[-1].get(rig.ref_cam_id, 0) == 0:
            return {"method": _SPLIT_METHOD, "applicable": False,
                    "reason": "the reference camera has no frames in one half",
                    "limit_px": float(limit_px), "cameras": {}, "failed": []}
        rig_h = copy.copy(rig)
        rig_h.object_poses = {k: v for k, v in rig.object_poses.items() if k[1] in half}
        rig_h.cameras = {c: copy.deepcopy(m) for c, m in rig.cameras.items()}
        rig_h.T_c_g = dict(rig.T_c_g)
        log: List[Dict] = []
        if relearn:
            rig_h.objects = dict(start_objects)
            bend = structure_mode == "bend"
            rig_h = bundle.refine(rig_h, obs_h, fix_intrinsics=fix, robust_kernel="cauchy",
                                  robust_scale="auto", refine_boards=multi_board or bend,
                                  bend_boards=bend, log=log)
            if structure_mode == "free":
                for _ in range(structure_rounds):
                    rig_h = bundle.refine_object_structure(
                        rig_h, obs_h, prior_sigma=structure_prior_sigma,
                        prior_points=start_objects[next(iter(start_objects))].pts_3d)
                    rig_h = bundle.refine(rig_h, obs_h, fix_intrinsics=fix,
                                          robust_kernel="cauchy", robust_scale="auto",
                                          max_iter=25, log=log)
        else:
            rig_h = bundle.refine(rig_h, obs_h, fix_intrinsics=fix, robust_kernel="cauchy",
                                  robust_scale="auto", refine_boards=refine_boards,
                                  bend_boards=refine_boards and structure_mode == "bend", log=log)
        solved.append(rig_h)
        statuses.append(log[-1]["status"] if log else None)
    cams = {}
    for c in sorted(rig.cameras):
        na, nb = counts[0].get(c, 0), counts[1].get(c, 0)
        row: Dict[str, object] = {"frames_halves": [na, nb]}
        if c in held:
            row.update(applicable=False, ok=True, held=True)
            cams[str(c)] = row
            continue
        if min(na, nb) < min_frames:
            row.update(applicable=False, ok=True)
            cams[str(c)] = row
            continue
        w, h = rig.img_size[c]
        uv = _grid(w, h)
        fit = (_observed_cells(rig, [o for o in object_obs if o.frame_id in halves[0]], c, w, h)
               & _observed_cells(rig, [o for o in object_obs if o.frame_id in halves[1]], c, w, h))
        if fit.sum() < 3:                       # halves saw disjoint parts of the image
            fit = _observed_cells(rig, object_obs, c, w, h)
        d = projection_diff(solved[0].cameras[c], solved[1].cameras[c], uv, fit)
        obs_d = d[fit & np.isfinite(d)]
        all_d = d[np.isfinite(d)]
        med = float(np.median(obs_d)) if obs_d.size else float("inf")
        exp = None
        if lens is not None:
            s = lens["cameras"].get(str(c), {}).get("sigma_median_observed_px")
            exp = None if s is None else 2.0 * s
        row.update(applicable=True,
                   error_estimate_px=_json(med / 2.0),
                   diff_median_observed_px=_json(med),
                   diff_p95_observed_px=_json(float(np.percentile(obs_d, 95))) if obs_d.size else None,
                   diff_median_image_px=_json(float(np.median(all_d))) if all_d.size else None,
                   expected_from_noise_px=_json(exp) if exp is not None else None,
                   ratio_to_expected=_json(med / exp) if exp else None,
                   ok=bool(np.isfinite(med) and med / 2.0 <= limit_px))
        cams[str(c)] = row
    return {"method": _SPLIT_METHOD, "applicable": True, "limit_px": float(limit_px), "half_status": statuses,
            "structure": structure,
            "cameras": cams,
            "failed": [c for c, v in cams.items() if v.get("applicable") and not v["ok"]]}
