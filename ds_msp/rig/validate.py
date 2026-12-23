"""Checks that test a solved rig against data it was not tuned on.

- :func:`lens_consistency` -- with intrinsics held fixed, re-solve once with every lens free and
  measure how far each camera's pose moves. The pose 1-sigma assumes the fixed lens is exact; a
  pose that moves by many sigma when its lens is freed shows the fixed lens and the capture
  disagree (measured on a 20-camera rig: a 1% focal error moved a camera 14-16 mm, 14-68 sigma,
  while its reprojection error stayed sub-pixel and in one case improved).
- :func:`compare_sessions` -- the same rig solved on a second capture: per-camera relative pose
  to the reference compared with the dimensionless Mahalanobis distance squared under the *sum*
  of both sessions' 3x3 covariances (rotation and centre separately).

  The default :func:`pose_threshold` uses Hotelling's T^2 with the smaller session's frame
  count and Bonferroni correction over both tests per camera (``FAMILY_ALPHA = 0.01``).
  With an unknown frame count it uses chi-square with 3 degrees of freedom.

  A scalar "distance / worst-axis sigma" mixes a 3-D norm with a 1-D sigma and has
  little power: on the 20-camera rig it missed a 0.29 deg camera rotation (Mahalanobis d^2 = 324).

Both return JSON-safe dicts that :func:`ds_msp.rig.decision.decide` turns into reasons.
"""

from __future__ import annotations

import copy
from typing import Collection, Dict, List, Mapping, Optional

import numpy as np

from ..core.lie import so3_log
from .types import ObjectObs, RigState

#: Upper-tail chi-square(3) quantile at p = 0.001 (the large-sample, single-test limit).
CHI2_3_P001 = 16.266
#: Family-wise false-alarm rate of a whole rig's pose tests (Bonferroni over every test).
FAMILY_ALPHA = 0.01


def pose_threshold(n_tests: int, n_clusters: Optional[int] = None,
                   alpha: float = FAMILY_ALPHA) -> Optional[float]:
    """Threshold on a 3-vector's Mahalanobis d^2 when ``n_tests`` such tests are made on one rig
    (Bonferroni: each at ``alpha / n_tests``) and the covariance is a frame-clustered sandwich
    from ``n_clusters`` frames. Such a covariance is estimated from about ``G - 1`` degrees of
    freedom, so d^2 follows Hotelling's T^2: ``3 nu / (nu - 2) * F(3, nu - 2)`` with
    ``nu = G - 1``, not chi-square(3) (measured with exact lenses, 20 frames: mean d^2 4.6-5.3,
    and 7-14% of correct cameras over the chi-square limit). ``None`` when ``nu - 2 < 1``
    (too few frames to test); chi-square(3) when ``n_clusters`` is unknown."""
    from scipy import stats

    a = alpha / max(1, int(n_tests))
    if n_clusters is None:
        return float(stats.chi2.ppf(1.0 - a, 3))
    nu = int(n_clusters) - 1
    if nu - 2 < 1:
        return None
    return float(3.0 * nu / (nu - 2) * stats.f.ppf(1.0 - a, 3, nu - 2))


def _rel(Ta: np.ndarray, Tb: np.ndarray):
    """Rotation a -> b and the centre of camera b in camera a's frame (``pair_uncertainty``'s
    convention for pair ``"a-b"``)."""
    T = Tb @ np.linalg.inv(Ta)
    return T[:3, :3], -T[:3, :3].T @ T[:3, 3]


def _pair_key(a: int, b: int) -> str:
    return f"{min(a, b)}-{max(a, b)}"


def _maha(d: np.ndarray, P: Optional[np.ndarray]) -> Optional[float]:
    if P is None or not np.isfinite(P).all():
        return None
    try:
        return float(d @ np.linalg.solve(P, d))
    except np.linalg.LinAlgError:
        return None


def pose_differences(T_a: Mapping[int, np.ndarray], T_b: Mapping[int, np.ndarray], ref: int,
                     pairs_a: Mapping[str, Mapping], pairs_b: Optional[Mapping[str, Mapping]] = None,
                     *, units_to_mm: Optional[float] = None) -> List[Dict]:
    """Per camera: the difference between two solutions of its pose relative to ``ref`` (both
    ``{cam: T_c_g}``), in the pair convention of ``pairs_a`` (``"a-b"`` = camera b in a), with
    Mahalanobis d^2 under ``cov_a + cov_b`` (``cov_b`` omitted when ``pairs_b`` is None)."""
    rows = []
    for c in sorted(set(T_a) & set(T_b)):
        if c == ref:
            continue
        a, b = sorted((ref, c))
        key = _pair_key(a, b)
        Ra, Ca = _rel(np.asarray(T_a[a]), np.asarray(T_a[b]))
        Rb, Cb = _rel(np.asarray(T_b[a]), np.asarray(T_b[b]))
        dr = so3_log(Ra.T @ Rb)
        dc = Cb - Ca
        Pa = (pairs_a.get(key) or {}).get("covariance")
        Pb = None if pairs_b is None else (pairs_b.get(key) or {}).get("covariance")
        P = None
        if Pa is not None and (pairs_b is None or Pb is not None):
            P = np.asarray(Pa, float) + (np.asarray(Pb, float) if Pb is not None else 0.0)
        d2_r = _maha(dr, None if P is None else P[:3, :3])
        d2_c = _maha(dc, None if P is None else P[3:, 3:])
        rows.append({"cam": int(c), "pair": key,
                     "rotation_deg": float(np.degrees(np.linalg.norm(dr))),
                     "centre": float(np.linalg.norm(dc)),
                     "centre_mm": None if units_to_mm is None else float(np.linalg.norm(dc) * units_to_mm),
                     "d2_rotation": d2_r, "d2_centre": d2_c})
    return rows


def lens_consistency(rig: RigState, object_obs: List[ObjectObs], uncertainty: Mapping, *,
                     noise_bound: Optional[float] = None, refine_boards: bool = False,
                     bend_boards: bool = False, max_iter: int = 50,
                     threshold: Optional[float] = None,
                     held: Optional[Collection[int]] = None) -> Dict:
    """Re-solve ``rig`` (solved with fixed intrinsics) once with every lens free and test, per
    camera, whether its pose relative to the reference moved more than the free solve's own
    uncertainty allows (a Hausman-type test of nested estimators: if the fixed lens is right,
    both solutions estimate the same pose and their difference has covariance
    ``P_free - P_fixed``, bounded by ``P_free``).

    The dimensionless Mahalanobis distance squared under ``P_free`` is tested for rotation
    and centre separately. Unless ``threshold`` is supplied, :func:`pose_threshold` uses
    Hotelling's T^2 with the free solve's frame count and Bonferroni correction over both
    tests per non-reference camera (``FAMILY_ALPHA = 0.01``).

    With an unknown frame count it uses chi-square(3); too few frames leave the default
    threshold undefined and produce an ``unknown`` result. An unavailable or unusable
    covariance also produces ``unknown``.

    Using ``P_free`` makes the test conservative. The fixed solve's sigma is not used: it
    assumes the lens is exact, so every lens error would look significant against it.

    ``held`` (default: every camera) names the cameras whose lenses the solve held. When it is
    a strict subset, ``focal_change_pct`` is reported only for those cameras (the others were
    estimated in both solves) and the result lists them as ``held_cameras``. Each held lens is
    then tested on its own (:func:`ds_msp.rig.lens_check.held_lens_shift`): ``held_lens`` gives
    its projection shift against the free solve's lens 1-sigma, and ``held_rejected`` lists the
    held lenses the photos reject. A wrong held lens moves every camera's pose, so this names
    the lens to fix where the pose test cannot."""
    from . import bundle

    free = bundle.refine(copy.deepcopy(rig), object_obs, fix_intrinsics=False,
                         robust_kernel="cauchy", robust_scale="auto", noise_bound=noise_bound,
                         refine_boards=refine_boards, bend_boards=bend_boards, max_iter=max_iter)
    # the free solve used the Cauchy kernel: its covariance must too (the copied solver report
    # would name the fixed solve's estimator)
    try:
        unc_free = bundle.shared_covariance(free, object_obs, fix_intrinsics=False,
                                            refine_boards=refine_boards, bend_boards=bend_boards,
                                            kernel="cauchy")
        pairs_free = {f"{a}-{b}": v for (a, b), v in bundle.pair_uncertainty(free, unc_free).items()}
        n_clusters = unc_free.get("n_clusters")
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        pairs_free, n_clusters = {}, None
    rows = pose_differences(rig.T_c_g, free.T_c_g, rig.ref_cam_id, pairs_free)
    if threshold is None:
        threshold = pose_threshold(2 * len(rows), n_clusters)
    partial = held is not None and not set(rig.cameras) <= {int(c) for c in held}
    held_set = set(rig.cameras) if held is None else {int(c) for c in held} & set(rig.cameras)

    def _focal_change(c: int) -> Optional[float]:
        if c not in held_set:
            return None
        f0 = float(getattr(rig.cameras[c], "fx", np.nan))
        f1 = float(getattr(free.cameras[c], "fx", np.nan))
        return float(100.0 * (f1 - f0) / f0) if np.isfinite(f0) and f0 else None

    for row in rows:
        c = row["cam"]
        row["focal_change_pct"] = _focal_change(c)
        d2 = [x for x in (row["d2_rotation"], row["d2_centre"]) if x is not None]
        if len(d2) < 2 or threshold is None:
            row["status"], row["z"] = "unknown", None
            continue
        row["z"] = float(np.sqrt(max(d2) / 3.0))          # RMS sigma per axis, for display
        row["status"] = "inconsistent" if max(d2) > threshold else "ok"
    out = {"method": "one joint re-solve with every lens free; Mahalanobis distance of each "
                     "camera's pose shift under the free solve's covariance (Hausman-type, "
                     "conservative), Hotelling T^2 with the frame count, Bonferroni over the "
                     f"rig at {FAMILY_ALPHA}. A wrong reference lens moves every camera.",
           "threshold": threshold,
           "reference_focal_change_pct": _focal_change(rig.ref_cam_id),
           "cameras": rows,
           "inconsistent": [r["cam"] for r in rows if r["status"] == "inconsistent"]}
    if partial:
        out["held_cameras"] = sorted(held_set)
        # which held lens the photos reject: each held lens against the free solve's lens sigma
        shift = {}
        if pairs_free:
            from .lens_check import held_lens_shift
            try:
                shift = held_lens_shift(rig, free, object_obs, unc_free, held_set,
                                        alpha=FAMILY_ALPHA)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                shift = {}
        out["held_lens"] = {str(c): shift.get(c, {"status": "unknown"}) for c in sorted(held_set)}
        out["held_rejected"] = [c for c in sorted(held_set)
                                if shift.get(c, {}).get("status") == "rejected"]
    return out


def compare_sessions(T_main: Mapping[int, np.ndarray], pairs_main: Mapping[str, Mapping],
                     T_check: Mapping[int, np.ndarray], pairs_check: Mapping[str, Mapping],
                     ref: int, *, units_to_mm: Optional[float] = None,
                     threshold: Optional[float] = None, n_clusters: Optional[int] = None,
                     cams=None) -> Dict:
    """Validate the main solution against a second session's solution of the same rig.

    Each camera's pose relative to ``ref`` is compared by Mahalanobis d^2 under the sum of both
    sessions' covariances, rotation and centre separately, against :func:`pose_threshold`
    (Hotelling T^2 with ``n_clusters`` = the smaller session's frame count, Bonferroni over
    every test). A camera of ``cams`` (default: the main solution's) missing from the second
    session is ``missing``; one without a covariance is ``unknown``. Neither counts as checked."""
    expected = sorted(int(c) for c in (cams if cams is not None else T_main) if int(c) != ref)
    rows = pose_differences(T_main, T_check, ref, pairs_main, pairs_check, units_to_mm=units_to_mm)
    if threshold is None:
        threshold = pose_threshold(2 * max(1, len(expected)), n_clusters)
    got = {r["cam"] for r in rows}
    for c in expected:
        if c not in got:
            rows.append({"cam": c, "pair": _pair_key(ref, c), "rotation_deg": None,
                         "centre": None, "centre_mm": None, "d2_rotation": None,
                         "d2_centre": None, "status": "missing",
                         "why": "camera not solved in one of the sessions"})
    for r in rows:
        if r.get("status") == "missing":
            continue
        bad = []
        if r["d2_rotation"] is None or r["d2_centre"] is None or threshold is None:
            r["status"] = "unknown"
            r["why"] = ("no covariance for this pair in one session" if threshold is not None
                        else "too few frames to test")
            continue
        if r["d2_rotation"] > threshold:
            bad.append(f"rotation d^2 {r['d2_rotation']:.1f}")
        if r["d2_centre"] > threshold:
            bad.append(f"centre d^2 {r['d2_centre']:.1f}")
        r["status"] = "fail" if bad else "pass"
        r["why"] = (", ".join(bad) + f" > {threshold:.1f}") if bad else ""
    rows.sort(key=lambda r: r["cam"])
    d2 = [r[k] for r in rows for k in ("d2_rotation", "d2_centre") if r.get(k) is not None]
    centres = [r["centre"] for r in rows if r.get("centre") is not None]
    return {"method": "Mahalanobis distance of each camera's pose relative to the reference under "
                      "the sum of both sessions' covariances, rotation and centre separately; "
                      "Hotelling T^2 with the smaller session's frame count, Bonferroni over "
                      f"the rig at {FAMILY_ALPHA}",
            "threshold": threshold, "family_alpha": FAMILY_ALPHA, "n_clusters": n_clusters,
            "cameras": rows,
            "n_fail": sum(r["status"] == "fail" for r in rows),
            "n_unknown": sum(r["status"] in ("unknown", "missing") for r in rows),
            "sum_d2": float(np.sum(d2)) if d2 else None, "dof": 3 * len(d2),
            "median_centre": float(np.median(centres)) if centres else None}
