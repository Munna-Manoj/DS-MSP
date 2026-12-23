"""One decision for a rig calibration: can the result be used, and if not, what to capture.

Every check the pipeline runs (solver, links, observability audit, per-camera fit, coverage,
lens determination, cross-validation, extrinsic uncertainty, independent truth, second-session
validation) becomes a *reason* with a level:

- ``block``   -- the result must not be used for the cameras/links named (a pose or lens is
  undetermined, the solve failed, a refusing gate fired, or validation disagrees);
- ``caution`` -- usable, but a named quantity is weaker than its limit;
- ``info``    -- context the user should know (e.g. "not independently validated").

The decision is the worst level present: ``DO_NOT_USE`` if any ``block``,
``PROCEED_WITH_CAUTION`` if any ``caution``, else ``PROCEED``. That rule is monotone: adding a
reason can never improve the decision (``decision_rank`` below; formalised in
``formal/RigDecision.lean``).

Each reason carries a ``fix``: the concrete capture or configuration change that removes it,
naming the cameras, the link partner, the image regions to fill and, where the uncertainty
model allows it, the number of additional frames.

Pure NumPy, no I/O: the pipeline passes plain dicts (the same records written to
``calibration_acceptance.json``).
"""

from __future__ import annotations

import math
import re
from typing import Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np

PROCEED = "PROCEED"
CAUTION = "PROCEED_WITH_CAUTION"
DO_NOT_USE = "DO_NOT_USE"
LEVELS = ("info", "caution", "block")
_DECISION_OF = {"info": PROCEED, "caution": CAUTION, "block": DO_NOT_USE}
EXIT_CODE = {PROCEED: 0, CAUTION: 2, DO_NOT_USE: 3}     # 1 is reserved for crashes/config errors
_RANK = {PROCEED: 0, CAUTION: 1, DO_NOT_USE: 2}

#: image regions of a 3 x 3 grid, row-major
REGION_NAMES = ("top-left", "top", "top-right", "left", "centre", "right",
                "bottom-left", "bottom", "bottom-right")


def decision_rank(decision: str) -> int:
    """0 PROCEED < 1 PROCEED_WITH_CAUTION < 2 DO_NOT_USE."""
    return _RANK[decision]


def decide_level(levels: Iterable[str]) -> str:
    """The decision for a set of reason levels: the worst one wins."""
    worst = "info"
    for lv in levels:
        if lv not in LEVELS:
            raise ValueError(f"unknown reason level {lv!r}")
        if LEVELS.index(lv) > LEVELS.index(worst):
            worst = lv
    return _DECISION_OF[worst]


def _gate_level(gate: str) -> Optional[str]:
    """Severity of a configurable gate's failure: refuse -> block, warn -> caution, off -> None."""
    return {"refuse": "block", "warn": "caution"}.get(gate)


def _num(v) -> str:
    """A measured value for a message: three significant digits, or ``?`` when unknown."""
    return "?" if v is None else f"{float(v):.3g}"


def _reason(code: str, level: str, what: str, fix: str, *, cams: Sequence[int] = (),
            pair: Optional[str] = None, **extra) -> Dict:
    r = {"code": code, "level": level, "cams": sorted({int(c) for c in cams}), "pair": pair,
         "what": what, "fix": fix}
    r.update(extra)
    return r


#: At most this many frames are named in one reason; the rest are counted.
MAX_FRAMES_NAMED = 5


def _frame_list(items: Sequence, detail) -> str:
    """``"frame 44 (8 of 36), frame 51 (5 of 34)"``, at most :data:`MAX_FRAMES_NAMED` named.
    Items are frame-support records or ``(frame_id, n_gross, n)`` tuples."""
    def fid(x):
        return int(x["frame_id"] if isinstance(x, Mapping) else x[0])
    parts = [f"frame {fid(x)} ({detail(x)})" for x in items[:MAX_FRAMES_NAMED]]
    more = len(items) - MAX_FRAMES_NAMED
    return ", ".join(parts) + (f" and {more} more" if more > 0 else "")


def _frame_names(frames: Sequence) -> str:
    ids = [str(int(f[0])) for f in frames[:MAX_FRAMES_NAMED]]
    more = len(frames) - MAX_FRAMES_NAMED
    return ("frame " if len(frames) == 1 else "frames ") + ", ".join(ids) + (
        f" and {more} more" if more > 0 else "")


def _gross_frames_by_cam(support: Sequence[Mapping]) -> Dict[int, List[tuple]]:
    """``{cam: [(frame_id, n_gross, n_observed), ...]}`` from the frame-support audit, for the
    frames that pass it (an unsupported frame has its own reason), worst first."""
    out: Dict[int, List[tuple]] = {}
    for r in support:
        if not r.get("supported", True):
            continue
        for cam, (n_gross, n) in (r.get("gross_by_cam") or {}).items():
            if int(n_gross) > 0:
                out.setdefault(int(cam), []).append((int(r["frame_id"]), int(n_gross), int(n)))
    for frames in out.values():
        frames.sort(key=lambda f: (-f[1], f[0]))
    return out


# ----------------------------------------------------------------------- capture guidance


def empty_regions(points: np.ndarray, img_size: Sequence[int], *, min_share: float = 0.01
                  ) -> List[str]:
    """Names of the 3 x 3 image regions holding less than ``min_share`` of a camera's corners."""
    w, h = float(img_size[0]), float(img_size[1])
    if points.size == 0:
        return list(REGION_NAMES)
    ix = np.clip((points[:, 0] / w * 3).astype(int), 0, 2)
    iy = np.clip((points[:, 1] / h * 3).astype(int), 0, 2)
    counts = np.bincount(iy * 3 + ix, minlength=9)
    share = counts / max(1, counts.sum())
    return [REGION_NAMES[k] for k in range(9) if share[k] < min_share]


def best_partners(cam: int, poses_cam_to_ref: Mapping[int, np.ndarray], exclude: Iterable[int] = (),
                  k: int = 2) -> List[int]:
    """Cameras most likely to share a board view with ``cam``: smallest angle between optical
    axes, ties broken by centre distance. Uses the solved poses, so only meaningful for a camera
    whose own pose is determined."""
    if cam not in poses_cam_to_ref:
        return []
    T = np.asarray(poses_cam_to_ref[cam])
    z0, c0 = T[:3, 2], T[:3, 3]
    scored = []
    for o, To in poses_cam_to_ref.items():
        if o == cam or o in set(exclude):
            continue
        To = np.asarray(To)
        ang = math.degrees(math.acos(float(np.clip(z0 @ To[:3, 2], -1.0, 1.0))))
        scored.append((ang, float(np.linalg.norm(To[:3, 3] - c0)), o))
    return [o for _, _, o in sorted(scored)[:k]]


def frames_needed(n_now: int, sigma_now: float, sigma_limit: float) -> Optional[int]:
    """Extra frames so a 1-sigma that scales as 1/sqrt(frames) reaches ``sigma_limit``."""
    if not (n_now > 0 and np.isfinite(sigma_now) and sigma_limit > 0) or sigma_now <= sigma_limit:
        return 0 if n_now > 0 and np.isfinite(sigma_now) else None
    return int(math.ceil(n_now * (sigma_now / sigma_limit) ** 2)) - n_now


def weak_axis_advice(cov6: Optional[Sequence[Sequence[float]]], R_b_in_a: Optional[np.ndarray]
                     ) -> Optional[str]:
    """Plain advice from the weakest direction of a pair's 6x6 relative-pose covariance
    (rotation tangent then centre of ``b`` in ``a``), expressed in camera ``b``'s optical frame:
    depth (along b's optical axis) -> vary board distance; lateral -> spread board across b's
    image; roll about b's axis -> place the board off-centre; tilt -> tilt the board."""
    if cov6 is None or R_b_in_a is None:
        return None
    P = np.asarray(cov6, float)
    if P.shape != (6, 6) or not np.isfinite(P).all():
        return None
    Rb = np.asarray(R_b_in_a, float)              # columns: b's axes expressed in a
    # translation part: weakest centre direction, in b's frame
    ev_c, V_c = np.linalg.eigh(P[3:, 3:])
    dc = Rb.T @ V_c[:, -1]
    # rotation part (tangent at the relative rotation, already in b's frame for a right
    # perturbation): weakest axis
    ev_r, V_r = np.linalg.eigh(P[:3, :3])
    dr = V_r[:, -1]
    tips = []
    if abs(dc[2]) > 0.8:
        tips.append("vary the board distance (near and far) in the shared views")
    else:
        tips.append("spread the board across the shared image area (left/right/top/bottom)")
    if abs(dr[2]) > 0.8:
        tips.append("put the board off-centre so the roll about the optical axis is seen")
    else:
        tips.append("tilt the board 20-40 degrees about both of its axes")
    return "; ".join(tips)


# ----------------------------------------------------------------------- grouping

#: One line for several cameras with the same finding: (summary, fix).
_GROUPED = {
    "fixed_lens_disagrees": ("freeing the lenses moves their poses beyond the free solve's "
                             "uncertainty: the fixed lenses and this capture disagree (a wrong "
                             "reference lens moves every camera)",
                             "calibrate each camera's lens on its own (per-unit, not copied from "
                             "a sibling camera), or calibrate with intrinsics free, and re-run"),
    "camera_fit_weak": ("they fit loosely (median above the target)",
                        "calibrate their lenses on their own and check their worst views"),
    "camera_gross_corners": ("some of their corners are over 5 px off (down-weighted)",
                             "inspect their detection overlays and exclude bad views "
                             "(exclude_views)"),
    "lens_edge_uncertain": ("their lenses are determined at the centre but not towards the edges",
                            "add views with the board near the image corners and edges"),
    "lens_uncertain": ("their lens 1-sigma exceeds the limit",
                       "add views that cover the whole image, tilted 20-40 degrees"),
    "intrinsics_shared": ("groups of cameras share one copied lens",
                          "calibrate each camera's lens on its own and use those lenses"),
}


#: Within a level, reasons that explain others are listed first (and give the headline).
_ROOT_CAUSE = {"solver_numerical_failure": 0, "not_converged": 1, "camera_not_linked": 1,
               "camera_no_data": 1, "camera_fit_bad": 2, "held_lens_rejected": 3,
               "gate_refused": 8}

_CAM_PREFIX = re.compile(r"^cam(?:era)?\s*\d+(?::|'s)\s*")


def group_reasons(reasons: List[Dict]) -> List[Dict]:
    """Fold per-camera reasons of the same code and level into one line naming every camera and
    the worst case (highest ``score``, else the first); the single reasons stay in ``details``."""
    out: List[Dict] = []
    buckets: Dict[tuple, List[Dict]] = {}
    generic: Dict[tuple, List[Dict]] = {}
    for r in reasons:
        if r["code"] in _GROUPED and r["cams"]:
            buckets.setdefault((r["code"], r["level"]), []).append(r)
        elif (r["code"].startswith("audit_") or r["code"] == "link_undetermined") and r["cams"]:
            generic.setdefault((r["code"], r["level"], r["fix"]), []).append(r)
        else:
            out.append(r)
    for (code, level, fix), rs in generic.items():
        if len(rs) == 1:
            out.append(rs[0])
            continue
        cams = sorted({c for r in rs for c in r["cams"]})
        out.append(_reason(code, level, f"cameras {', '.join(map(str, cams))}: "
                           + _CAM_PREFIX.sub("", rs[0]["what"]), fix, cams=cams, details=rs))
    for (code, level), rs in buckets.items():
        if len(rs) == 1:
            out.append(rs[0])
            continue
        cams = sorted({c for r in rs for c in r["cams"]})
        worst = max(rs, key=lambda r: r.get("score", -np.inf))
        summary, fix = _GROUPED[code]
        out.append(_reason(code, level,
                           f"cameras {', '.join(map(str, cams))}: {summary}. Worst: {worst['what']}",
                           fix, cams=cams, details=rs))
    return out


# ----------------------------------------------------------------------- decision


def decide(*, per_camera: Mapping[int, Mapping[str, float]],
           img_size: Mapping[int, Sequence[int]],
           corners_by_cam: Mapping[int, np.ndarray],
           shared_frames: Mapping[str, int],
           poses_cam_to_ref: Mapping[int, np.ndarray],
           ref_cam: int,
           solver: Mapping,
           gates: Mapping[str, str],
           pass_px: float, warn_px: float,
           coverage: Optional[Mapping] = None, min_camera_coverage: float = 0.75,
           observability: Optional[Mapping] = None,
           uncertainty: Optional[Mapping] = None,
           lens: Optional[Mapping] = None,
           crossval: Optional[Mapping] = None,
           truth: Optional[Mapping] = None,
           validation: Optional[Mapping] = None,
           shared_intrinsics: Sequence[Sequence[int]] = (),
           config_warnings: Sequence[str] = (),
           fix_intrinsics: Union[bool, Collection[int]] = False,
           components: Optional[Sequence[Sequence[int]]] = None,
           lens_consistency: Optional[Mapping] = None,
           refusals: Sequence[str] = (), gate_refusals: Sequence[str] = ()) -> Dict:
    """Combine every check into ``{decision, exit_code, headline, reasons, cameras, links}``.

    ``per_camera``: ``{cam: {"n", "median", "p95", "inlier_rms", "n_gross"}}`` reprojection (px;
    ``n_gross`` counts corners past the gross-outlier line, which the robust solve down-weights,
    so they are judged by their share, not through the p95). ``components``: camera groups
    connected by shared views, reference group first (:func:`ds_msp.rig.audit.camera_components`).
    ``refusals``: messages of gates configured to ``refuse`` that fired. ``shared_frames``:
    ``{"a-b": frames where both see the target}``. ``gates``: configured gate modes
    (``audit_gate``, ``coverage_gate``, ``lens_gate``, ``crossval_gate``, ``uncertainty_gate``,
    ``convergence_gate``). The other inputs are the pipeline's acceptance records (``None`` when
    the check did not run). ``fix_intrinsics`` is ``True`` (every lens held), ``False`` or the
    collection of camera ids whose lenses were held."""
    reasons: List[Dict] = []
    cams = sorted(int(c) for c in per_camera)
    # a collection naming only some cameras: those were held, the rest estimated
    held_some: List[int] = []
    if hasattr(fix_intrinsics, "__iter__") and not isinstance(fix_intrinsics, (str, bytes)):
        named = sorted({int(c) for c in fix_intrinsics})
        if cams and set(cams) <= set(named):
            fix_intrinsics = True
        else:
            held_some = named
            fix_intrinsics = bool(named)

    def pair_frames(a: int, b: int) -> int:
        a, b = sorted((a, b))
        return int(shared_frames.get(f"{a}-{b}", 0))

    def link_fix(cam: int, partners: Sequence[int], n: int = 10) -> str:
        who = (f"camera {'/'.join(map(str, partners))}" if partners
               else "a neighbouring camera whose view overlaps it")
        regions = empty_regions(corners_by_cam.get(cam, np.zeros((0, 2))), img_size.get(cam, (1, 1)))
        where = f"; fill its empty image regions ({', '.join(regions)})" if 0 < len(regions) < 9 else ""
        return (f"capture at least {n} frames where camera {cam} and {who} see the same board at "
                f"the same time, tilting the board 20-40 degrees between frames{where}")

    # 1. solver
    if solver.get("numerical_failures"):
        reasons.append(_reason(
            "solver_numerical_failure", "block",
            f"the solve hit a non-finite cost in stage(s) {', '.join(map(str, solver['numerical_failures']))}",
            "check the detections and camera models for NaN/inf or points outside the lens model"))
    final = solver.get("final_status")
    if final is not None and str(final).upper() != "CONVERGED":
        lv = _gate_level(gates.get("convergence_gate", "warn"))
        if lv:
            reasons.append(_reason(
                "not_converged", lv, f"the final adjustment stopped as {final!r}, not converged",
                "raise number_iterations, or remove the views the report lists as outliers"))
    for c, why in (solver.get("front_end_fallbacks") or {}).items():
        reasons.append(_reason(
            "lens_seeded", "caution", f"camera {c}'s starting lens is a seed, not a fit ({why})",
            f"give camera {c} a starting lens (cam_params_path) or more frames", cams=[int(c)]))
    support = list(solver.get("frame_support") or [])
    unsupported = [r for r in support if not r.get("supported", True)]
    if unsupported:
        listed = _frame_list(unsupported, lambda r: (
            f"{int(r.get('n_supported', 0))} of {int(r.get('n_observed', 0))} corners "
            f"within {float(r.get('threshold_px', np.nan)):.1f} px"))
        reasons.append(_reason(
            "frames_unsupported", "caution",
            f"{len(unsupported)} board pose(s) do not fit their corners: {listed}; a "
            f"mis-identified board or a wrong pose, down-weighted by the robust solve",
            "add exclude_views entries for these frames or capture them again"))
    gross_frames = _gross_frames_by_cam(support)

    # 2. links: cameras not connected to the reference
    unlinked: set = set()
    unverified: set = set()      # links not checkable because another camera is unlinked
    for grp in (components or [])[1:]:
        unlinked.update(int(c) for c in grp)
    for grp in solver.get("unlinked_groups", []) or []:
        unlinked.update(int(c) for c in (grp if isinstance(grp, (list, tuple)) else [grp]))
    linked_poses = {c: T for c, T in poses_cam_to_ref.items() if c not in unlinked}
    for c in sorted(unlinked):
        n_shared = sum(pair_frames(c, o) for o in cams if o != c and o not in unlinked)
        reasons.append(_reason(
            "camera_not_linked", "block",
            f"camera {c} shares {n_shared} frame(s) with the rest of the rig, so its pose relative "
            f"to camera {ref_cam} is undetermined (the value written is a placeholder)",
            link_fix(c, []), cams=[c]))

    # 3. observability audit (structural findings only; duplicates folded)
    if observability is not None:
        seen = set()
        lv = _gate_level(gates.get("audit_gate", "warn")) or "caution"
        for f in observability.get("findings", []):
            kind, cam = f.get("kind"), f.get("cam")
            if kind == "disconnected_component" or (kind == "global_gauge" and unlinked):
                continue                          # named above from the view graph
            if cam is not None and int(cam) in unlinked:
                continue                          # a camera with no link: fix the link first
            key = (kind, cam, tuple(f.get("params") or ()))
            if key in seen:
                continue
            seen.add(key)
            fix = {
                "focal_distortion_coupling": "tilt the board 30-45 degrees towards the camera in several views",
                "periphery_underobserved": "place the board in the image corners and along the edges",
                "degenerate_motion": "move the board in all directions and rotate it about two axes",
                "frame_weak": "remove these frames (exclude_views) or re-capture them with the whole board visible",
            }.get(kind, "add views that constrain this parameter (see the explanation in the report)")
            if kind == "extrinsic_weak" and cam is not None:
                fix = link_fix(int(cam), best_partners(int(cam), linked_poses, exclude=[int(cam)]))
            reasons.append(_reason(
                f"audit_{kind}", "block" if kind != "frame_weak" else lv,
                f.get("message") or kind, fix, cams=[int(cam)] if cam is not None else []))

    # 4. per-camera fit, judged robustly: the median and the RMS of the non-gross corners; gross
    #    corners (down-weighted by the robust solve) by their share, not through the p95
    for c in cams:
        s = per_camera[c]
        n = int(s.get("n", 0))
        med = float(s.get("median", np.nan))
        irms = float(s.get("inlier_rms", np.nan))
        gross = int(s.get("n_gross", 0))
        share = gross / n if n else 1.0
        if n == 0 or not np.isfinite(med):
            reasons.append(_reason("camera_no_data", "block", f"camera {c} has no usable corners",
                                   f"check camera {c}'s images and board detection", cams=[c]))
            continue
        if med > warn_px or share > 0.5:
            reasons.append(_reason(
                "camera_fit_bad", "block",
                f"camera {c} does not fit: median {med:.2f} px, {share:.0%} of its corners "
                f"more than 5 px off",
                f"check camera {c}'s frame numbering against the other cameras (a shifted image "
                f"index pairs it with the wrong board poses), its lens model and starting "
                f"intrinsics", cams=[c]))
            continue
        if med > pass_px or (np.isfinite(irms) and irms > 2 * pass_px):
            reasons.append(_reason(
                "camera_fit_weak", "caution",
                f"camera {c} fits loosely: median {med:.2f} px, RMS without gross corners "
                f"{irms:.2f} px (target {pass_px:.2f} / {2 * pass_px:.2f})",
                f"calibrate camera {c}'s lens on its own and check its worst views", cams=[c],
                score=med))
        # gross corners in a frame the support audit still passes (a partly mis-identified
        # board) are named even below the 2% share: the robust solve hides them from the
        # median, so they would otherwise reach no reason at all
        frames = gross_frames.get(c, [])
        if share > 0.02 or frames:
            where = (f", in {_frame_list(frames, lambda f: f'{f[1]} of {f[2]}')}"
                     if frames else "")
            look = f" of {_frame_names(frames)}" if frames else ""
            reasons.append(_reason(
                "camera_gross_corners", "caution",
                f"{gross} of camera {c}'s corners ({share:.1%}) are more than 5 px off{where}; "
                f"the robust solve down-weights them",
                f"inspect camera {c}'s detection overlays{look} for mis-detected corners or bad "
                f"views and exclude them (exclude_views)", cams=[c], score=share))

    # 5. coverage (share of a camera's corners the estimate explains)
    lv = _gate_level(gates.get("coverage_gate", "warn"))
    if coverage and lv:
        for c, v in coverage.items():
            if float(v.get("coverage", 1.0)) < min_camera_coverage:
                reasons.append(_reason(
                    "camera_coverage_low", lv,
                    f"only {float(v['coverage']):.0%} of camera {c}'s corners fit within the noise band",
                    f"check camera {c}'s detections and lens model; its views may be from another board",
                    cams=[int(c)]))

    # 6. shared (copied) intrinsics with the lens held fixed
    if fix_intrinsics:
        for grp in shared_intrinsics:
            if len(grp) > 1:
                reasons.append(_reason(
                    "intrinsics_shared", "caution",
                    f"cameras {', '.join(map(str, grp))} use identical intrinsics; a lens copied from "
                    f"another unit biases its extrinsics",
                    "calibrate each of these cameras on its own (intrinsics session) and use those lenses",
                    cams=list(grp)))

    # 7. lens determination (free intrinsics)
    lv = _gate_level(gates.get("lens_gate", "warn"))
    if lens and lv:
        limit = float(lens.get("limit_px", 1.0))
        for key, v in (lens.get("cameras") or {}).items():
            c = int(key)
            if c in unlinked:
                continue
            regions = empty_regions(corners_by_cam.get(c, np.zeros((0, 2))), img_size.get(c, (1, 1)))
            fill = (f"fill the empty image regions ({', '.join(regions)})" if 0 < len(regions) < 9
                    else "add views that put the board across the whole image, including corners")
            med = v.get("sigma_median_widened_px")
            p95 = v.get("sigma_p95_px")
            if med is None:
                reasons.append(_reason("lens_unbounded", "block",
                                       f"camera {c}'s lens is not determined by its views", fill, cams=[c]))
            elif "sigma" in v.get("reasons", []):
                reasons.append(_reason("lens_uncertain", lv,
                                       f"camera {c}'s lens 1-sigma is {med:.2f} px (limit {limit:.2f})",
                                       fill, cams=[c]))
            elif p95 is not None and p95 > 3 * limit:
                reasons.append(_reason(
                    "lens_edge_uncertain", "caution",
                    f"camera {c}'s lens is determined at the centre but its 1-sigma reaches {p95:.1f} px "
                    f"towards the edges (95th percentile)", fill, cams=[c]))
            if "at_bound" in v.get("reasons", []):
                reasons.append(_reason(
                    "lens_at_bound", lv,
                    f"camera {c}'s {', '.join(v.get('params_at_bound', []))} stopped at an optimizer bound",
                    f"check camera {c}'s lens model choice", cams=[c]))

    # 8. lens cross-validation
    lv = _gate_level(gates.get("crossval_gate", "off"))
    if crossval and crossval.get("applicable", True) and lv:
        for key in crossval.get("failed", []) or []:
            c = int(key)
            reasons.append(_reason(
                "lens_crossval", lv,
                f"two halves of camera {c}'s views give different lenses",
                f"add views of camera {c} across its whole image, or validate on a second capture",
                cams=[c]))

    # 9. extrinsic uncertainty per link
    links = []
    if uncertainty is not None:
        lim_r = (uncertainty.get("limits") or {}).get("max_rotation_sigma_deg")
        lim_c = (uncertainty.get("limits") or {}).get("max_centre_sigma")
        lv = _gate_level(gates.get("uncertainty_gate", "warn")) or "caution"
        for key, p in (uncertainty.get("pairs") or {}).items():
            a, b = (int(x) for x in key.split("-"))
            rs, cs = p.get("rotation_sigma_deg_t"), p.get("centre_sigma_t")
            row = {"pair": key, "shared_frames": pair_frames(a, b), "rotation_sigma_deg": rs,
                   "centre_sigma": cs, "identifiable": bool(p.get("identifiable", True))}
            links.append(row)
            if a in unlinked or b in unlinked:
                continue
            if not row["identifiable"]:
                # with a disconnected camera the whole information matrix is singular: that is
                # reported once, as camera_not_linked, not again for every connected link
                if ref_cam in (a, b) and unlinked:
                    unverified.add(b if a == ref_cam else a)
                if ref_cam in (a, b) and not unlinked:
                    other = b if a == ref_cam else a
                    reasons.append(_reason(
                        "link_undetermined", "block",
                        f"camera {other}'s pose uncertainty cannot be computed: the information "
                        f"matrix is singular (a lens or pose parameter is unconstrained; see the "
                        f"observability findings)",
                        "fix the observability findings first; with free intrinsics, check the "
                        "lens model's starting values (e.g. a sphere-model parameter stuck at "
                        "its initial value)", cams=[other], pair=key))
                continue
            over_r = lim_r is not None and rs is not None and rs > lim_r
            over_c = lim_c is not None and cs is not None and cs > lim_c
            if (over_r or over_c) and ref_cam in (a, b):
                other = b if a == ref_cam else a
                n_now = max(1, row["shared_frames"])
                need = max(frames_needed(n_now, rs, lim_r) or 0 if over_r else 0,
                           frames_needed(n_now, cs, lim_c) or 0 if over_c else 0)
                Rb = None
                if a in poses_cam_to_ref and b in poses_cam_to_ref:
                    Ta, Tb = np.asarray(poses_cam_to_ref[a]), np.asarray(poses_cam_to_ref[b])
                    Rb = Ta[:3, :3].T @ Tb[:3, :3]
                how = weak_axis_advice(p.get("covariance"), Rb)
                partners = best_partners(other, linked_poses, exclude=[other])
                reasons.append(_reason(
                    "link_uncertain", lv,
                    f"camera {other}'s pose is known to {rs:.3f} deg / {cs:.4g} (1-sigma; limit "
                    + " / ".join(x for x in (f"{lim_r} deg" if lim_r is not None else "",
                                             f"{lim_c}" if lim_c is not None else "") if x)
                    + ")",
                    f"capture about {need} more frame{'s' if need != 1 else ''} where camera "
                    f"{other} and camera "
                    f"{'/'.join(map(str, partners or [ref_cam]))} both see the board"
                    + (f"; {how}" if how else ""),
                    cams=[other], pair=key))
        if lim_r is None and lim_c is None and uncertainty.get("pairs"):
            worst = max(((k, p) for k, p in uncertainty["pairs"].items()
                         if p.get("rotation_sigma_deg_t") is not None),
                        key=lambda kv: kv[1]["rotation_sigma_deg_t"], default=None)
            if worst:
                reasons.append(_reason(
                    "link_limits_unset", "info",
                    "no uncertainty limits are set; the weakest link is camera "
                    + " to camera ".join(str(worst[0]).split("-"))
                    + f" at {worst[1]['rotation_sigma_deg_t']:.3f} deg / "
                    f"{worst[1]['centre_sigma_t']:.4g}",
                    "set max_rotation_sigma_deg and max_centre_sigma to what your application needs"))

    # 9b. fixed lenses: the pose sigma assumes the lens is exact
    if fix_intrinsics and uncertainty is not None and held_some:
        who = (f"camera {held_some[0]}" if len(held_some) == 1
               else "cameras " + ", ".join(map(str, held_some)))
        reasons.append(_reason(
            "sigma_assumes_exact_lens", "info",
            f"the intrinsics of {who} were held fixed (the other lenses were estimated), so the "
            "pose 1-sigma values assume those lenses are exact "
            "(a 1% focal error moved a camera 14-16 mm on a 20-camera test rig)",
            "use per-unit lenses calibrated for each camera, and validate on a second capture",
            cams=list(held_some)))
    elif fix_intrinsics and uncertainty is not None:
        reasons.append(_reason(
            "sigma_assumes_exact_lens", "info",
            "intrinsics were held fixed, so the pose 1-sigma values assume those lenses are exact "
            "(a 1% focal error moved a camera 14-16 mm on a 20-camera test rig)",
            "use per-unit lenses calibrated for each camera, and validate on a second capture"))
    if lens_consistency is not None:
        held_lc = lens_consistency.get("held_cameras")
        rejected = [int(c) for c in lens_consistency.get("held_rejected") or []]
        if rejected:
            rows = lens_consistency.get("held_lens") or {}
            worst = max(rejected, key=lambda c: rows.get(str(c), {}).get("d2") or 0.0)
            w = rows.get(str(worst), {})
            who = (f"camera {rejected[0]}" if len(rejected) == 1
                   else "cameras " + ", ".join(map(str, rejected)))
            focal = next((r.get("focal_change_pct") for r in lens_consistency.get("cameras", [])
                          if int(r["cam"]) == worst), None)
            reasons.append(_reason(
                "held_lens_rejected", "caution",
                f"the photos reject the held lens of {who}: freed, camera {worst}'s lens moves its "
                f"projection by {_num(w.get('shift_px'))} px where the free solve's lens "
                f"1-sigma is {_num(w.get('sigma_px'))} px"
                + (f", and its focal changes by {focal:+.2f}%" if focal is not None else "")
                + "; a wrong held lens moves every camera's pose",
                f"check or re-calibrate the lens of {who}, or estimate it here "
                "(fix_intrinsic_per_camera 0)", cams=rejected,
                score=float(w.get("d2") or 0.0)))
        for row in lens_consistency.get("cameras", []):
            if row.get("status") != "inconsistent":
                continue
            c = int(row["cam"])
            if held_lc is not None and (c not in held_lc or (rejected and c not in rejected)):
                # this camera's lens was estimated in both solves (or was held and the photos
                # accept it): freeing the held lenses moved it, so one of them disagrees with
                # the capture
                src = rejected or held_lc
                hl = ("camera " + str(src[0]) if len(src) == 1
                      else "cameras " + ", ".join(map(str, src)))
                reasons.append(_reason(
                    "fixed_lens_disagrees", "caution",
                    f"freeing the held lenses ({hl}) moves camera {c}'s pose by "
                    f"{row['rotation_deg']:.3f} deg / {row['centre']:.4g} (about "
                    f"{row['z']:.1f} sigma of the free solve): a held lens and this capture "
                    f"disagree",
                    f"check the held lenses of {hl} (per-unit, not copied from a sibling "
                    f"camera) and re-run", cams=[c], score=float(row["z"])))
                continue
            reasons.append(_reason(
                "fixed_lens_disagrees", "caution",
                f"freeing camera {c}'s lens moves its pose by {row['rotation_deg']:.3f} deg / "
                f"{row['centre']:.4g} (about {row['z']:.1f} sigma of the free solve) and changes "
                f"its focal by {row['focal_change_pct']:+.2f}%: the fixed lens and this capture "
                f"disagree",
                f"calibrate camera {c}'s lens on its own (per-unit, not copied from a sibling "
                f"camera) and re-run", cams=[c], score=float(row["z"])))

    for msg in refusals:
        reasons.append(_reason("gate_refused", "block", str(msg),
                               "see the reason above; the gate was configured to refuse"))

    # 10. independent truth and second-session validation
    if truth and truth.get("status") == "EVALUATED":
        ok = (truth.get("limit_checks") or {}).get("all_pass")
        if ok is False:
            reasons.append(_reason("truth_failed", "block",
                                   "the poses disagree with the independent reference beyond its limits",
                                   "see the reference comparison table; re-check the camera mounts"))
    if validation is not None:
        reasons += _validation_reasons(validation, _lens_cams(reasons))
    else:
        reasons.append(_reason(
            "not_validated", "info", "the poses were not checked against a second capture",
            "set validate_config to a second capture of the rig before relying on the poses"))

    for w in config_warnings:
        reasons.append(_reason("config_warning", "caution", str(w), "fix or remove the config key"))

    # a gate configured to refuse that fired must block, even when the check above that models
    # it did not (e.g. an uncertainty limit exceeded on a link that excludes the reference)
    if gate_refusals and not any(r["level"] == "block" for r in reasons):
        for msg in gate_refusals:
            reasons.append(_reason("gate_refused", "block", str(msg),
                                   "see the reason above; the gate was configured to refuse"))
    reasons = group_reasons(reasons)
    decision = decide_level(r["level"] for r in reasons)
    status = {c: "ok" for c in cams}
    for r in reasons:
        for c in r["cams"]:
            if c in status and LEVELS.index(r["level"]) > LEVELS.index(
                    {"ok": "info", "caution": "caution", "block": "block"}[status[c]]):
                status[c] = "block" if r["level"] == "block" else "caution"
    for c in unverified:
        if status.get(c) == "ok":
            status[c] = "unverified"
    order = {"block": 0, "caution": 1, "info": 2}
    reasons.sort(key=lambda r: (order[r["level"]], _ROOT_CAUSE.get(r["code"], 9),
                                r["cams"][:1] or [-1], r["code"]))
    blocking = [r for r in reasons if r["level"] == "block"]
    caution = [r for r in reasons if r["level"] == "caution"]
    headline = (blocking[0]["what"] if blocking else caution[0]["what"] if caution
                else "every check passed")
    return {"decision": decision, "exit_code": EXIT_CODE[decision], "headline": headline,
            "reasons": reasons, "cameras": {str(c): s for c, s in status.items()},
            "links": links, "rule": "worst reason level: block -> DO_NOT_USE, caution -> "
                                    "PROCEED_WITH_CAUTION, otherwise PROCEED"}


#: Codes whose cameras have a lens suspected of biasing their pose.
_LENS_SUSPECT = ("fixed_lens_disagrees", "intrinsics_shared", "camera_fit_weak")


def _validation_reasons(validation: Mapping, lens_cams) -> List[Dict]:
    """Reasons for a second-session comparison: one blocking item for every disagreeing camera
    (whose fix names which cameras also have a flagged lens), a caution for cameras that could
    not be checked, and "validated" only when every camera was checked and agrees."""
    rows = validation.get("cameras", [])
    fails = [r for r in rows if r.get("status") == "fail"]
    unchecked = sorted(int(r["cam"]) for r in rows if r.get("status") in ("unknown", "missing"))
    out: List[Dict] = []
    if fails:
        cams = sorted(int(r["cam"]) for r in fails)
        worst = max(fails, key=lambda r: max(x for x in (r.get("d2_rotation"), r.get("d2_centre"),
                                                         0.0) if x is not None))
        lens = [c for c in cams if c in lens_cams]
        other = [c for c in cams if c not in lens_cams]
        fix = []
        if lens:
            fix.append(f"camera{'s' if len(lens) > 1 else ''} {', '.join(map(str, lens))}: the "
                       f"fixed lens is also flagged; calibrate it per unit and validate again")
        if other:
            fix.append(f"camera{'s' if len(other) > 1 else ''} {', '.join(map(str, other))}: "
                       f"check the mount (did it move between captures?), then the lens")
        what = (f"camera{'s' if len(cams) > 1 else ''} {', '.join(map(str, cams))}: pose differs "
                f"between the two captures beyond both sessions' uncertainty. Worst: camera "
                f"{int(worst['cam'])} by {worst['rotation_deg']:.3f} deg / {worst['centre']:.4g} "
                f"({worst['why']})")
        out.append(_reason("validation_disagrees", "block", what, "; ".join(fix), cams=cams,
                           details=fails))
    if unchecked:
        out.append(_reason(
            "validation_incomplete", "caution",
            f"camera{'s' if len(unchecked) > 1 else ''} {', '.join(map(str, unchecked))} could "
            f"not be checked against the second capture (not solved there, no covariance, or "
            f"too few frames)", "make sure every camera sees the board in the second capture "
            "and that uncertainty_gate is not off", cams=unchecked))
    second = validation.get("second_session_decision")
    if second == DO_NOT_USE:
        out.append(_reason(
            "validation_session_unusable", "caution",
            "the second capture's own calibration was DO NOT USE, so the comparison is weak",
            "fix the second capture (see validation/calibration_report.txt) and validate again"))
    if not fails and not unchecked and rows:
        out.append(_reason(
            "validated", "info",
            f"all {len(rows)} camera poses agree with the second capture within both sessions' "
            f"uncertainty (median difference {validation.get('median_centre') or 0:.4g})",
            "no action"))
    return out


def _lens_cams(reasons) -> set:
    return {c for r in reasons if r["code"] in _LENS_SUSPECT for c in (r.get("cams") or [])}



def add_missing_cameras(decision: Dict, missing) -> Dict:
    """Block a decision for configured cameras that produced no data (they are absent from the
    solution, so no per-camera check could name them)."""
    missing = sorted(int(c) for c in missing)
    if not missing:
        return decision
    reasons = list(decision["reasons"]) + [_reason(
        "camera_no_data", "block",
        f"camera {c} found the board in none of its images and is missing from the result",
        f"check camera {c}'s images, its folder name and the board description", cams=[c])
        for c in missing]
    out = dict(decision)
    out["reasons"] = reasons
    out["decision"] = decide_level(r["level"] for r in reasons)
    out["exit_code"] = EXIT_CODE[out["decision"]]
    status = dict(out.get("cameras") or {})
    for c in missing:
        status[str(c)] = "block"
    out["cameras"] = status
    out["headline"] = next(r["what"] for r in reasons if r["level"] == "block")
    return out


def add_validation(decision: Dict, validation: Mapping) -> Dict:
    """Fold a second-session validation (:func:`ds_msp.rig.validate.compare_sessions`) into an
    existing decision: the "not validated" note is replaced by one reason per disagreeing camera
    (``block``) or a confirming note, and the decision is recomputed (worst level wins)."""
    reasons = [r for r in decision["reasons"] if r["code"] not in (
        "not_validated", "validation_disagrees", "validated", "validation_incomplete",
        "validation_session_unusable")]
    reasons += _validation_reasons(validation, _lens_cams(reasons))
    out = dict(decision)
    out["reasons"] = reasons
    out["decision"] = decide_level(r["level"] for r in reasons)
    out["exit_code"] = EXIT_CODE[out["decision"]]
    status = dict(out.get("cameras") or {})
    for r in (r for r in validation.get("cameras", []) if r.get("status") == "fail"):
        status[str(int(r["cam"]))] = "block"
    out["cameras"] = status
    blocking = [r for r in reasons if r["level"] == "block"]
    caution = [r for r in reasons if r["level"] == "caution"]
    out["headline"] = (blocking[0]["what"] if blocking else caution[0]["what"] if caution
                       else "every check passed")
    return out
