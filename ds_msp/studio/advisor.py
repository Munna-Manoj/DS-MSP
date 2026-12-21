"""Checking the lens type of each camera against its photos, or against corner detections
saved by an earlier run, before a calibration is started.

A lens type that cannot bend enough for the lens still calibrates with a normal-looking error
and gives a wrong rig. This module catches that early, on a few photos: it fits a flexible
fisheye lens (Kannala-Brandt) to the board views with both seeds the calibration itself has
(:mod:`ds_msp.calib.camera_seed`), reads the field of view from it, fits the lens type the user
chose to the same views, and compares the two.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Below this horizontal field of view an ordinary (radial-tangential) lens type is suggested.
STANDARD_LENS_MAX_FOV_DEG = 100.0
#: At or above it, the ordinary lens type is still suggested when its typical error is at most
#: this factor times the fisheye lens type's on the same views. On five rendered 25-camera rigs,
#: standard lenses 106 to 109 degrees wide gave 0.65 to 0.98 times the fisheye error and
#: fisheye lenses 3.3 to 38 times (125 cameras, 12 views each); a fisheye type on those
#: standard lenses moved the worst camera of a rig by 1.4 to 10.1 mm (ADR-0045).
STANDARD_TIE_RATIO = 1.1
#: A lens type "does not fit" when its typical error exceeds the flexible lens's by this factor
#: and by this many pixels.
MISFIT_RATIO = 2.5
MISFIT_MARGIN_PX = 0.3
MIN_VIEWS = 3
#: Most photos of one camera opened while collecting its board views. In a rig each camera sees
#: the board only at some moments (19 to 42 of 99 in the 5-camera sample rig), so the photos are
#: opened coarse to fine until enough views are found.
MAX_SAMPLE_PHOTOS = 60
LOSS, F_SCALE, MAX_NFEV = "soft_l1", 1.0, 150


def _fit(cls, object_points: Sequence[np.ndarray], pixels: Sequence[np.ndarray], width: int,
         height: int) -> Optional[Dict[str, Any]]:
    """Lens type ``cls`` fitted to the views from both of the calibration's seeds, keeping the
    lower median error on the same views (:func:`ds_msp.calib.camera_seed.fit_camera_views`):
    ``{"model", "median_px", ...}``, or ``None`` when no seed gives a finite fit. A pinhole seed
    is refined on every view first, so its median is that of these views.

    The radial seed rests on the radial alignment constraint (Tsai 1987), which holds only for
    square pixels. With ``fy / fx`` far from 1 it finds no lens or a wrong one (0.53 px against
    0.05 px on a camera of the 5-camera sample rig, fy / fx = 1.33), so the pinhole seed, which
    fits ``fx`` and ``fy`` separately, is tried as well. Unlike a calibration, a radial fit is
    not dropped for a large median here, and any lower median wins: the check reports the
    lowest error the lens type reaches."""
    from ..calib.bundle import calibrate
    from ..calib.camera_seed import fit_camera_views

    X = [np.asarray(x, float) for x in object_points]
    uv = [np.asarray(u, float) for u in pixels]
    usable = [i for i, x in enumerate(X) if len(x) >= 6]
    try:
        best = fit_camera_views(cls, X, uv, None, [X[i] for i in usable], [uv[i] for i in usable],
                                None, width, height, None, LOSS, F_SCALE, MAX_NFEV,
                                max_radial_median_px=None, replace_below=1.0)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if best["fit"]["fallback"] is not None:
        return None
    if best["fit"]["seed"] == "radial_boards":
        return {"model": best["model"], "median_px": best["fit"]["median_px"]}
    try:   # the pinhole seed refined on every view, so its median is that of these views
        res = calibrate(best["model"], X, uv, [np.ones(len(x), bool) for x in X], loss=LOSS,
                        f_scale=F_SCALE, max_nfev=MAX_NFEV, multi_start=False)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return res if np.isfinite(res["median_px"]) else None


def _field_angle(model, uv: np.ndarray) -> np.ndarray:
    """Angle from the optical axis (deg) of each pixel's ray; NaN where the lens has none."""
    rays, ok = model.unproject(np.asarray(uv, float))
    rays = np.asarray(rays, float).reshape(-1, 3)
    ok = np.asarray(ok, bool).ravel() & np.isfinite(rays).all(axis=1)
    ang = np.degrees(np.arctan2(np.linalg.norm(rays[:, :2], axis=1), rays[:, 2]))
    ang[~ok] = np.nan
    return ang


def advise_from_views(object_points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
                      width: int, height: int, chosen: str, *, where: str = "sample photos",
                      choose: bool = False) -> Dict[str, Any]:
    """Judge lens type ``chosen`` for one camera from board views (3-D board points and their
    pixels, one entry per board per photo). ``where`` names the views in the messages. With
    ``choose`` (Studio is picking the type), the standard lens type is also fitted to a wide lens
    whatever ``chosen`` is, so ``pick`` does not depend on the type the camera had before.

    Returns ``verdict`` (``"ok"``, ``"misfit"``, ``"caution"`` or ``"unknown"``), a ``message``,
    ``pick`` (the type Studio sets when asked to choose, :func:`_pick`; ``None``: leave it),
    the measured field of view (``fov_h_deg`` across the image width, ``measured_to_deg`` the
    largest angle a detected corner reached), the typical error of the flexible lens
    (``reference_px``) and of the chosen one (``chosen_px``), and ``suggested``.

    The lens types are fitted to the same views, so the seed steps that do not depend on the
    lens type run once (:func:`ds_msp.calib.seed_memo.shared_seed_work`)."""
    from ..calib.seed_memo import shared_seed_work

    with shared_seed_work():
        return _advise_from_views(object_points, pixels, width, height, chosen, where=where,
                                  choose=choose)


def _advise_from_views(object_points: Sequence[np.ndarray], pixels: Sequence[np.ndarray],
                       width: int, height: int, chosen: str, *, where: str,
                       choose: bool) -> Dict[str, Any]:
    from ..models.registry import canonical_name, model_class

    chosen = canonical_name(chosen)
    out: Dict[str, Any] = {"views": len(object_points), "chosen": chosen, "verdict": "unknown",
                           "suggested": None, "fov_h_deg": None, "measured_to_deg": None,
                           "reference_px": None, "chosen_px": None, "standard_px": None,
                           "pick": None}
    if len(object_points) < MIN_VIEWS:
        out["message"] = (f"The board was found in {len(object_points)} of the {where}; "
                          f"{MIN_VIEWS} are needed to judge the lens.")
        return out
    ref = _fit(model_class("kb"), object_points, pixels, width, height)
    if ref is None:
        out["message"] = (f"The {where} do not pin the lens down; it needs views with the "
                          f"board tilted.")
        return out
    lens = ref["model"]
    # Field of view across the image width: the largest angle the fitted lens reaches on each
    # side of the middle row. A fisheye's image circle can end before the image edge, so the
    # edge pixel itself may have no ray.
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    u = np.linspace(0.0, width - 1.0, 201)
    row = _field_angle(lens, np.c_[u, np.full_like(u, cy)])
    left, right = row[u <= cx], row[u >= cx]
    seen = _field_angle(lens, np.vstack([np.asarray(p, float) for p in pixels]))
    out["reference_px"] = float(ref["median_px"])
    out["measured_to_deg"] = float(np.nanmax(seen)) if np.isfinite(seen).any() else None
    fov = (float(np.nanmax(left) + np.nanmax(right))
           if np.isfinite(left).any() and np.isfinite(right).any() else None)
    out["fov_h_deg"] = fov
    wide = fov is None or fov >= STANDARD_LENS_MAX_FOV_DEG
    out["suggested"] = "kb" if wide else "radtan"

    fit = ref if chosen == "kb" else _fit(model_class(chosen), object_points, pixels, width, height)
    chosen_px = None if fit is None else float(fit["median_px"])
    out["chosen_px"] = chosen_px
    # A wide standard lens: the ordinary lens type fits as well as the fisheye one. The width
    # alone does not tell the two apart near the limit, the fit does.
    standard_px = chosen_px if chosen == "radtan" else None
    if wide and chosen != "radtan" and choose:
        std = _fit(model_class("radtan"), object_points, pixels, width, height)
        standard_px = None if std is None else float(std["median_px"])
    out["standard_px"] = standard_px
    standard_fits = (wide and standard_px is not None
                     and standard_px <= STANDARD_TIE_RATIO * out["reference_px"])
    limit = max(MISFIT_RATIO * out["reference_px"], out["reference_px"] + MISFIT_MARGIN_PX)
    reach = "" if out["measured_to_deg"] is None else f", measured out to {out['measured_to_deg']:.0f}° from its centre"
    fov_text = "of unknown width" if fov is None else f"about {fov:.0f}° wide{reach}"
    if chosen_px is None or chosen_px > limit:
        out["verdict"] = "misfit"
        shown = "could not be fitted at all" if chosen_px is None else f"leaves {chosen_px:.2f} px"
        out["message"] = (f"This lens is {fov_text}. The chosen lens type {shown} on the {where}, "
                          f"where a fisheye lens type leaves {out['reference_px']:.2f} px.")
        out["suggested"] = "kb"
    else:
        out["verdict"] = "ok"
        out["message"] = f"This lens is {fov_text}. The chosen lens type fits ({chosen_px:.2f} px)."
        if not wide and chosen == "ucm":
            # Fits the pixels and still gives a wrong rig: on real rigs with ordinary lenses UCM
            # moved camera angles by 0.96 and 1.42 degrees at a normal reprojection error
            # (docs/RIG_REAL_DATA_EVALUATION.md, result 4). The pixel fit cannot show that.
            out["verdict"] = "caution"
            out["suggested"] = "radtan"
            out["message"] = (f"This lens is {fov_text}. UCM fits the {where} ({chosen_px:.2f} px), "
                              f"but it cannot represent an ordinary lens's distortion and has "
                              f"moved camera angles by about 1° on real rigs.")
        elif not wide and chosen != "radtan":
            out["suggested"] = chosen                 # a fisheye type on a narrow lens that fits
        elif standard_fits:
            out["suggested"] = "radtan"
            out["message"] = (f"This lens is {fov_text}. The standard lens type fits it as well as a "
                              f"fisheye lens type ({chosen_px:.2f} px against "
                              f"{out['reference_px']:.2f} px), so Studio takes it for a standard lens.")
        elif wide and chosen == "radtan":
            out["suggested"] = "kb"               # fits, but clearly worse than a fisheye type
        elif wide and chosen != "kb":
            out["suggested"] = chosen
    if standard_fits and chosen != "radtan":
        out["suggested"] = "radtan"
        out["message"] += (f" The standard lens type fits it as well as a fisheye lens type "
                           f"({standard_px:.2f} px against {out['reference_px']:.2f} px), so Studio "
                           f"takes it for a standard lens.")
    out["pick"] = _pick(out, wide, standard_fits)
    return out


def _pick(advice: Dict[str, Any], wide: bool, standard_fits: bool) -> Optional[str]:
    """The lens type Studio sets when asked to choose: a standard lens under
    :data:`STANDARD_LENS_MAX_FOV_DEG` across, and also above it when the standard type fits as
    well as a fisheye type (``standard_fits``); otherwise a fisheye type, keeping a fisheye type
    the user chose when it fits."""
    if advice["fov_h_deg"] is None:
        return "kb" if advice["verdict"] == "misfit" else None
    if not wide or standard_fits:
        return "radtan"
    if advice["verdict"] == "ok" and advice["chosen"] in ("kb", "ds", "eucm"):
        return advice["chosen"]
    return "kb"


def sample_views(root_path: str, cam: int, values: Dict[str, Any], *, per_camera: int = 12,
                 max_photos: int = MAX_SAMPLE_PHOTOS
                 ) -> Tuple[List[np.ndarray], List[np.ndarray], Optional[Tuple[int, int]], int]:
    """Board views of camera ``cam``, from photos spread over its capture and opened coarse to
    fine until ``per_camera`` show the board or ``max_photos`` were opened:
    ``(object_points, pixels, (width, height), photos_tried)``."""

    from ..detect.charuco import board_object_points
    from ..detect.store import detect_photo, prefetch
    from .photos import (board_detectors, board_specs, board_store_key, guess_prefix, run_photos,
                         spread_order)

    root = Path(root_path)
    prefix = values.get("cam_prefix") or guess_prefix(root) or "Cam_"
    files = run_photos(root, prefix, values).get(cam, [])
    specs = board_specs(values)
    detectors = board_detectors(values, specs)
    key = board_store_key(values, specs)
    boards = [np.asarray(board_object_points(s), float) for s in specs]
    order = spread_order(len(files), per_camera)
    prefetch([os.fspath(files[k]) for k in order[:per_camera + 4]],   # opened first, in parallel
             lambda: board_detectors(values, specs), key)
    points: List[np.ndarray] = []
    pixels: List[np.ndarray] = []
    size: Optional[Tuple[int, int]] = None
    tried = seen = 0
    for k in order:
        if seen >= per_camera or tried >= max_photos:
            break
        got, hits, _ = detect_photo(os.fspath(files[k]), detectors, key, min_corners=8)
        if got is None:                                   # damaged: the next photo takes its place
            continue
        tried += 1
        size = got
        seen += bool(hits)
        for board, ids, uv in hits:
            points.append(boards[board][np.asarray(ids, int)])
            pixels.append(np.asarray(uv, float))
    return points, pixels, size, tried


@functools.lru_cache(maxsize=2)
def _keypoints(path: str, _mtime_ns: int, _size: int, convention: Optional[str]):
    from ..rig.reconstruct import detect_board_obs_keypoints

    return detect_board_obs_keypoints(path, convention)


def keypoint_views(keypoints_path: str, cam: int, values: Dict[str, Any], *, per_camera: int = 12
                   ) -> Tuple[List[np.ndarray], List[np.ndarray], Optional[Tuple[int, int]], int]:
    """Board views of camera ``cam`` from up to ``per_camera`` of its saved detections, spread
    over the file: ``(object_points, pixels, (width, height), views_tried)``. A detection that
    names a board or a corner the board description in ``values`` does not have is left out,
    so a wrong description gives fewer views than were tried."""
    from ..detect.charuco import board_object_points
    from .photos import board_specs

    st = os.stat(keypoints_path)
    obs, sizes = _keypoints(os.fspath(keypoints_path), st.st_mtime_ns, st.st_size,
                            values.get("keypoints_pixel_convention") or None)
    boards = [np.asarray(board_object_points(s), float) for s in board_specs(values)]
    mine = [o for o in obs if o.cam_id == cam and len(o.corner_ids) >= 8]
    step = max(1, len(mine) // per_camera)
    picks = mine[step // 2::step][:per_camera]
    points: List[np.ndarray] = []
    pixels: List[np.ndarray] = []
    for o in picks:
        ids = np.asarray(o.corner_ids, int)
        if not 0 <= o.board_id < len(boards) or ids.min() < 0 or ids.max() >= len(boards[o.board_id]):
            continue
        points.append(boards[o.board_id][ids])
        pixels.append(np.asarray(o.pts_2d, float))
    size = sizes.get(cam)
    return points, pixels, (size if size and size[0] > 0 and size[1] > 0 else None), len(picks)


def _views(values: Dict[str, Any], cam: int):
    """The views to judge camera ``cam`` on, and what to call them: its photos when the form
    names a photo folder, else the saved detections it names."""
    if values.get("root_path"):
        return (*sample_views(str(values["root_path"]), cam, values), "sample photos")
    if values.get("keypoints_path"):
        return (*keypoint_views(str(values["keypoints_path"]), cam, values), "saved detections")
    raise ValueError("neither a photo folder nor a detections file is set")


def lens_advice(values: Dict[str, Any], cam: int, *, choose: bool = False) -> Dict[str, Any]:
    """:func:`advise_from_views` for camera ``cam`` of the photo folder (``root_path``) or the
    detections file (``keypoints_path``) in ``values``, with the lens type the form holds;
    ``choose`` as there."""
    models = list(values.get("camera_models") or [])
    chosen = str(models[cam] if cam < len(models) else (models[-1] if models else "radtan"))
    points, pixels, size, tried, where = _views(values, cam)
    if size is None:
        return {"cam": cam, "views": 0, "chosen": chosen, "verdict": "unknown", "suggested": None,
                "fov_h_deg": None, "measured_to_deg": None, "reference_px": None, "chosen_px": None,
                "standard_px": None, "pick": None,
                "photos_tried": tried, "source": where,
                "message": ("This camera has no readable photos." if where == "sample photos"
                            else "The detections file has no image size for this camera.")}
    out = advise_from_views(points, pixels, size[0], size[1], chosen, where=where, choose=choose)
    if tried and not points and where == "saved detections":
        out["message"] = ("The saved detections name corners this board description does not "
                          "have. Set the board exactly as it was when they were found.")
    out.update(cam=cam, photos_tried=tried, source=where)
    return out


def lens_file_health(values: Dict[str, Any], cam: int, lens_path: str) -> Dict[str, Any]:
    """Whether the lens values a file gives for camera ``cam`` explain that camera's photos, or
    its saved detections when ``values`` names no photo folder.

    With the lens held as given, each sample board view is posed on its own (robust PnP) and
    the remaining pixel error is measured. It is compared with the error of a Kannala-Brandt
    lens fitted to the same views from both seeds (:func:`_fit`). A file that belongs to
    another camera, another image size or another lens setting shows up as a large error before
    any calibration runs.

    Returns ``verdict`` (``"ok"``, ``"misfit"`` or ``"unknown"``), ``message``, ``given_px``
    (typical error with the given lens), ``reference_px`` (with a fitted lens) and ``views``."""
    import cv2

    from ..io.mccalib import load_camera
    from ..models.registry import model_class
    from ..ops.pose import solve_pnp_robust
    from .sources import scan_intrinsics

    out: Dict[str, Any] = {"cam": cam, "verdict": "unknown", "given_px": None,
                           "reference_px": None, "views": 0}
    listed = {c["index"]: c for c in scan_intrinsics(Path(lens_path))["cameras"]}
    if cam not in listed:
        out["message"] = "The lens file has no values for this camera."
        return out
    try:
        model = load_camera(str(lens_path), cam)
    except (KeyError, ValueError) as exc:
        out["message"] = f"The lens file's entry for this camera cannot be used: {exc}."
        return out
    points, pixels, size, _tried, where = _views(values, cam)
    out["views"] = len(points)
    out["source"] = where
    if size is None or not points:
        out["message"] = (f"The board was not found in this camera's {where}, so the lens values "
                          f"cannot be checked.")
        return out
    fw, fh = listed[cam].get("width"), listed[cam].get("height")
    if fw and fh and (fw, fh) != size:
        out["verdict"] = "misfit"
        out["message"] = (f"The lens file is for {fw} x {fh} images; the {where} are from "
                          f"{size[0]} x {size[1]} images.")
        return out
    errors: List[np.ndarray] = []
    for X, uv in zip(points, pixels):
        ok, rvec, tvec, _inl = solve_pnp_robust(model, X, uv)
        if not ok or rvec is None or tvec is None:
            errors.append(np.full(len(X), np.inf))
            continue
        R = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
        pred, valid = model.project(X @ R.T + np.asarray(tvec, float).ravel())
        e = np.linalg.norm(np.asarray(pred, float) - uv, axis=1)
        e[~np.asarray(valid, bool).ravel()] = np.inf
        errors.append(e)
    given = float(np.median(np.concatenate(errors)))
    out["given_px"] = given if np.isfinite(given) else None
    ref = (_fit(model_class("kb"), points, pixels, size[0], size[1])
           if len(points) >= MIN_VIEWS else None)
    ref_px = None if ref is None or not np.isfinite(ref["median_px"]) else float(ref["median_px"])
    out["reference_px"] = ref_px
    limit = 1.0 if ref_px is None else max(MISFIT_RATIO * ref_px, ref_px + MISFIT_MARGIN_PX)
    if not np.isfinite(given) or given > limit:
        out["verdict"] = "misfit"
        shown = "cannot place the board at all" if not np.isfinite(given) else f"leave {given:.2f} px"
        base = "" if ref_px is None else f", where a lens fitted to them leaves {ref_px:.2f} px"
        out["message"] = (f"These lens values {shown} on the {where}{base}. Check that the "
                          f"file belongs to this camera (same camera order) and this image size.")
    else:
        out["verdict"] = "ok"
        out["message"] = f"These lens values fit the {where} ({given:.2f} px)."
    return out
