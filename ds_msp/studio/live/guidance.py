"""Capture guidance for one camera's intrinsics, measured on the views saved so far.

What is measured:

* **Image coverage**: a grid over the image counts the saved corners in each cell.
* **Viewing-angle coverage**: once a provisional lens exists (a quick Kannala-Brandt or EUCM
  fit of the saved views with the lens-independent seed the calibration itself uses,
  :func:`ds_msp.calib.lens_seed.calibrate_from_views`), each corner's angle from the optical
  axis is measured with that lens and the angle-space periphery measure of the observability
  audit is applied (:func:`ds_msp.rig.audit._field_coverage`): the share of corners beyond 0.8
  of the largest angle the sensor sees in every direction.
* **Board tilt and distance**: from the provisional board poses: the angle between the board
  normal and the line of sight, which edge of the board is nearer the camera, and the spread of
  distances.
* **Observability**: the provisional lens and poses form a one-camera rig, and the library's
  observability audit (:func:`ds_msp.rig.audit.audit_rig`) names its weak directions.

The next-pose hint targets what is missing, in order: the image edge (angle band) where corners
do not reach yet, a tilt direction not yet seen, a distance not yet tried, then the image region
with the fewest corners. Capture is called complete from the audit and these coverage measures
(no weak direction, periphery and tilt above the audit's own thresholds, every tilt direction
seen, most of the visible image covered), never from a frame count.

All of this is advice. Which views are kept is decided by the lens-free rule of
:mod:`.diversity`; nothing here can stop a view from being kept.

Choosing views by what they add to the calibration follows the guided-capture literature:
Peng and Sturm, "Calibration Wizard: A Guidance System for Camera Calibration Based on Modelling
Geometric and Corner Uncertainty", ICCV 2019, pick the next pose that most reduces the expected
uncertainty of the intrinsics; Rojtberg and Kuijper, "Efficient Pose Selection for Interactive
Camera Calibration", ISMAR 2018, guide the user to target poses, avoiding poses that leave the
solution unreliable, until a desired quality is reached. This module does not implement either
method: it measures coverage and the audit's weak directions and turns them into a hint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Columns of the image coverage grid (rows follow the image's aspect ratio).
GRID_COLS = 8
#: Corners a grid cell needs before it counts as covered.
CELL_MIN_CORNERS = 2
#: Share of the visible grid cells that must be covered for capture to be complete.
GRID_COMPLETE = 0.7
#: Board tilt (deg, normal against line of sight) from which a view counts as tilted. The same
#: value is the observability audit's ``tilt_deg_min`` default.
TILT_MIN_DEG = 15.0
#: Share of corners beyond 0.8 of the reference field angle needed; the audit's
#: ``periphery_frac_min`` default.
PERIPHERY_MIN = 0.02
#: Farthest over nearest board distance below which more distances are asked for.
DISTANCE_RATIO_MIN = 1.5
#: Views a provisional lens is fitted from, at least.
MIN_FIT_VIEWS = 4
#: Views used for the provisional fit, at most (spread over the capture).
MAX_FIT_VIEWS = 40
TILT_DIRS = ("left", "right", "top", "bottom")
_REGIONS = (("top left", "top", "top right"), ("left", "middle", "right"),
            ("bottom left", "bottom", "bottom right"))


@dataclass
class View:
    """One saved board view: its name, detected corner ids and pixels."""

    name: str
    ids: np.ndarray
    uv: np.ndarray


def grid_shape(width: int, height: int, cols: int = GRID_COLS) -> Tuple[int, int]:
    """``(rows, cols)`` of the coverage grid: square-ish cells over the image."""
    rows = max(2, int(round(cols * height / max(width, 1))))
    return rows, cols


def cell_counts(uvs: Sequence[np.ndarray], width: int, height: int,
                shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Corners per grid cell, ``(rows, cols)`` integer array."""
    rows, cols = shape or grid_shape(width, height)
    counts = np.zeros((rows, cols), int)
    for uv in uvs:
        uv = np.asarray(uv, float).reshape(-1, 2)
        if not len(uv):
            continue
        c = np.clip((uv[:, 0] / width * cols).astype(int), 0, cols - 1)
        r = np.clip((uv[:, 1] / height * rows).astype(int), 0, rows - 1)
        np.add.at(counts, (r, c), 1)
    return counts


def new_cells(counts: np.ndarray, uv: np.ndarray, width: int, height: int) -> int:
    """How many cells that are not covered yet a view with corners ``uv`` would cover."""
    mine = cell_counts([uv], width, height, counts.shape)
    return int(np.sum((counts < CELL_MIN_CORNERS) & (counts + mine >= CELL_MIN_CORNERS)))


def sharpness(gray: np.ndarray, uv: np.ndarray) -> Optional[float]:
    """Variance of the Laplacian inside the board's bounding box: higher is sharper. Only
    comparable between views of the same board and camera."""
    import cv2

    uv = np.asarray(uv, float).reshape(-1, 2)
    if len(uv) < 4:
        return None
    h, w = gray.shape[:2]
    x0, y0 = np.floor(uv.min(axis=0)).astype(int)
    x1, y1 = np.ceil(uv.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1 + 1), min(h, y1 + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = gray[y0:y1, x0:x1]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def motion(prev_ids: Optional[np.ndarray], prev_uv: Optional[np.ndarray], ids: np.ndarray,
           uv: np.ndarray) -> Optional[float]:
    """Median displacement (px) of the corners two detections share, or ``None`` with fewer
    than four in common."""
    if prev_ids is None or prev_uv is None:
        return None
    common, a, b = np.intersect1d(np.asarray(prev_ids), np.asarray(ids), return_indices=True)
    if len(common) < 4:
        return None
    return float(np.median(np.linalg.norm(np.asarray(prev_uv)[a] - np.asarray(uv)[b], axis=1)))


def region_of(u: float, v: float, width: int, height: int) -> str:
    return _REGIONS[min(2, int(3 * v / height))][min(2, int(3 * u / width))]


# -- the image circle ---------------------------------------------------------------------
#: Downscale of the frames the image-circle mask is kept at.
MASK_SCALE = 8
#: Frames sampled for the mask (every :data:`MASK_EVERY`-th analysed frame), then one every
#: :data:`MASK_LATER` frames, so a scene that was dark at first still opens up.
MASK_FRAMES, MASK_EVERY, MASK_LATER = 10, 3, 30
#: A pixel is inside the image when its brightest sample exceeds this luma, or this share of the
#: 99th percentile of the brightest samples if that is higher. A fisheye's area outside its
#: image circle reads sensor black in every frame; a dark scene still has noise and light.
MASK_FLOOR, MASK_REL = 10.0, 0.08
#: Share of a cell, or of a 3 x 3 region, that must be inside the image for it to count as
#: visible, or to be suggested.
CELL_VISIBLE_MIN, REGION_VISIBLE_MIN = 0.5, 0.35


class ImageMask:
    """Where the image is, from the frames themselves and without a lens: the per-pixel maximum
    luma over sampled frames, at 1/:data:`MASK_SCALE` size."""

    def __init__(self):
        self.peak: Optional[np.ndarray] = None
        self.samples = 0
        self._seen = 0

    def offer(self, gray: np.ndarray) -> None:
        """Called for every analysed frame; samples some of them."""
        import cv2

        self._seen += 1
        early = self.samples < MASK_FRAMES and self._seen % MASK_EVERY == 1
        if not (early or self._seen % MASK_LATER == 0):
            return
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (max(1, w // MASK_SCALE), max(1, h // MASK_SCALE)),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        self.peak = small if self.peak is None else np.maximum(self.peak, small)
        self.samples += 1

    def valid(self) -> Optional[np.ndarray]:
        """Pixels inside the image (boolean, 1/:data:`MASK_SCALE` size), ``None`` before three
        samples."""
        if self.peak is None or self.samples < 3:
            return None
        thr = max(MASK_FLOOR, MASK_REL * float(np.percentile(self.peak, 99)))
        return self.peak > thr

    def cell_fraction(self, shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """Share of each coverage-grid cell inside the image, ``None`` while unknown."""
        ok = self.valid()
        if ok is None:
            return None
        rows, cols = shape
        h, w = ok.shape
        out = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                blk = ok[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
                out[r, c] = blk.mean() if blk.size else 0.0
        return out


# -- the provisional lens -----------------------------------------------------------------
@dataclass
class Provisional:
    """A quick lens fit of the saved views: the model, each view's board-to-camera pose (4 x 4)
    by name, the median reprojection error, and how many views the fit used."""

    model: Any
    poses: Dict[str, np.ndarray]
    median_px: float
    views: int


def spread(items: Sequence[Any], k: int) -> List[Any]:
    """At most ``k`` items evenly spread over ``items``."""
    if len(items) <= k:
        return list(items)
    picks = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in picks]


def fit_provisional(views: Sequence[View], board_points: np.ndarray, width: int, height: int,
                    model_name: str = "kb") -> Optional[Provisional]:
    """Fit ``model_name`` (``kb`` or ``eucm``; anything else uses ``kb``) to the views with the
    calibration's own seed (:func:`~ds_msp.calib.camera_seed.fit_camera_views`: the
    lens-independent radial seed, checked against the pinhole seed, which replaces it when
    clearly better, as the radial constraint assumes square pixels). ``None`` when the views do
    not pin a lens down."""
    import cv2

    from ...calib.camera_seed import fit_camera_views, posed_errors
    from ...models.registry import canonical_name, model_class

    name = canonical_name(model_name) if model_name else "kb"
    name = name if name in ("kb", "eucm") else "kb"
    use = [v for v in views if len(v.ids) >= 6]
    use = spread(use, MAX_FIT_VIEWS)
    if len(use) < MIN_FIT_VIEWS:
        return None
    X = [np.asarray(board_points, float)[np.asarray(v.ids, int)] for v in use]
    uv = [np.asarray(v.uv, float) for v in use]
    try:
        res = fit_camera_views(model_class(name), X, uv, None, X, uv, None, width, height, None,
                               "soft_l1", 1.0, 60)
    except (ValueError, np.linalg.LinAlgError, RuntimeError):
        return None
    if res is None or res["fit"].get("fallback") is not None:
        return None
    poses = {}
    if res["fit"]["seed"] == "radial_boards":
        median = res["fit"]["median_px"]
        for i, (rvec, tvec) in zip(res["view_indices"], res["poses"]):
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
            T[:3, 3] = np.asarray(tvec, float).ravel()
            poses[use[i].name] = T
    else:                                # the pinhole seed: each view posed with its lens
        median = res["fit"].get("seed_median_px", {}).get("pinhole")
        if median is None:
            e = posed_errors(res["model"], X, uv)
            median = float(np.median(e)) if np.isfinite(e).any() else np.nan
        for v in use:
            T = pose_of(res["model"], board_points, v.ids, v.uv)
            if T is not None:
                poses[v.name] = T
    if not np.isfinite(median):
        return None
    fitted = len(poses)
    for v in views:                      # views left out of the fit are posed with its lens
        if v.name not in poses:
            T = pose_of(res["model"], board_points, v.ids, v.uv)
            if T is not None:
                poses[v.name] = T
    return Provisional(res["model"], poses, float(median), fitted)


#: Focal lengths (px) tried for the rough lens, as fractions of the half image diagonal.
ROUGH_FOCAL_RANGE = (0.15, 2.0)


def rough_lens(views: Sequence[View], board_points: np.ndarray, width: int, height: int
               ) -> Optional[Provisional]:
    """A rough lens from as few as one view, for the pose overlay before the first real fit: an
    equidistant fisheye (Kannala-Brandt with no distortion terms) centred in the image, whose
    one focal length is the one under which robust PnP explains the views' corners best
    (golden-section search on the median reprojection error). ``None`` without a usable view."""
    from ...models.kb import KannalaBrandtModel
    from .live_error import project_board

    use = [v for v in views if len(v.ids) >= 6][-MIN_FIT_VIEWS:]
    if not use:
        return None
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    half = 0.5 * float(np.hypot(width, height))
    X = np.asarray(board_points, float)

    def lens(f):
        return KannalaBrandtModel(f, f, cx, cy, 0.0, 0.0, 0.0, 0.0)

    def cost(logf):
        m = lens(float(np.exp(logf)))
        errs = []
        for v in use:
            T = pose_of(m, X, v.ids, v.uv)
            if T is None:
                return np.inf
            q = project_board(m, X[np.asarray(v.ids, int)], T)
            errs.append(np.linalg.norm(q - np.asarray(v.uv, float), axis=1))
        e = np.concatenate(errs)
        e = e[np.isfinite(e)]
        return float(np.median(e)) if len(e) else np.inf

    lo, hi = np.log(ROUGH_FOCAL_RANGE[0] * half), np.log(ROUGH_FOCAL_RANGE[1] * half)
    grid = np.linspace(lo, hi, 9)
    costs = [cost(g) for g in grid]
    k = int(np.argmin(costs))
    if not np.isfinite(costs[k]):
        return None
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    r = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - r * (b - a), a + r * (b - a)
    fc, fd = cost(c), cost(d)
    for _ in range(14):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - r * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, d, fd
            d = a + r * (b - a)
            fd = cost(d)
    best = c if fc < fd else d
    model = lens(float(np.exp(best)))
    poses = {}
    for v in views:
        T = pose_of(model, X, v.ids, v.uv)
        if T is not None:
            poses[v.name] = T
    return Provisional(model, poses, float(min(fc, fd)), len(use))


def pose_of(model, board_points: np.ndarray, ids: np.ndarray, uv: np.ndarray
            ) -> Optional[np.ndarray]:
    """Board-to-camera pose of one detection with a known lens (robust PnP), or ``None``."""
    import cv2

    from ...ops.pose import solve_pnp_robust

    if len(ids) < 6:
        return None
    X = np.asarray(board_points, float)[np.asarray(ids, int)]
    try:
        ok, rvec, tvec, _inl = solve_pnp_robust(model, X, np.asarray(uv, float), max_iters=40)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not ok or rvec is None or tvec is None:
        return None
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def view_geometry(T: np.ndarray, X: np.ndarray) -> Dict[str, Any]:
    """Tilt and distance of a board seen at pose ``T`` (board to camera) with board points ``X``.

    ``tilt_deg`` is the angle between the board normal and the line of sight to the board's
    centre (as in the audit's coverage). ``nearer`` is the board edge nearer the camera, in image
    terms (camera x to the right, y down), when the tilt is at least :data:`TILT_MIN_DEG`:
    the direction within the board plane in which depth along the line of sight falls fastest.
    ``distance`` is the distance to the board's centre, in board units."""
    R, t = np.asarray(T, float)[:3, :3], np.asarray(T, float)[:3, 3]
    centre = R @ np.asarray(X, float).mean(axis=0) + t
    dist = float(np.linalg.norm(centre))
    d = centre / max(dist, 1e-12)
    n = R[:, 2]
    if n @ d > 0:
        n = -n                                          # the side facing the camera
    tilt = float(np.degrees(np.arccos(min(1.0, abs(float(n @ d))))))
    nearer = None
    if tilt >= TILT_MIN_DEG:
        g = -(d - (d @ n) * n)                          # in-plane direction of falling depth
        if abs(g[0]) >= abs(g[1]):
            nearer = "left" if g[0] < 0 else "right"
        else:
            nearer = "top" if g[1] < 0 else "bottom"
    return {"tilt_deg": tilt, "nearer": nearer, "distance": dist}


def angle_coverage(model, uvs: Sequence[np.ndarray], width: int, height: int) -> Dict[str, Any]:
    """The audit's angle-space coverage of all saved corners with the provisional lens:
    occupancy of five equal-area annuli of ``angle / reference angle``, the periphery share and
    the reference angle (deg), plus the largest angle a corner reached."""
    from ...rig.audit import _field_coverage

    uv = np.vstack([np.asarray(u, float).reshape(-1, 2) for u in uvs]) if uvs else np.zeros((0, 2))
    if not len(uv):
        return {"occupancy": [], "periphery_frac": 0.0, "reference_deg": None, "max_deg": None}
    occ, frac, ref = _field_coverage(model, uv, (width, height))
    rays, ok = model.unproject(uv)
    rays = np.asarray(rays, float).reshape(-1, 3)[np.asarray(ok, bool).ravel()]
    reach = (float(np.degrees(np.max(np.arctan2(np.linalg.norm(rays[:, :2], axis=1), rays[:, 2]))))
             if len(rays) else None)
    return {"occupancy": [float(x) for x in occ], "periphery_frac": float(frac),
            "reference_deg": ref, "max_deg": reach}


def visible_cells(model, width: int, height: int, shape: Tuple[int, int]) -> np.ndarray:
    """Grid cells whose centre has a ray through the provisional lens (a circular fisheye image
    can end before the image edge; cells outside it cannot be covered)."""
    rows, cols = shape
    u = (np.arange(cols) + 0.5) * width / cols
    v = (np.arange(rows) + 0.5) * height / rows
    uu, vv = np.meshgrid(u, v)
    _rays, ok = model.unproject(np.c_[uu.ravel(), vv.ravel()])
    return np.asarray(ok, bool).reshape(rows, cols)


def audit_views(prov: Provisional, views: Sequence[View], spec, width: int, height: int
                ) -> Optional[Dict[str, Any]]:
    """The library's observability audit on the provisional one-camera rig."""
    from ...data.observations import ObjectObs, RigState
    from ...detect.charuco import single_board_object
    from ...rig.audit import audit_rig

    obj = single_board_object(spec, 0)
    obs, poses = [], {}
    for k, v in enumerate(views):
        T = prov.poses.get(v.name)
        if T is None:
            continue
        poses[(0, k)] = T
        obs.append(ObjectObs(cam_id=0, frame_id=k, object_id=0,
                             point_rows=np.asarray(v.ids, int), pts_2d=np.asarray(v.uv, float)))
    if len(poses) < MIN_FIT_VIEWS:
        return None
    rig = RigState(cameras={0: prov.model}, T_c_g={0: np.eye(4)}, ref_cam_id=0,
                   object_poses=poses, objects={0: obj}, img_size={0: (width, height)})
    try:
        doc = audit_rig(rig, obs)
    except (ValueError, np.linalg.LinAlgError, AssertionError):
        return None
    cov = doc.get("coverage", {}).get(0, {})
    return {"n_weak": int(doc["n_weak"]), "n_soft": int(doc["n_soft"]),
            "findings": [{"kind": f.get("kind"), "params": list(f.get("params") or []),
                          "message": f.get("message")} for f in doc["findings"]],
            "periphery_frac": cov.get("periphery_frac"),
            "tilt_range_deg": cov.get("tilt_range_deg"),
            "tilt_diversity": cov.get("tilt_diversity")}


# -- the hint and the stop criterion ------------------------------------------------------
def _ranked_regions(counts: np.ndarray, visible: Optional[np.ndarray], edge: bool = False
                    ) -> List[str]:
    """The 3 x 3 image regions, fewest corners per visible cell first (only border regions with
    ``edge``); a region with less than :data:`REGION_VISIBLE_MIN` of its cells visible is never
    offered."""
    rows, cols = counts.shape
    ranked = []
    for ri in range(3):
        for ci in range(3):
            if edge and ri == 1 and ci == 1:
                continue
            r0, r1 = ri * rows // 3, (ri + 1) * rows // 3
            c0, c1 = ci * cols // 3, (ci + 1) * cols // 3
            vis = np.ones((r1 - r0, c1 - c0), bool) if visible is None else visible[r0:r1, c0:c1]
            if not vis.size or vis.mean() < REGION_VISIBLE_MIN:
                continue
            ranked.append((counts[r0:r1, c0:c1][vis].mean(), ri * 3 + ci, _REGIONS[ri][ci]))
    return [name for _v, _k, name in sorted(ranked)]


def target_key(target: Dict[str, Any]) -> str:
    """A short key of a hint's target, for skipping one the user has not managed to reach."""
    return f"{target.get('kind')}:{target.get('region') or target.get('nearer') or ''}"


def summarize(views: Sequence[View], width: int, height: int, prov: Optional[Provisional],
              geometry: Dict[str, Dict[str, Any]], audit: Optional[Dict[str, Any]],
              image_cells: Optional[np.ndarray] = None, skip: Sequence[str] = ()
              ) -> Dict[str, Any]:
    """Coverage, the next-pose hint and the stop checks for the saved views.

    ``geometry`` maps a view name to its :func:`view_geometry`. Returns ``{"grid", "angle",
    "poses", "audit", "next", "ready", "checks"}``.

    ``image_cells`` is the share of each grid cell inside the image (:class:`ImageMask`):
    cells mostly outside it are never asked for, before a lens and as a cap after one. Hints
    whose :func:`target_key` is in ``skip`` (not reached for a while) give way to the next."""
    shape = grid_shape(width, height)
    counts = cell_counts([v.uv for v in views], width, height, shape)
    visible = visible_cells(prov.model, width, height, shape) if prov is not None else None
    if image_cells is not None:
        seen = np.asarray(image_cells) >= CELL_VISIBLE_MIN
        visible = seen if visible is None else (visible & seen)
    covered = counts >= CELL_MIN_CORNERS
    vis = visible if visible is not None else np.ones_like(covered)
    grid_frac = float(covered[vis].mean()) if vis.any() else 0.0
    angle = angle_coverage(prov.model, [v.uv for v in views], width, height) if prov else None

    geos = [geometry[v.name] for v in views if v.name in geometry]
    nearer = {d: sum(1 for g in geos if g["nearer"] == d) for d in TILT_DIRS}
    dists = [g["distance"] for g in geos]
    tilts = [g["tilt_deg"] for g in geos]
    poses = {"views": len(geos), "nearer": nearer,
             "tilt_max_deg": max(tilts) if tilts else None,
             "distance_min": min(dists) if dists else None,
             "distance_max": max(dists) if dists else None,
             "distance_ratio": (max(dists) / max(min(dists), 1e-12)) if dists else None}

    periphery = audit.get("periphery_frac") if audit else (angle or {}).get("periphery_frac")
    tilt_range = audit.get("tilt_range_deg") if audit else None
    missing_dirs = [d for d in TILT_DIRS if nearer[d] == 0]
    checks = [
        {"id": "lens", "label": "Provisional lens fitted", "ok": prov is not None,
         "value": None if prov is None else f"{prov.views} views, median {prov.median_px:.2f} px"},
        {"id": "audit", "label": "No weak direction in the observability audit",
         "ok": audit is not None and audit["n_weak"] == 0,
         "value": None if audit is None else f"{audit['n_weak']} weak"},
        {"id": "periphery", "label": f"Corners beyond 0.8 of the field angle (at least {PERIPHERY_MIN:.0%})",
         "ok": periphery is not None and periphery >= PERIPHERY_MIN,
         "value": None if periphery is None else f"{periphery:.1%}"},
        {"id": "tilt", "label": f"Board tilts span {TILT_MIN_DEG:.0f} degrees or more",
         "ok": tilt_range is not None and tilt_range >= TILT_MIN_DEG,
         "value": None if tilt_range is None else f"{tilt_range:.0f}°"},
        {"id": "directions", "label": "Each board edge held nearer the camera at least once",
         "ok": prov is not None and not missing_dirs,
         "value": None if prov is None else f"{4 - len(missing_dirs)} of 4"},
        {"id": "grid", "label": f"Image covered ({GRID_COMPLETE:.0%} of the cells the lens sees)",
         "ok": grid_frac >= GRID_COMPLETE, "value": f"{grid_frac:.0%}"},
    ]
    ready = all(c["ok"] for c in checks)

    hints: List[Tuple[str, Dict[str, Any]]] = []         # in order of need
    if not views:
        hints.append(("Hold the whole board in the middle of the image, flat to the camera.",
                      {"kind": "region", "region": "middle"}))
    elif prov is None:
        for region in _ranked_regions(counts, visible):
            hints.append((f"Move the board to the {region} of the image and hold it still.",
                          {"kind": "region", "region": region}))
    else:
        if periphery is not None and periphery < PERIPHERY_MIN:
            reach = (angle or {}).get("max_deg")
            ref = (angle or {}).get("reference_deg")
            far = f" (corners reach {reach:.0f}° of about {ref:.0f}°)" if reach and ref else ""
            for region in _ranked_regions(counts, visible, edge=True):
                hints.append((f"Bring the board to the {region} edge of the image, so corners "
                              f"reach the edge of the view{far}.", {"kind": "edge", "region": region}))
        for d in missing_dirs:
            hints.append((f"Tilt the board so its {d} edge is nearer the camera, by "
                          f"{TILT_MIN_DEG:.0f}° or more.", {"kind": "tilt", "nearer": d}))
        if poses["distance_ratio"] is not None and poses["distance_ratio"] < DISTANCE_RATIO_MIN:
            lo, hi = poses["distance_min"], poses["distance_max"]
            hints.append((f"Hold the board at another distance: nearer than {0.7 * lo:.3g} or "
                          f"farther than {1.4 * hi:.3g} (board units; now {lo:.3g} to {hi:.3g}).",
                          {"kind": "distance", "nearer_than": 0.7 * lo, "farther_than": 1.4 * hi}))
        if grid_frac < GRID_COMPLETE:
            for region in _ranked_regions(counts, visible):
                hints.append((f"Move the board to the {region} of the image, where few corners "
                              f"are yet.", {"kind": "region", "region": region}))
        if audit is not None and audit["n_weak"] > 0:
            f = audit["findings"][0] if audit["findings"] else {}
            hints.append((f.get("message") or "The audit finds a weak direction: add views with "
                          "new tilts.", {"kind": "audit", "params": f.get("params") or []}))
    if ready:
        hints.append(("Capture is complete by every measure here. Calibrate, or add views "
                      "anywhere for a margin.", {"kind": "done"}))
    hints.append(("Keep adding views at new positions and tilts.", {"kind": "any"}))
    skipped = set(skip)
    text, target = next(((t, g) for t, g in hints if target_key(g) not in skipped), hints[0])
    return {"grid": {"rows": shape[0], "cols": shape[1], "counts": counts.tolist(),
                     "visible": None if visible is None else visible.tolist(),
                     "covered_frac": grid_frac, "min_corners": CELL_MIN_CORNERS},
            "angle": angle, "poses": poses, "audit": audit,
            "next": {"text": text, "target": target}, "ready": ready, "checks": checks}


def near_duplicate(ids: np.ndarray, uv: np.ndarray, views: Sequence[View], width: int,
                   height: int, tol: float = 0.01, geo: Optional[Dict[str, Any]] = None,
                   geometry: Optional[Dict[str, Dict[str, Any]]] = None) -> Optional[str]:
    """The saved view this one nearly repeats, or ``None``. Used only to keep repeats out of the
    live error statistics; which views are kept is decided by :mod:`.diversity`. Most corners in common and 90 % of
    the shared corners within ``tol`` of the image diagonal of where they were. The 90th
    percentile, not the median, so that a board tilted about its centre (whose middle corners
    barely move) is not taken for the untilted view. With poses (``geo`` for this view,
    ``geometry`` for the saved ones), a view tilted 10 degrees or more differently, or with
    another edge nearer, is never a repeat."""
    diag = float(np.hypot(width, height))
    for v in views:
        common, a, b = np.intersect1d(v.ids, ids, return_indices=True)
        if len(common) < max(4, 0.8 * min(len(ids), len(v.ids))):
            continue
        other = (geometry or {}).get(v.name)
        if geo is not None and other is not None and (
                abs(geo["tilt_deg"] - other["tilt_deg"]) >= 10.0 or geo["nearer"] != other["nearer"]):
            continue
        shift = np.linalg.norm(np.asarray(v.uv)[a] - np.asarray(uv)[b], axis=1)
        if float(np.percentile(shift, 90)) < tol * diag:
            return v.name
    return None
