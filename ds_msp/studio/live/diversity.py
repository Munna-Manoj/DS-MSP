"""Which live views are kept: a lens-free, image-space view-diversity rule.

This is the same rule as the earlier Studio live capture, ported unchanged (constants included),
so that every view that differs from the kept ones is kept, whatever the guidance suggests.
Nothing here needs a lens: a view is described by where the board is in the image, how large it
looks, the projective skew of the board-to-image homography (which edge is nearer) and its
in-plane angle.

A view is useful (:func:`view_gain`) when any of these holds:

* it is the first view;
* its corners fall in at least :data:`MIN_NEW_CELLS` cells of a
  :data:`COVERAGE_COLS` x :data:`COVERAGE_ROWS` grid that no kept view has reached;
* it completes a variety check not completed yet (:func:`pose_progress`): an edge held nearer
  (projective skew of at least :data:`SKEW_TILT`) or a size class (small, medium, large by the
  board's span in the image);
* against the nearest kept view, the largest of these normalised differences is at least 1:
  centre shift / :data:`SHIFT_STEP`, span change / :data:`SPAN_STEP`, skew change /
  :data:`SKEW_STEP`, in-plane angle change / :data:`ROLL_STEP_DEG` degrees.

The projective skew is not a physical tilt: it is the relative projective depth change of the
fitted plane, and it is left out (never counted as zero) when the homography does not fit the
corners, as on a strongly distorted view.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The kept-view coverage grid.
COVERAGE_COLS, COVERAGE_ROWS = 12, 8
#: New grid cells that make a view useful by themselves.
MIN_NEW_CELLS = 3
#: Projective skew from which an edge counts as nearer.
SKEW_TILT = 0.12
#: Span (normalised image diagonal units) below which a board is small, and medium.
SPAN_SMALL, SPAN_MEDIUM = 0.28, 0.52
#: One step of each difference against the nearest kept view.
SHIFT_STEP, SPAN_STEP, SKEW_STEP, ROLL_STEP_DEG = 0.09, 0.11, 0.18, 22.0
#: Largest median homography fit error (normalised image units) for a skew to be measured.
HOMOGRAPHY_FIT_MAX = 0.012

#: The reason given for a view that is not useful.
SIMILAR = "Similar to a kept view; shift, tilt, or change distance"
_TILTS = ("Left edge closer", "Right edge closer", "Top edge closer", "Bottom edge closer")
_SIZES = ("Small in frame", "Medium in frame", "Large in frame")


@dataclass(frozen=True)
class View:
    """Image-space features of one board view: centre and span in normalised image units, the
    3 x 3 regions and the coverage-grid cells its corners fall in, the projective skew and the
    in-plane angle (radians), the last two ``None`` when the homography does not fit."""

    center: Tuple[float, float]
    coverage: Tuple[int, ...]
    span: float
    projective_skew: Optional[Tuple[float, float]]
    pixels: Tuple[int, ...] = ()
    roll: Optional[float] = None


def describe(world, pixels, width: int, height: int) -> View:
    """Describe the visible board without a lens. ``world`` are the board points ``(N, 3)`` of
    the detected corners, ``pixels`` their detections. Raises ``ValueError`` for fewer than six
    corners, corners outside the image or a collinear or non-planar set."""
    import cv2

    xyz = np.asarray(world, dtype=float)
    uv = np.asarray(pixels, dtype=float)
    if (width <= 0 or height <= 0 or uv.ndim != 2 or uv.shape[1] != 2
            or xyz.shape != (len(uv), 3) or len(uv) < 6 or len(uv) > 2048
            or not np.all(np.isfinite(uv)) or not np.all(np.isfinite(xyz))):
        raise ValueError("Need at least six finite paired board corners")
    image_scale = np.array([width, height], dtype=float)
    norm_uv = (uv + 0.5) / image_scale
    if np.any(norm_uv < 0) or np.any(norm_uv >= 1):
        raise ValueError("Board corner is outside the native image")
    center = norm_uv.mean(axis=0)
    span = float(np.linalg.norm(np.ptp(norm_uv, axis=0)))
    cells = np.floor(np.minimum(norm_uv * 3, 2)).astype(int)
    tiles = np.floor(norm_uv * [COVERAGE_COLS, COVERAGE_ROWS]).astype(int)
    grid = tuple(sorted({int(COVERAGE_COLS * y + x) for x, y in tiles}))
    coverage = tuple(sorted({int(3 * y + x) for x, y in cells}))
    xy = xyz[:, :2]
    world_scale = float(np.linalg.norm(np.ptp(xy, axis=0)))
    if (world_scale <= 0 or np.linalg.matrix_rank(xy - xy.mean(axis=0)) != 2
            or np.linalg.matrix_rank(norm_uv - center) != 2
            or np.ptp(xyz[:, 2]) > world_scale * 1e-6):
        raise ValueError("Need a non-collinear planar board")
    xy = (xy - xy.mean(axis=0)) / world_scale
    skew = None
    roll = None
    h, _ = cv2.findHomography(xy, norm_uv, method=0)
    if h is not None and np.all(np.isfinite(h)) and abs(h[2, 2]) > 1e-10:
        d = h[2, :2] / h[2, 2]
        homogeneous = (h @ np.column_stack((xy, np.ones(len(xy)))).T).T
        if np.all(homogeneous[:, 2] / h[2, 2] > 0.25):
            pred = homogeneous[:, :2] / homogeneous[:, 2, None]
            fit_error = float(np.median(np.linalg.norm(pred - norm_uv, axis=1)))
            if fit_error <= HOMOGRAPHY_FIT_MAX:
                skew = (float(d[0]), float(d[1]))
                tangent = (h[:2, 0] - (h[:2, 2] / h[2, 2]) * h[2, 0]) / h[2, 2]
                if np.linalg.norm(tangent) > 1e-8:
                    roll = float(np.arctan2(tangent[1] * height, tangent[0] * width))
    return View((float(center[0]), float(center[1])), coverage, span, skew, grid, roll)


def pose_progress(accepted: Sequence[View]) -> Dict[str, object]:
    """The variety checklist of the kept views: four edges held nearer, three size classes."""
    tilt: set = set()
    sizes: set = set()
    unknown = 0
    for view in accepted:
        sizes.add(0 if view.span < SPAN_SMALL else (1 if view.span < SPAN_MEDIUM else 2))
        if view.projective_skew is None:
            unknown += 1
            continue
        x, y = view.projective_skew
        for i, delta in enumerate((x, -x, y, -y)):
            if delta >= SKEW_TILT:
                tilt.add(i)
    rows = [{"label": name, "complete": i in tilt} for i, name in enumerate(_TILTS)]
    rows += [{"label": name, "complete": i in sizes} for i, name in enumerate(_SIZES)]
    return {"completed": len(tilt) + len(sizes), "total": len(rows),
            "checks": rows, "unmeasurable_tilt": unknown}


def pixel_coverage(accepted: Sequence[View], current: Optional[View] = None) -> Dict[str, object]:
    """Coverage-grid cells reached by the kept views, by ``current``, and new in ``current``."""
    kept = {cell for view in accepted for cell in view.pixels}
    candidate = set(current.pixels) if current else set()
    counts = [0] * 9
    for cell in kept:
        y, x = divmod(cell, COVERAGE_COLS)
        counts[(y * 3 // COVERAGE_ROWS) * 3 + x * 3 // COVERAGE_COLS] += 1
    capacity = [0] * 9
    for y in range(COVERAGE_ROWS):
        for x in range(COVERAGE_COLS):
            capacity[(y * 3 // COVERAGE_ROWS) * 3 + x * 3 // COVERAGE_COLS] += 1
    priority = (4, 0, 2, 6, 8, 1, 3, 5, 7)
    target = (min(priority, key=lambda i: counts[i] / capacity[i])
              if len(kept) < COVERAGE_COLS * COVERAGE_ROWS else 4)
    return {"cols": COVERAGE_COLS, "rows": COVERAGE_ROWS, "kept": sorted(kept),
            "current": sorted(candidate), "new": sorted(candidate - kept), "target": target}


def view_gain(current: View, accepted: Sequence[View]) -> Dict[str, object]:
    """Whether ``current`` adds to the kept views, and why: ``{"useful", "reasons",
    "new_cells"}``. A view that is not useful has the one reason :data:`SIMILAR`."""
    accepted = tuple(accepted)
    grid = pixel_coverage(accepted, current)
    n = len(grid["new"])
    if not accepted:
        return {"useful": True, "reasons": ["First valid board view"], "new_cells": n}
    reasons: List[str] = []
    if n >= MIN_NEW_CELLS:
        reasons.append(f"{n} new corner-coverage cells")
    old = pose_progress(accepted)
    nxt = pose_progress((*accepted, current))
    gained = [b["label"] for a, b in zip(old["checks"], nxt["checks"])
              if not a["complete"] and b["complete"]]
    reasons.extend(f"New viewpoint: {label.lower()}" for label in gained)

    def differences(other: View) -> Dict[str, float]:
        diff = {"new image position":
                float(np.linalg.norm(np.subtract(current.center, other.center))) / SHIFT_STEP,
                "different apparent distance": abs(current.span - other.span) / SPAN_STEP}
        if current.projective_skew is not None and other.projective_skew is not None:
            diff["different board tilt"] = float(np.linalg.norm(
                np.subtract(current.projective_skew, other.projective_skew))) / SKEW_STEP
        if current.roll is not None and other.roll is not None:
            delta = abs((current.roll - other.roll + np.pi / 2) % np.pi - np.pi / 2)
            diff["different in-plane angle"] = float(delta) / np.deg2rad(ROLL_STEP_DEG)
        return diff

    near = min(map(differences, accepted), key=lambda d: sum(x * x for x in d.values()))
    candidate = max(near, key=near.get)
    if near[candidate] >= 1.0:
        reasons.append(candidate.capitalize())
    return {"useful": bool(reasons), "reasons": reasons or [SIMILAR], "new_cells": n}
