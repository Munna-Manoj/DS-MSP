"""Human-readable calibration reporting: live terminal progress, a distribution-stats
summary (not just one RMS number), a pass/warn/fail verdict, and a self-contained
interactive HTML "digital twin" report.

Exists because the previous CLI experience was: silence for minutes, then a single
``max reprojection RMS: X px`` line with no distribution, no live progress, and no way to
*see* whether the recovered extrinsics/intrinsics are actually plausible. See
``docs/learn/robust_losses_and_evaluation.md`` for why a single RMS number is misleading on
a robust fit — report the full distribution instead.
"""

from __future__ import annotations

import json
import html as html_lib
import re
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.lie import so3_log
from . import bundle
from .camera_names import as_map, label_text, label_tree, names_record
from .types import RigState

# Re-export the terminal helpers for existing library callers.
from .._terminal import Stage as Stage, end_live as end_live, live_line as live_line


_BRAILLE_BITS = {
    (0, 0): 0x01, (0, 1): 0x02, (0, 2): 0x04, (0, 3): 0x40,
    (1, 0): 0x08, (1, 1): 0x10, (1, 2): 0x20, (1, 3): 0x80,
}


class BrailleCanvas:
    """A terminal pseudo-3D canvas. Unicode braille (U+2800-U+28FF) packs an 8-dot (2x4) grid
    per character cell — the standard trick (``drawille`` and kin) for real sub-character
    resolution in a plain terminal, giving ~2x4x the addressable points of one dot per
    character. Color is applied per *cell* (ANSI 24-bit truecolor), not per dot — the last dot
    drawn into a cell sets that cell's color. At calibration scale (tens of points, a handful
    of camera frustums) two points landing in the same cell is rare, and when it happens the
    color is still a defensible read (both are "roughly this error level here")."""

    def __init__(self, cols: int, rows: int):
        self.cols, self.rows = cols, rows
        self.w, self.h = cols * 2, rows * 4
        self._bits = [[0] * cols for _ in range(rows)]
        self._color = [[None] * cols for _ in range(rows)]

    def clear(self) -> None:
        """Clear every dot in the canvas (colors are left in place, unused until re-set)."""
        for row in self._bits:
            for i in range(len(row)):
                row[i] = 0

    def set(self, x: float, y: float, color: Optional[Tuple[int, int, int]] = None) -> None:
        """Light one dot at sub-character resolution.

        Parameters
        ----------
        x, y : float
            Dot coordinates in the canvas's ``(w, h) = (cols*2, rows*4)`` dot grid;
            rounded to the nearest integer dot. Out-of-bounds coordinates are
            silently ignored (no-op).
        color : tuple of int, optional
            ``(r, g, b)`` in ``0-255``, applied to the dot's whole character cell.
            If omitted, the cell's existing color (if any) is left unchanged.
        """
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < self.w and 0 <= yi < self.h):
            return
        cx, cy = xi // 2, yi // 4
        self._bits[cy][cx] |= _BRAILLE_BITS[(xi % 2, yi % 4)]
        if color is not None:
            self._color[cy][cx] = color

    def line(self, x0: float, y0: float, x1: float, y1: float,
            color: Optional[Tuple[int, int, int]] = None) -> None:
        """Draw a straight line from ``(x0, y0)`` to ``(x1, y1)`` in dot coordinates.

        Parameters
        ----------
        x0, y0, x1, y1 : float
            Endpoints in the canvas's dot grid (see :meth:`set`).
        color : tuple of int, optional
            ``(r, g, b)`` applied to every dot's cell along the line.
        """
        n = max(2, int(max(abs(x1 - x0), abs(y1 - y0))))
        for i in range(n + 1):
            t = i / n
            self.set(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, color)

    def render_lines(self) -> List[str]:
        """Render the canvas to printable text.

        Returns
        -------
        list of str
            One string per row (``self.rows`` entries), each row's braille
            characters ANSI-colored per non-empty cell.
        """
        lines = []
        for r in range(self.rows):
            parts = []
            for c in range(self.cols):
                bits = self._bits[r][c]
                ch = chr(0x2800 + bits)
                col = self._color[r][c]
                if col is not None and bits:
                    parts.append(f"\x1b[38;2;{col[0]};{col[1]};{col[2]}m{ch}\x1b[0m")
                else:
                    parts.append(ch)
            lines.append("".join(parts))
        return lines


def _orbit_basis(center: np.ndarray, radius: float, az: float, el: float):
    """Eye position + right/up/forward basis for an auto-orbiting camera looking at
    ``center`` from ``radius`` away — the same convention as the HTML report's JS viewer, so
    the terminal and browser views agree on what "orbiting" looks like."""
    dist = radius * 2.4 + 1e-6
    eye = center + dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    fwd = center - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, world_up)
    rn = np.linalg.norm(right)
    right = right / rn if rn > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, fwd)
    return eye, right, up, fwd


def _err_color(e: float) -> Tuple[int, int, int]:
    """Green -> yellow -> red by reprojection error (px), same scale as the HTML report."""
    if not np.isfinite(e):
        return (75, 81, 100)
    t = max(0.0, min(1.0, e / 3.0))
    stops = [(0.0, (74, 222, 128)), (0.5, (250, 204, 21)), (1.0, (248, 113, 113))]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t0 <= t <= t1:
            k = (t - t0) / (t1 - t0 or 1)
            return tuple(int(c0[j] + (c1[j] - c0[j]) * k) for j in range(3))
    return stops[-1][1]


class Live3DAnimator:
    """Live terminal 'digital twin' of the rig during bundle adjustment: the *real* camera
    frustums at their current ``T_c_g`` plus one actually-captured frame's board points,
    reprojected through the *current* mid-solve intrinsics/extrinsics/object-pose and colored
    by their real, current reprojection error — auto-orbiting so a static terminal grid still
    reads as 3D. This replaces the earlier loss-curve sparkline, which was too abstract to be
    meaningful: this shows the thing actually being solved for, using the real evolving
    geometry the solver's ``on_iter`` callback now carries (``core/optimize.py`` passes its
    opaque ``state``; ``rig/bundle.py::refine`` reconstructs it into a ``RigState`` before
    calling us — see that module for why this doesn't slow the solve).

    Render cost is capped by ``min_interval`` (default ~12 fps) regardless of how fast the
    solver iterates — cheap iterations just skip rendering rather than queuing frames, so a
    fast solve never pays more than a bounded, small terminal-I/O tax per calibration.
    """

    def __init__(self, obj, object_obs, *, verbose: bool = True, stream=None,
                cols: int = 64, rows: int = 20, min_interval: float = 0.08):
        self.verbose = verbose
        self.stream = stream or sys.stdout
        self.canvas = BrailleCanvas(cols, rows)
        self.min_interval = min_interval
        self._last_render = 0.0
        self._az, self._el = 0.6, 0.4
        self._n_lines = 0
        self._started = False
        self._tty = self.verbose and self.stream.isatty()
        self._throttle_every = 5
        self._step = 0
        self._stage = ""
        # EMA-smoothed view center/radius: recomputing these fresh from the *current*,
        # possibly still-wildly-converging board pose every frame made the viewport itself
        # chase the board — the camera view visibly "flew" independent of whether the board
        # was actually moving that much. Smoothing decouples "the view is stable" from "the
        # board is still converging," which is the honest way to show convergence (a fixed
        # vantage point watching points settle), not the vantage point lurching after them.
        self._center = None
        self._radius = None

        # Pick one real, richly-observed (object_id, frame_id) to animate live — an actual
        # captured pose, not a synthetic one.
        by_key: Dict[Tuple[int, int], List] = {}
        for o in object_obs:
            by_key.setdefault((o.object_id, o.frame_id), []).append(o)
        if by_key:
            key = max(by_key, key=lambda k: sum(len(o.point_rows) for o in by_key[k]))
            self._object_id, self._frame_id = key
            self._frame_obs = by_key[key]
        else:
            self._object_id = self._frame_id = None
            self._frame_obs = []
        self._pts_3d = obj.pts_3d

    def set_stage(self, name: str) -> None:
        """Optional hook a caller iterating multiple BA stages (per-object warm-up, per-group
        extrinsics, global joint, structure polish — see ``rig/calibrate.py::calibrate_rig``)
        can call between stages so the live view labels which one is running, instead of
        silently jumping from "only the board moves" to "cameras move too" with no context."""
        self._stage = name

    def __call__(self, it: int, max_iter: int, rms: float, cost: float, rig) -> None:
        """The ``on_iter(it, max_iter, rms, cost, rig)`` signature every solver calls."""
        if not self.verbose or not self._frame_obs or not np.isfinite(rms):
            return
        self._step += 1
        now = time.time()
        if self._tty:
            if self._started and now - self._last_render < self.min_interval:
                return
            self._last_render = now
            self._az += 0.045
            self._render(it, max_iter, rms, cost, rig)
        elif self._step == 1 or self._step % self._throttle_every == 0:
            stage = f"{self._stage}: " if self._stage else ""
            self.stream.write(f"  [optimizing] {stage}step {self._step}  rms={rms:.4f}px  "
                              f"cost={cost:.3g}\n")
            self.stream.flush()

    def _update_framing(self, Xg_all: np.ndarray, cam_positions: List[np.ndarray],
                        *, snap: bool = False) -> None:
        center_now = Xg_all.mean(axis=0) if len(Xg_all) else np.zeros(3)
        board_radius = (float(np.max(np.linalg.norm(Xg_all - center_now, axis=1)))
                        if len(Xg_all) else 0.0)
        # ``cam_positions`` distance is measured from the *board* centroid, not from a rig
        # baseline — on a real rig the board is typically meters away from the cameras during
        # a captured frame, so this is really "how far the camera sphere must reach to include
        # every camera", not "how spread apart the cameras are from each other". A previous
        # version down-weighted this to 0.35x to keep small boards legible when cameras are
        # far away, but that under-covers the true extent: at orbit angles where a camera sits
        # roughly perpendicular to the view direction, its transverse offset is the *full*
        # (unweighted) cam_spread, so a 0.35x radius left it projected off-canvas — exactly the
        # "camera missing from the frustum view" bug. Full inclusion (matching the HTML
        # report's ``bounds()``, which never down-weights) is the correctness floor; a small
        # legibility margin keeps points from touching the very edge.
        cam_spread = (float(np.max(np.linalg.norm(np.array(cam_positions) - center_now, axis=1)))
                     if cam_positions else 0.0)
        radius_now = max(board_radius, cam_spread) * 1.08 + 1e-6
        if self._center is None or snap:
            self._center, self._radius = center_now, radius_now
        else:
            alpha = 0.15                    # EMA weight: smooth, not frozen — still adapts
            self._center = (1 - alpha) * self._center + alpha * center_now
            self._radius = (1 - alpha) * self._radius + alpha * radius_now

    def _render(self, it: int, max_iter: int, rms: float, cost: float, rig,
               *, label: Optional[str] = None) -> None:
        key = (self._object_id, self._frame_id)
        T_g_o = rig.object_poses.get(key)
        if T_g_o is None or not rig.T_c_g:
            return
        canvas = self.canvas
        canvas.clear()

        cam_positions = []
        for T_c_g in rig.T_c_g.values():
            R, t = T_c_g[:3, :3], T_c_g[:3, 3]
            cam_positions.append(-R.T @ t)
        Xg_all = (T_g_o[:3, :3] @ self._pts_3d.T).T + T_g_o[:3, 3]
        # ``_update_framing`` fully includes camera positions (see its docstring): a partial
        # weighting used to leave cameras outside the projected frustum at some orbit angles.
        # The view itself is EMA-smoothed so it doesn't chase a still-converging board
        # frame-to-frame.
        self._update_framing(Xg_all, cam_positions, snap=(label is not None))
        center, radius = self._center, self._radius
        eye, right, up, fwd = _orbit_basis(center, radius, self._az, self._el)

        def proj(p):
            """Perspective-project a world-frame point ``p`` (3,) into canvas dot
            coordinates, or ``None`` if it is behind the orbit camera (``vz <= 1e-3``)."""
            rel = p - eye
            vx, vy, vz = rel @ right, rel @ up, rel @ fwd
            if vz <= 1e-3:
                return None
            f = canvas.h * 1.15 / vz
            return canvas.w / 2 + vx * f, canvas.h / 2 - vy * f

        size = radius * 0.16
        for T_c_g in rig.T_c_g.values():
            R, t = T_c_g[:3, :3], T_c_g[:3, 3]
            pos = -R.T @ t
            ax_x, ax_y, ax_z = R.T[:, 0], R.T[:, 1], R.T[:, 2]
            tip = pos + ax_z * size
            corners = [tip + ax_x * u * size * 0.6 + ax_y * v * size * 0.6
                      for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            p_pos, p_tip = proj(pos), proj(tip)
            frustum_color = (125, 211, 252)
            if p_pos and p_tip:
                canvas.line(*p_pos, *p_tip, color=frustum_color)
            proj_corners = [proj(pc) for pc in corners]
            for i in range(4):
                pa, pb = proj_corners[i], proj_corners[(i + 1) % 4]
                if pa and pb:
                    canvas.line(*pa, *pb, color=frustum_color)
                if p_tip and pa:
                    canvas.line(*p_tip, *pa, color=frustum_color)

        for o in self._frame_obs:
            cam = rig.cameras.get(o.cam_id)
            T_c_g = rig.T_c_g.get(o.cam_id)
            if cam is None or T_c_g is None:
                continue
            Xo = self._pts_3d[o.point_rows]
            Xg = (T_g_o[:3, :3] @ Xo.T).T + T_g_o[:3, 3]
            Xc = (T_c_g[:3, :3] @ Xg.T).T + T_c_g[:3, 3]
            uv, valid = cam.project(Xc)
            err = np.full(len(Xo), np.nan)
            err[valid] = np.linalg.norm(uv[valid] - o.pts_2d[valid], axis=1)
            for p3, e in zip(Xg, err):
                pp = proj(p3)
                if pp is not None:
                    canvas.set(*pp, color=_err_color(e))

        lines = canvas.render_lines()
        title = label or f"optimizing ({self._stage or 'live rig'}, real reprojection error)"
        header = f"{title}  iter {it}/{max_iter}  rms={rms:.4f}px"
        if not (isinstance(cost, float) and np.isnan(cost)):
            header += f"  cost={cost:.3g}"
        block = header + "\n" + "\n".join(lines)
        if self._started:
            self.stream.write(f"\x1b[{self._n_lines}A")
        self.stream.write(block + "\n")
        self.stream.flush()
        self._n_lines = 1 + len(lines)
        self._started = True

    def finish(self, final_rig=None, *, it: Optional[int] = None,
              max_iter: Optional[int] = None, rms: Optional[float] = None,
              cost: Optional[float] = None) -> None:
        """Stop the live animation. If ``final_rig`` is given, render one last, **un-
        throttled** frame from it first — the throttle (``min_interval``) exists to bound
        render cost during the solve and can otherwise skip the very last iteration, leaving
        a slightly-stale frame on screen right when the user most wants to see the converged
        result. The view snaps to this final geometry instead of easing into it (``snap``),
        since this is the answer, not one more step of a trajectory."""
        if final_rig is not None and self.verbose and self._tty and self._frame_obs:
            self._render(it if it is not None else self._step,
                        max_iter if max_iter is not None else self._step,
                        rms if rms is not None else float("nan"),
                        cost if cost is not None else float("nan"),
                        final_rig, label="converged (final result)")
        self._started = False
        self._n_lines = 0


# ---------------------------------------------------------------------------------------
# Distribution stats — mean / median / p95 / max / rms / inlier fraction, not just max RMS
# ---------------------------------------------------------------------------------------

@dataclass
class ErrorStats:
    """Distribution of reprojection errors (pixels), not just a single RMS number.

    See ``docs/learn/robust_losses_and_evaluation.md`` for why a single RMS value
    is misleading on a robust fit — this reports the shape of the error
    distribution instead. Built by :func:`camera_and_overall_stats` /
    :func:`_stats` from per-observation errors.

    Parameters
    ----------
    n : int
        Number of error samples (0 if none were available; other fields are NaN).
    mean, median, p95, max, rms : float
        Mean, median, 95th percentile, maximum, and RMS reprojection error, pixels.
    inlier_frac : float
        Fraction of errors below the ``inlier_px`` threshold used to compute this
        instance (see :func:`camera_and_overall_stats`).
    """

    n: int
    mean: float
    median: float
    p95: float
    max: float
    rms: float
    inlier_frac: float
    inlier_rms: float = float("nan")   # RMS over the non-gross corners (robust; ignores blunders)
    n_gross: int = 0                   # #corners above the gross-outlier line (mis-detections)

    def to_dict(self) -> Dict[str, float]:
        """Return the stats as a plain ``{field: value}`` dict (for JSON/HTML export)."""
        return {"n": self.n, "mean": self.mean, "median": self.median, "p95": self.p95,
                "max": self.max, "rms": self.rms, "inlier_frac": self.inlier_frac,
                "inlier_rms": self.inlier_rms, "n_gross": self.n_gross}


# The gross-outlier line: a corner reprojecting past this on a sub-pixel calibration is a
# blunder (mis-decoded ChArUco id, wrong association), not noise. The robust bundle already
# down-weights it to ~zero in the *estimate* (docs/learn/robust_losses_and_evaluation.md), so
# the calibration is correct — but a naive max/rms still *counts* it and makes a correct fit
# read as a failure. ``inlier_rms``/``n_gross`` report the robust picture without dropping
# anything, honouring the "down-weight, don't drop" philosophy.
GROSS_PX = 5.0


def _stats(e: np.ndarray, inlier_px: float, gross_px: float = GROSS_PX) -> ErrorStats:
    if e.size == 0:
        nan = float("nan")
        return ErrorStats(0, nan, nan, nan, nan, nan, 0.0, nan, 0)
    non_gross = e[e < gross_px]
    return ErrorStats(
        n=int(e.size),
        mean=float(np.mean(e)),
        median=float(np.median(e)),
        p95=float(np.percentile(e, 95)),
        max=float(np.max(e)),
        rms=float(np.sqrt(np.mean(e ** 2))),
        inlier_frac=float(np.mean(e < inlier_px)),
        inlier_rms=float(np.sqrt(np.mean(non_gross ** 2))) if non_gross.size else float("nan"),
        n_gross=int(np.count_nonzero(e >= gross_px)),
    )


def camera_and_overall_stats(rig: RigState, object_obs, inlier_px: float = 1.0,
                             gross_px: float = GROSS_PX
                             ) -> Tuple[Dict[int, ErrorStats], ErrorStats]:
    """Per-camera and rig-wide :class:`ErrorStats` over all reprojection errors (px)."""
    per_obs = bundle.per_observation_errors(rig, object_obs)
    per_cam = {c: _stats(e, inlier_px, gross_px) for c, e in per_obs.items()}
    all_e = np.concatenate(list(per_obs.values())) if per_obs else np.zeros(0)
    return per_cam, _stats(all_e, inlier_px, gross_px)


# ---------------------------------------------------------------------------------------
# Verdict — was this calibration any good?
# ---------------------------------------------------------------------------------------

# Defaults, not universal truths: ChArUco/AprilGrid corner detection is itself good to only
# ~0.1-0.3 px (docs/learn/robust_losses_and_evaluation.md), so a converged median well under
# 1 px is the generic sub-pixel bar; p95 catches a fit that is good on average but has a
# systematic tail (bad frames, a wrong per-camera model). Override with --pass-px/--warn-px
# for a dataset with a known, different bar (e.g. this repo's MC-Calib ChArUco set: camera_0
# reference median 0.481 px, mean 0.593 px — see CLAUDE.md).
DEFAULT_PASS_PX = 1.0
DEFAULT_WARN_PX = 3.0


def verdict(overall: ErrorStats, pass_px: float = DEFAULT_PASS_PX,
           warn_px: float = DEFAULT_WARN_PX) -> Tuple[str, str]:
    """Return ``(level, message)`` with ``level`` in ``{"PASS", "WARN", "FAIL"}``."""
    if overall.n == 0 or not np.isfinite(overall.median):
        return "FAIL", "no reprojection observations were produced"
    if overall.median <= pass_px and overall.p95 <= 3 * pass_px:
        return "PASS", (f"median {overall.median:.3f}px, p95 {overall.p95:.3f}px "
                        f"<= {pass_px:.2f}/{3 * pass_px:.2f}px")
    if overall.median <= warn_px and overall.p95 <= 3 * warn_px:
        return "WARN", (f"median {overall.median:.3f}px is above the {pass_px:.2f}px bar "
                        f"but under {warn_px:.2f}px — check per-camera table below")
    if overall.median <= warn_px:
        # A small median does not validate a fit whose tail is large: a redescending kernel can
        # fit the image centre and leave the periphery tens of pixels off (lens-model misfit or
        # bad frames), so the same 3x median-to-p95 ratio as the PASS bar applies here.
        return "FAIL", (f"p95 {overall.p95:.3f}px exceeds {3 * warn_px:.2f}px although the median "
                        f"is {overall.median:.3f}px — a systematic tail (bad frames or a lens model "
                        "that does not fit the image periphery); check per-camera table below")
    return "FAIL", (f"median {overall.median:.3f}px exceeds the {warn_px:.2f}px bar — "
                    "likely a wrong model, bad init, or outlier-contaminated detections")


# ---------------------------------------------------------------------------------------
# Terminal rendering
# ---------------------------------------------------------------------------------------

_COLOR = {"PASS": "32", "WARN": "33", "FAIL": "31"}


def _c(code: str, s: str, *, enabled: bool) -> str:
    return f"\x1b[{code}m{s}\x1b[0m" if enabled else s


def render_report(models: Dict[int, str], per_cam: Dict[int, ErrorStats], overall: ErrorStats,
                  level: str, message: str, *, color: Optional[bool] = None) -> str:
    """Render the final per-camera stats table + verdict as plain text (ANSI-colored on a
    TTY unless ``color`` overrides)."""
    if color is None:
        color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    lines: List[str] = []
    # ``rms``/``max`` are the raw all-corner numbers (a gross mis-detection inflates them even
    # on a correct, robustly-fit calibration); ``inl_rms`` is the robust RMS over non-blunder
    # corners — the honest accuracy of the fit. Both shown so nothing is hidden and nothing is
    # dropped (the blunders are down-weighted, not removed).
    header = (f"{'cam':>4}  {'model':13s} {'n':>6} {'mean':>7} {'median':>7} "
             f"{'p95':>7} {'max':>7} {'rms':>7} {'inl_rms':>8} {'inlier%':>8}")
    lines.append(header)
    lines.append("-" * len(header))
    for c in sorted(per_cam):
        s = per_cam[c]
        lines.append(
            f"{c:>4}  {models.get(c, '?'):13s} {s.n:>6d} {s.mean:>7.3f} {s.median:>7.3f} "
            f"{s.p95:>7.3f} {s.max:>7.3f} {s.rms:>7.3f} {s.inlier_rms:>8.3f} "
            f"{100 * s.inlier_frac:>7.2f}%")
    lines.append("-" * len(header))
    lines.append(
        f"{'all':>4}  {'':13s} {overall.n:>6d} {overall.mean:>7.3f} {overall.median:>7.3f} "
        f"{overall.p95:>7.3f} {overall.max:>7.3f} {overall.rms:>7.3f} "
        f"{overall.inlier_rms:>8.3f} {100 * overall.inlier_frac:>7.2f}%")
    lines.append("")
    # A large residual does not identify its cause. A correct detection attached
    # to a bad frame pose can be suppressed by a redescending loss as well.
    gross = {c: per_cam[c].n_gross for c in sorted(per_cam) if per_cam[c].n_gross}
    if gross:
        detail = ", ".join(f"cam {c}: {n}" for c, n in gross.items())
        lines.append(
            f"note: {overall.n_gross} corner(s) reproject > {GROSS_PX:.0f}px ({detail}) — "
            "possible bad frame poses, model error, or mis-detections.")
        lines.append(
            "      these corners may be DOWN-WEIGHTED by robust losses. Inspect frame support and "
            "raw RMS as well as median / inl_rms before accepting the calibration.")
        lines.append("")
    badge = _c(_COLOR.get(level, "0"), f" {level} ", enabled=color)
    lines.append(f"training-fit verdict:{badge} {message}")
    return "\n".join(lines)


def render_audit(audit: Dict, *, color: Optional[bool] = None,
                 names: Optional[Dict] = None) -> str:
    """Render an observability audit (:func:`ds_msp.rig.audit.audit_rig`) as terminal text.

    One quiet line when the capture is well-constrained; a named, actionable finding list
    when it is not. Reprojection error and this audit answer different questions: the error
    says how well the model fits the corners it saw, the audit says which parameter
    combinations those corners never constrained at all — a capture can score sub-pixel RMS
    while a focal/distortion combination is free to drift (the silent-confident-wrong class).
    """
    if color is None:
        color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    lines: List[str] = []
    ok = audit["n_weak"] == 0 and audit["gauge_ok"]
    badge = _c("32", " OK ", enabled=color) if ok else _c("33", " WARN ", enabled=color)
    soft = f", {audit['n_soft']} soft" if audit.get("n_soft") else ""
    cond = audit["cond"]
    cond_s = f"{cond:.1e}" if isinstance(cond, (int, float)) and math.isfinite(cond) else "inf"
    lines.append(f"observability:{badge} cond(H_hat)={cond_s}"
                 f"  weak={audit['n_weak']}{soft}")
    for f in audit["findings"]:
        lines.append(f"  - {f['message']}")
    weak_cov = []
    for c, cov in sorted(audit.get("coverage", {}).items()):
        notes = []
        if cov["periphery_frac"] < 0.02:
            notes.append(f"periphery {100 * cov['periphery_frac']:.0f}%")
        if cov["tilt_range_deg"] < 15.0:
            notes.append(f"tilt range {cov['tilt_range_deg']:.0f} deg")
        if notes and not ok:
            weak_cov.append(f"camera {_camera_column({'camera_names': names})[0](c)}: "
                            + ", ".join(notes))
    if weak_cov:
        lines.append("  coverage: " + " ; ".join(weak_cov))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Full-deliverable report: ONE data dict -> terminal text AND persisted .txt/.json.
# The terminal print and the saved files render from the same `data` through the same
# renderer (only the ANSI-color flag differs), so their content cannot drift apart.
# ---------------------------------------------------------------------------------------

def _jsonify(x):
    """Recursively convert to JSON-safe types: numpy scalars/arrays -> python, tuples ->
    lists, dict keys -> str, non-finite floats -> None (strict-JSON friendly)."""
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonify(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return f if math.isfinite(f) else None
    return x


def _intrinsics_data(rig: RigState, covariance: Optional[Dict]) -> List[Dict]:
    """Per-camera calibrated intrinsics; each parameter carries its 1-sigma std when a
    frame-clustered covariance report (``bundle.parameter_covariance``) is provided."""
    clustered = (covariance or {}).get("clustered", {})
    out = []
    for c in sorted(rig.cameras):
        cam = rig.cameras[c]
        std = clustered.get(c, {}).get("intrinsic_std")
        params = []
        for i, (name, val) in enumerate(zip(cam.param_names, cam.params)):
            sig = float(std[i]) if std is not None else None
            params.append({"name": str(name), "value": float(val), "sigma": sig})
        w, h = rig.img_size.get(c, (0, 0))
        out.append({"cam_id": c, "model": getattr(cam, "name", "?"),
                    "width": int(w), "height": int(h), "params": params})
    return out


def _extrinsics_data(rig: RigState, covariance: Optional[Dict]) -> List[Dict]:
    """Per-camera extrinsics relative to the reference camera: full ``T_c_ref`` (reference ->
    camera) and ``T_ref_c`` (camera -> reference, the pose written to
    ``calibrated_cameras_data.yml``), camera center in the ref frame, baseline, and the rotation
    angle/axis of ``T_ref_c`` (``so3_log``, manifold-correct; the same convention as the centre),
    and — when a covariance report is provided — 1-sigma rotation/translation summaries
    (RSS over the three tangent axes; per-axis values are in the JSON)."""
    ref = rig.ref_cam_id
    clustered = (covariance or {}).get("clustered", {})
    T_ref_inv = np.linalg.inv(rig.T_c_g[ref])
    out = []
    for c in sorted(rig.T_c_g):
        T = rig.T_c_g[c] @ T_ref_inv
        R, t = T[:3, :3], T[:3, 3]
        w = so3_log(R.T)                 # camera -> reference, like center and the YAML pose
        ang = float(np.degrees(np.linalg.norm(w)))
        axis = (w / np.linalg.norm(w)).tolist() if np.linalg.norm(w) > 1e-12 else [0.0, 0.0, 0.0]
        center = (-R.T @ t)
        std = clustered.get(c, {}).get("extrinsic_std")
        entry = {"cam_id": c, "is_ref": bool(c == ref), "T_c_ref": T.tolist(),
                "T_ref_c": np.linalg.inv(T).tolist(),
                "pose_convention": "camera -> reference (orientation and centre of the camera "
                                   "in the reference camera frame)",
                "center_in_ref": center.tolist(), "baseline": float(np.linalg.norm(center)),
                "rot_deg": ang, "rot_axis": axis,
                "rot_sigma_deg_rss": None, "trans_sigma_rss": None,
                "rot_sigma_deg_axes": None, "trans_sigma_axes": None}
        if std is not None:
            std = np.asarray(std, float)
            entry["rot_sigma_deg_rss"] = float(np.degrees(np.linalg.norm(std[:3])))
            entry["trans_sigma_rss"] = float(np.linalg.norm(std[3:]))
            entry["rot_sigma_deg_axes"] = np.degrees(std[:3]).tolist()
            entry["trans_sigma_axes"] = std[3:].tolist()
        out.append(entry)
    return out


def render_lens(lens: Optional[Dict], crossval: Optional[Dict], *,
                color: Optional[bool] = None) -> List[str]:
    """Terminal lines for the per-camera lens checks (:mod:`ds_msp.rig.lens_check`)."""
    if color is None:
        color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    lines: List[str] = []
    if lens is None:
        lines.append("lens: not run (lens_gate: off, or intrinsics fixed)")
    else:
        ok = not lens["failed"]
        badge = _c("32", " OK ", enabled=color) if ok else _c("33", " WARN ", enabled=color)
        lines.append(f"lens:{badge} 1-sigma projection error per camera (limit "
                     f"{lens['limit_px']:.2f} px on the widened median)")
        for c, v in sorted(lens["cameras"].items(), key=lambda kv: int(kv[0])):
            flag = "" if v["ok"] else "  <-- " + ", ".join(v["reasons"])
            lines.append(f"  cam{c}: {v['frames']:>4} frames  median {_fmt(v['sigma_median_px'])}"
                         f"  widened {_fmt(v['sigma_median_widened_px'])}  p95 "
                         f"{_fmt(v['sigma_p95_px'])} px"
                         + (f"  at bound: {', '.join(v['params_at_bound'])}"
                            if v["params_at_bound"] else "") + flag)
    if crossval is None:
        lines.append("lens cross-validation: not run (crossval_gate: off, or intrinsics fixed)")
    elif not crossval.get("applicable"):
        lines.append(f"lens cross-validation: not applicable ({crossval.get('reason')})")
    else:
        ok = not crossval["failed"]
        badge = _c("32", " OK ", enabled=color) if ok else _c("33", " WARN ", enabled=color)
        lines.append(f"lens cross-validation:{badge} alternate frame blocks; estimated lens error = "
                     f"half the median difference over the cells both halves observed (limit "
                     f"{crossval['limit_px']:.2f} px)")
        for c, v in sorted(crossval["cameras"].items(), key=lambda kv: int(kv[0])):
            if not v.get("applicable"):
                lines.append(f"  cam{c}: not applicable ({v['frames_halves'][0]}/"
                             f"{v['frames_halves'][1]} frames per half)")
                continue
            flag = "" if v["ok"] else "  <-- exceeds limit"
            lines.append(f"  cam{c}: estimate {_fmt(v['error_estimate_px'])} px  (halves differ "
                         f"{_fmt(v['diff_median_observed_px'])}, noise predicts "
                         f"{_fmt(v.get('expected_from_noise_px'))})" + flag)
    return lines


def full_report_data(rig: RigState, scn, models: Dict[int, str],
                     per_cam: Dict[int, ErrorStats], overall: ErrorStats,
                     level: str, message: str, *, metrics: Optional[Dict] = None,
                     audit: Optional[Dict] = None, certificate: Optional[Dict] = None,
                     lens: Optional[Dict] = None, crossval: Optional[Dict] = None,
                     covariance: Optional[Dict] = None,
                     provenance: Optional[Dict] = None,
                     output_files: Optional[Dict] = None,
                     detector: Optional[Dict] = None,
                     decision: Optional[Dict] = None,
                     validation: Optional[Dict] = None,
                     lens_consistency: Optional[Dict] = None,
                     fixed_intrinsics: Optional[List[int]] = None) -> Dict:
    """Assemble the complete, JSON-safe calibration deliverable: capture summary, fit verdict,
    per-camera error distributions, calibrated intrinsics/extrinsics (with 1-sigma
    uncertainties when ``covariance`` is given), checks (audit + certificate),
    reference comparisons, the detector settings (``detector``, e.g. ``{"charuco_detector": "refined"}``),
    and the list of written output files. This dict is the single
    source both the terminal report and the persisted ``.txt``/``.json`` render from.
    ``fixed_intrinsics`` (camera ids) is recorded only when some, not all, lenses were held."""
    obs = [o for o in getattr(scn, "object_obs", []) if o.cam_id in rig.cameras]
    cov_meta = None
    if covariance is not None:
        cov_meta = {"estimator": "frame-clustered M-estimator sandwich",
                    "n_clusters": covariance.get("n_clusters"),
                    "kernel": covariance.get("kernel"), "scale": covariance.get("scale")}
    names = getattr(scn, "camera_names", None) or {}
    frames = getattr(scn, "frame_names", None) or {}
    data = _jsonify({
        "report": "DS-MSP rig calibration",
        "scenario": getattr(scn, "name", ""),
        "camera_names": names_record(names) if names else None,
        "frame_names": names_record(frames) if frames else None,
        "decision": decision,
        "validation": validation,
        "lens_consistency": lens_consistency,
        # ``verdict`` is retained for one compatibility cycle. It is a training-reprojection
        # fit verdict, never an independent claim about intrinsic/extrinsic accuracy.
        "fit": {"level": level, "message": message,
                "basis": "training reprojection error distribution"},
        "verdict": {"level": level, "message": message,
                    "deprecated_alias_for": "fit"},
        "capture": {"n_cameras": len(rig.cameras), "ref_cam_id": rig.ref_cam_id,
                    "n_objects": len(rig.objects), "n_frames": len(rig.object_poses),
                    "n_observations": len(obs),
                    "n_corners": int(sum(len(o.point_rows) for o in obs))},
        "models": {c: models.get(c, "?") for c in sorted(rig.cameras)},
        "per_camera_errors_px": {c: per_cam[c].to_dict() for c in sorted(per_cam)},
        "overall_errors_px": overall.to_dict(),
        "gross_outlier_px": GROSS_PX,
        "intrinsics": _intrinsics_data(rig, covariance),
        "extrinsics": _extrinsics_data(rig, covariance),
        "covariance": cov_meta,
        "metrics": metrics,
        "audit": audit,
        "lens": lens,
        "crossval": crossval,
        "certificate": certificate,
        "provenance": provenance,
        "detector": detector,
        "output_files": output_files or {},
    })
    if fixed_intrinsics:
        data["fixed_intrinsics"] = sorted(int(c) for c in fixed_intrinsics)
    # texts are written in camera numbers; the deliverable names cameras as the user does
    return label_tree(data, names, frames) if (names or frames) else data


def _fmt(v: Optional[float], nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{v:.{nd}f}"


def _pct(v: Optional[float]) -> str:
    return _fmt(100 * v, 2) if v is not None else "--"


def _sig(v: Optional[float], digits: int = 6) -> str:
    """Precision-preserving compact formatter for physical accuracy quantities."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{v:.{digits}g}"


def _fmt_pm(value: Optional[float], sigma: Optional[float]) -> str:
    s = f"{value:.6g}" if value is not None else "--"
    return f"{s} ± {sigma:.2g}" if sigma is not None else s


def _render_certificate_lines(cert: Dict, *, color: bool) -> List[str]:
    """Terminal/text rendering of the rotation-backbone optimality certificate."""
    if cert.get("certified") is None:
        return [f"certificate: skipped — {cert['message']}"]
    if cert["certified"] and cert.get("ba_consistent"):
        tag, code = "CERTIFIED", "32"
    elif cert["certified"]:
        tag, code = "WRONG-BASIN WARNING", "31"
    else:
        tag, code = "NOT CERTIFIED (inconclusive)", "33"
    n_out = cert.get("n_outlier_edges") or 0
    out = f", {n_out} outlier meas." if n_out else ""
    eta_s = f"{cert['eta']:.2e}" if cert.get("eta") is not None else "--"
    lines = [f"certificate: {_c(code, tag, enabled=color)}  eta={eta_s}  "
             f"d_cam={_fmt(cert.get('d_cam_deg'))} deg  d_frame={_fmt(cert.get('d_frame_deg'))} deg"
             f"  ({cert['n_edges']} measurements{out}, {cert['n_components']} component(s))"]
    for e in (cert.get("outlier_edges") or []):
        cam_id, key, deg = e[0], e[1], e[2]
        lines.append(f"  outlier measurement: cam {cam_id} frame {key}  {deg:.1f} deg off")
    lines.append(f"  {cert['message']}")
    return lines


def _camera_column(data: Dict):
    """``(name_of, width)``: a camera's name (its number when the report has no names) and the
    width of a table column that fits every name."""
    names = {str(k): str(v) for k, v in (data.get("camera_names") or {}).items()}

    def name_of(c) -> str:
        return names.get(str(c), str(c))

    return name_of, max([4, *(len(v) for v in names.values())])


def render_full_report(data: Dict, *, color: Optional[bool] = None) -> str:
    """Render the full calibration deliverable (:func:`full_report_data`) as text. The
    persisted ``calibration_report.txt`` uses ``color=False``; the terminal uses auto/ANSI —
    same data, same renderer, identical content."""
    if color is None:
        color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    L: List[str] = []
    N, w = _camera_column(data)
    title = "DS-MSP rig calibration report"
    scen = data.get("scenario") or ""
    L.append("=" * 78)
    L.append(f"{title}{('  --  ' + scen) if scen else ''}")
    L.append("=" * 78)
    if data.get("decision"):
        L.extend(render_decision(data["decision"], data.get("per_camera_errors_px") or {},
                                 color=color, names=data.get("camera_names")))
    cap = data["capture"]
    L.append(f"cameras: {cap['n_cameras']} (reference camera {N(cap['ref_cam_id'])})   "
             f"objects: {cap['n_objects']}   frames: {cap['n_frames']}   "
             f"observations: {cap['n_observations']}   corners: {cap['n_corners']}")
    L.append("")

    # --- reprojection error distribution + verdict -------------------------------------
    L.append("-- reprojection error (px) --")
    header = (f"{'cam':>{w}}  {'model':13s} {'n':>6} {'mean':>7} {'median':>7} "
              f"{'p95':>7} {'max':>7} {'rms':>7} {'inl_rms':>8} {'inlier%':>8}")
    L.append(header)
    L.append("-" * len(header))
    per_cam = data["per_camera_errors_px"]
    models = data["models"]
    for c in sorted(per_cam, key=lambda k: int(k)):
        s = per_cam[c]
        L.append(f"{N(c):>{w}}  {models.get(c, '?'):13s} {s['n']:>6d} {_fmt(s['mean']):>7} "
                 f"{_fmt(s['median']):>7} {_fmt(s['p95']):>7} {_fmt(s['max']):>7} "
                 f"{_fmt(s['rms']):>7} {_fmt(s['inlier_rms']):>8} "
                 f"{_pct(s['inlier_frac']):>7}%")
    L.append("-" * len(header))
    o = data["overall_errors_px"]
    L.append(f"{'all':>4}  {'':13s} {o['n']:>6d} {_fmt(o['mean']):>7} {_fmt(o['median']):>7} "
             f"{_fmt(o['p95']):>7} {_fmt(o['max']):>7} {_fmt(o['rms']):>7} "
             f"{_fmt(o['inlier_rms']):>8} {_pct(o['inlier_frac']):>7}%")
    gross = {c: per_cam[c]["n_gross"] for c in sorted(per_cam, key=lambda k: int(k))
             if per_cam[c]["n_gross"]}
    if gross:
        detail = ", ".join(f"camera {N(c)}: {n}" for c, n in gross.items())
        gp = data.get("gross_outlier_px", GROSS_PX)
        L.append(f"note: {o['n_gross']} corner(s) reproject > {gp:.0f}px ({detail}) — possible "
                 "bad frame poses, model error, or mis-detections. These corners may be "
                 "DOWN-WEIGHTED by robust losses; inspect frame support and raw RMS as well as "
                 "median / inl_rms before accepting the calibration.")
    v = data.get("fit") or data.get("verdict", {"level": "FAIL", "message": "missing fit"})
    badge = _c(_COLOR.get(v["level"], "0"), f" {v['level']} ", enabled=color)
    L.append(f"reprojection fit (training data only):{badge} {v['message']}")
    L.append("")

    # --- calibrated intrinsics ---------------------------------------------------------
    have_sigma = any(p["sigma"] is not None for e in data["intrinsics"] for p in e["params"])
    L.append("-- calibrated intrinsics" + (" (value ± 1σ) --" if have_sigma else " --"))
    for e in data["intrinsics"]:
        L.append(f"camera {N(e['cam_id'])}  {e['model']}  {e['width']}x{e['height']}")
        parts = [f"{p['name']}={_fmt_pm(p['value'], p['sigma'])}" for p in e["params"]]
        # wrap at ~4 params per line to stay readable for long fisheye parameter lists
        for i in range(0, len(parts), 4):
            L.append("    " + "   ".join(parts[i:i + 4]))
    held = data.get("fixed_intrinsics")
    if held:
        L.append(f"  (held fixed at the supplied values: camera{'s' if len(held) > 1 else ''} "
                 f"{', '.join(N(c) for c in held)}; the other lenses were estimated)")
    cov = data.get("covariance")
    if cov and have_sigma:
        L.append(f"  (uncertainty: 1σ from the {cov['estimator']} covariance, "
                 f"{cov['n_clusters']} frame clusters, kernel={cov['kernel']})")
    elif cov:
        L.append("  (intrinsics were held fixed during the solve (fix_intrinsic) — no "
                 "intrinsic uncertainty to report; extrinsic 1σ below)")
    else:
        L.append("  (parameter uncertainties available with report_covariance: true)")
    L.append("")

    # --- extrinsics vs reference -------------------------------------------------------
    L.append(f"-- extrinsics (camera pose relative to reference camera "
             f"{N(cap['ref_cam_id'])}; length in dataset units) --")
    eh = (f"{'cam':>{w}} {'baseline':>9} {'center x':>10} {'y':>10} {'z':>10} "
          f"{'rot(deg)':>9}  axis")
    L.append(eh)
    L.append("-" * len(eh))
    for e in data["extrinsics"]:
        cx, cy, cz = e["center_in_ref"]
        ax = "  [{:+.2f} {:+.2f} {:+.2f}]".format(*e["rot_axis"]) if not e["is_ref"] else "  (reference)"
        L.append(f"{N(e['cam_id']):>{w}} {_fmt(e['baseline'], 4):>9} {_fmt(cx, 4):>10} "
                 f"{_fmt(cy, 4):>10} {_fmt(cz, 4):>10} {_fmt(e['rot_deg'], 3):>9}{ax}")
        if e["rot_sigma_deg_rss"] is not None:
            L.append(f"{'':>4} ± 1σ: rotation {e['rot_sigma_deg_rss']:.3g} deg, "
                     f"translation {e['trans_sigma_rss']:.3g} (RSS over axes)")
    L.append("")

    # --- trust layer -------------------------------------------------------------------
    L.append("-- checks: observability and optimality --")
    if data.get("audit"):
        L.append(render_audit(data["audit"], color=color, names=data.get("camera_names")))
    else:
        L.append("observability: not run (audit_gate: off)")
    # these blocks are written in camera numbers from the numeric records: name them once
    numbered = as_map(data.get("camera_names"))
    frames = as_map(data.get("frame_names"))
    L.extend(label_text(x, numbered, frames)
             for x in render_lens(data.get("lens"), data.get("crossval"), color=color))
    if data.get("certificate"):
        L.extend(label_text(x, numbered, frames)
                 for x in _render_certificate_lines(data["certificate"], color=color))
    else:
        L.append("certificate: not run (enable with certify: true — proves the rotation "
                 "backbone is the global optimum of its measurement graph)")
    L.append("")

    # --- reference comparisons ---------------------------------------------------------
    m = data.get("metrics") or {}
    ref_lines = []
    accuracy = m.get("accuracy") or {}
    for key, label in (("ground_truth", "independent ground truth"),
                       ("mccalib_reference", "MC-Calib reference")):
        comparison = accuracy.get(key) or {}
        if not comparison:
            continue
        status = comparison.get("status")
        if status == "NOT_EVALUATED":
            ref_lines.append(f"{label}: NOT_EVALUATED — "
                             f"{comparison.get('reason', 'reference unavailable')}")
            continue
        ref_lines.append(f"{label}: {status}")
        summary = comparison.get("summary") or {}
        unit = comparison.get("length_unit", "scene_unit")
        ref_lines.append(
            f"  evaluated-pair maxima: rotation={_sig(summary.get('rotation_error_deg_max'))} deg, "
            f"camera-center={_sig(summary.get('camera_center_error_max'))} {unit}, "
            f"translation={_sig(summary.get('relative_translation_error_max'))} {unit}, "
            f"translation-direction={_sig(summary.get('translation_direction_error_deg_max'))} deg")
        ref_lines.append(
            f"  auxiliary baseline-length error: "
            f"{_sig(summary.get('baseline_length_error_pct_max'))}%")
        task = summary.get("task_space") or {}
        if task.get("status") == "EVALUATED":
            ref_lines.append(
                f"  exact ROI displacement ({unit}): p50={_sig(task.get('p50'))}, "
                f"p95={_sig(task.get('p95'))}, max={_sig(task.get('max'))}; "
                f"worst pair={task.get('worst_pair') or '--'} "
                f"(p95={_sig(task.get('worst_pair_p95'))})")
            checks = comparison.get("limit_checks") or {}
            if checks.get("status") == "EVALUATED":
                ref_lines.append(f"  declared profile limits: "
                                 f"{'PASS' if checks.get('all_pass') else 'FAIL'}")
        else:
            ref_lines.append("  exact ROI displacement: NOT_EVALUATED "
                             "(supply an accuracy profile)")
        for pair in comparison.get("pairs") or []:
            ref_lines.append(
                f"  pair {pair['pair_id']}: rot={_sig(pair.get('rotation_error_deg'))} deg, "
                f"center={_sig(pair.get('camera_center_error'))} {unit}, "
                f"translation={_sig(pair.get('relative_translation_error'))} {unit} "
                f"({_sig(pair.get('relative_translation_error_pct'))}%), "
                f"direction={_sig(pair.get('translation_direction_error_deg'))} deg, "
                f"baseline(aux)={_sig(pair.get('baseline_length_error_pct'))}%")
    if m.get("worst_baseline_pct_vs_gt") is not None:
        ref_lines.append(f"deprecated baseline-only field vs GroundTruth: "
                         f"{m['worst_baseline_pct_vs_gt']:.3f}%")
    if m.get("worst_baseline_pct_vs_mccalib") is not None:
        ref_lines.append(f"deprecated baseline-only field vs MC-Calib: "
                         f"{m['worst_baseline_pct_vs_mccalib']:.3f}%")
    if ref_lines:
        L.append("-- reference comparison --")
        L.extend(ref_lines)
        L.append("")

    # --- reproducibility ---------------------------------------------------------------
    provenance = data.get("provenance")
    if provenance:
        L.append("-- reproducibility --")
        L.append(f"run id: {provenance.get('run_id', '--')}")
        commit = provenance.get("git_commit")
        if commit:
            dirty = " (dirty worktree)" if provenance.get("git_dirty") else ""
            L.append(f"source: {commit}{dirty}")
        env_match = provenance.get("reference_environment_match")
        env_tag = "MATCH" if env_match else ("DIFFERENT" if env_match is False else "UNKNOWN")
        L.append(f"reference environment: {env_tag}  "
                 f"({provenance.get('reference_environment') or '--'})")
        if provenance.get("observations_sha256"):
            L.append(f"observation digest: {provenance['observations_sha256']}")
        L.append("")

    # --- outputs -----------------------------------------------------------------------
    files = data.get("output_files") or {}
    if files:
        L.append("-- output files --")
        for k in sorted(files):
            L.append(f"  {k}: {files[k]}")
    return "\n".join(L)


_DECISION_COLOR = {"PROCEED": "32", "PROCEED_WITH_CAUTION": "33", "DO_NOT_USE": "31"}
_DECISION_TEXT = {"PROCEED": "PROCEED", "PROCEED_WITH_CAUTION": "PROCEED WITH CAUTION",
                  "DO_NOT_USE": "DO NOT USE"}


def render_decision(decision: Dict, per_cam: Dict, *, color: bool = False,
                    names: Optional[Dict] = None) -> List[str]:
    """The decision block that opens the report: one verdict line, the numbered list of what to
    fix (blocking first), and a compact per-camera status table."""
    d = decision["decision"]
    L = [_c(_DECISION_COLOR[d], f"DECISION: {_DECISION_TEXT[d]}", enabled=color)
         + f"   (exit code {decision['exit_code']})",
         f"  {decision['headline']}", ""]
    todo = [r for r in decision["reasons"] if r["level"] in ("block", "caution")]
    if todo:
        L.append("-- what to fix --")
        for i, r in enumerate(todo, 1):
            tag = "MUST FIX" if r["level"] == "block" else "check"
            L.append(f"{i:>2}. [{tag}] {r['what']}")
            L.append(f"      -> {r['fix']}")
        L.append("")
    notes = [r for r in decision["reasons"] if r["level"] == "info"]
    if notes:
        L.append("-- notes --")
        for r in notes:
            L.append(f"  - {r['what']}  ({r['fix']})")
        L.append("")
    cams = decision.get("cameras") or {}
    if cams:
        N, w = _camera_column({"camera_names": names})
        L.append(f"{'cam':>{w}} {'status':8} {'median px':>9} {'p95 px':>7} {'>5px':>6}")
        for c in sorted(cams, key=int):
            s = per_cam.get(c) or per_cam.get(int(c)) or {}
            L.append(f"{N(c):>{w}} {cams[c]:8} {_fmt(s.get('median')):>9} {_fmt(s.get('p95')):>7} "
                     f"{s.get('n_gross', 0):>6}")
        L.append("")
    return L


def write_report_files(save_dir: str, data: Dict, *, refused: bool = False) -> Dict[str, str]:
    """Persist the deliverable next to the calibration output: the terminal report verbatim
    (minus ANSI color) as ``calibration_report.txt`` and the full machine-readable data as
    ``calibration_report.json``. Returns ``{"report_txt": path, "report_json": path}``."""
    os.makedirs(save_dir, exist_ok=True)
    # a refused run never overwrites the report of a previously accepted calibration
    stem = "calibration_refused_report" if refused else "calibration_report"
    txt_path = os.path.join(save_dir, f"{stem}.txt")
    json_path = os.path.join(save_dir, f"{stem}.json")
    with open(txt_path, "w") as f:
        f.write(render_full_report(data, color=False) + "\n")
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    return {"report_txt": txt_path, "report_json": json_path}


def print_report(models: Dict[int, str], per_cam: Dict[int, ErrorStats], overall: ErrorStats,
                 level: str, message: str) -> None:
    """Print the per-camera stats table + verdict to stdout.

    Parameters
    ----------
    models : dict of int to str
        Camera id -> model name, for the table's "model" column.
    per_cam : dict of int to ErrorStats
        Per-camera reprojection error distribution.
    overall : ErrorStats
        Rig-wide reprojection error distribution.
    level : str
        Verdict level, e.g. ``"PASS"``, ``"WARN"``, ``"FAIL"``.
    message : str
        Human-readable verdict explanation.
    """
    print(render_report(models, per_cam, overall, level, message))


# ---------------------------------------------------------------------------------------
# Self-contained interactive HTML "digital twin" report
# ---------------------------------------------------------------------------------------

def _camera_payload(rig: RigState, c: int, stats: ErrorStats) -> Dict:
    cam = rig.cameras[c]
    K = cam.K
    w, h = rig.img_size.get(c, (0, 0))
    return {
        "id": c,
        "model": getattr(cam, "name", "?"),
        "w": int(w), "h": int(h),
        "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
        "T_c_g": rig.T_c_g[c].tolist(),
        "stats": stats.to_dict(),
    }


def _frame_payload(rig: RigState, object_obs, max_frames: int) -> List[Dict]:
    """One entry per (object, frame) actually solved: the board's 3D points in the rig's
    world frame plus, per point, the worst reprojection error among the cameras that saw it
    this frame — a real capture-session animation, not a synthetic one."""
    by_key: Dict[Tuple[int, int], Dict[int, float]] = {}
    for o in object_obs:
        if o.cam_id not in rig.cameras:
            continue
        key = (o.object_id, o.frame_id)
        if key not in rig.object_poses:
            continue
        Xo = rig.objects[o.object_id].pts_3d[o.point_rows]
        Xg = (rig.object_poses[key][:3, :3] @ Xo.T).T + rig.object_poses[key][:3, 3]
        Xc = (rig.T_c_g[o.cam_id][:3, :3] @ Xg.T).T + rig.T_c_g[o.cam_id][:3, 3]
        uv, valid = rig.cameras[o.cam_id].project(Xc)
        err = np.full(len(o.point_rows), np.nan)
        err[valid] = np.linalg.norm(uv[valid] - o.pts_2d[valid], axis=1)
        errs_by_row = by_key.setdefault(key, {})
        for row, e in zip(o.point_rows.tolist(), err.tolist()):
            if np.isnan(e):
                continue
            errs_by_row[row] = max(errs_by_row.get(row, 0.0), e)

    frames = []
    keys = sorted(by_key)
    if len(keys) > max_frames:                     # keep the report file small
        step = len(keys) / max_frames
        keys = [keys[int(i * step)] for i in range(max_frames)]
    for key in keys:
        object_id, frame_id = key
        T_g_o = rig.object_poses[key]
        obj = rig.objects[object_id]
        Xg = (T_g_o[:3, :3] @ obj.pts_3d.T).T + T_g_o[:3, 3]
        errs_by_row = by_key[key]
        pts = [[float(x), float(y), float(z), errs_by_row.get(row, None)]
              for row, (x, y, z) in enumerate(Xg.tolist())]
        frames.append({"object_id": object_id, "frame_id": frame_id, "points": pts})
    return frames


def build_report_data(rig: RigState, scn, models: Dict[int, str],
                      per_cam: Dict[int, ErrorStats], overall: ErrorStats,
                      level: str, message: str, *, max_frames: int = 60,
                      metrics: Optional[Dict] = None) -> Dict:
    """Assemble the JSON payload embedded in the HTML report — everything the browser-side
    viewer needs, no server, no network fetch."""
    return {
        "scenario": getattr(scn, "name", ""),
        "generated_utc": None,           # stamped by the caller if desired (no wall-clock here)
        "ref_cam_id": rig.ref_cam_id,
        "cameras": [{**_camera_payload(rig, c, per_cam[c]),
                     "name": (getattr(scn, "camera_names", None) or {}).get(c, str(c))}
                    for c in sorted(rig.cameras) if c in per_cam],
        "overall": overall.to_dict(),
        "fit": {"level": level, "message": message,
                "basis": "training reprojection error distribution"},
        "verdict": {"level": level, "message": message,
                    "deprecated_alias_for": "fit"},
        "accuracy": (metrics or {}).get("accuracy"),
        "frames": _frame_payload(rig, scn.object_obs, max_frames),
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DS-MSP calibration report -- __SCENARIO__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.4 -apple-system, "Segoe UI", Roboto, sans-serif;
         background: #0b0d12; color: #e6e8ee; }
  header { padding: 10px 16px; border-bottom: 1px solid #232733; display: flex;
           align-items: center; gap: 14px; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; color: #9fb4ff; }
  .badge { padding: 2px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; }
  .PASS { background: #103d24; color: #4ade80; }
  .WARN { background: #3d3410; color: #facc15; }
  .FAIL { background: #3d1414; color: #f87171; }
  #wrap { display: flex; height: calc(100vh - 46px); }
  #view { flex: 1; position: relative; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #side { width: 360px; overflow-y: auto; border-left: 1px solid #232733; padding: 12px; }
  table { border-collapse: collapse; width: 100%; font-size: 12px; margin-bottom: 14px; }
  th, td { padding: 3px 6px; text-align: right; border-bottom: 1px solid #1b1e27; }
  th:first-child, td:first-child { text-align: left; }
  th { color: #8890a4; font-weight: 600; }
  .hint { color: #8890a4; font-size: 12px; margin: 6px 0 14px; }
  #hud { position: absolute; left: 10px; bottom: 10px; background: rgba(10,12,18,.7);
         padding: 6px 10px; border-radius: 6px; font-size: 12px; color: #b7bccb; }
  #hud button { background: #1b2030; color: #dde2ee; border: 1px solid #2a3040;
                border-radius: 4px; padding: 2px 8px; margin-right: 6px; cursor: pointer; }
  #legend { position: absolute; right: 10px; top: 10px; background: rgba(10,12,18,.7);
            padding: 6px 10px; border-radius: 6px; font-size: 11px; color: #b7bccb; }
  #legend .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
                margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<header>
  <h1>DS-MSP calibration report</h1>
  <span>__SCENARIO__</span>
  <span>training fit:</span>
  <span class="badge __LEVEL__">__LEVEL__</span>
  <span>__MESSAGE__</span>
</header>
<div id="wrap">
  <div id="view">
    <canvas id="cv"></canvas>
    <div id="hud">
      <button id="play">pause</button>
      frame <span id="fidx">0</span>/<span id="fn">0</span>
      &nbsp;|&nbsp; drag to orbit, wheel to zoom
    </div>
    <div id="legend">
      reprojection error (px)<br>
      <span class="sw" style="background:#4ade80"></span>&lt;0.5
      <span class="sw" style="background:#facc15"></span>~1.5
      <span class="sw" style="background:#f87171"></span>&gt;3
      <span class="sw" style="background:#4b5164"></span>not seen
    </div>
  </div>
  <div id="side">
    <h3 style="margin-top:0">Per-camera reprojection (px)</h3>
    <table id="camtable"></table>
    <h3>Overall</h3>
    <table id="overalltable"></table>
    <h3>Truth-referenced accuracy</h3>
    <div id="accuracy" class="hint">NOT_EVALUATED</div>
    <p class="hint">Cameras are drawn as frustums at their calibrated extrinsics
      (<code>T_c_g</code>, reference camera = identity). Points are the fused board's 3D
      corners in the rig frame at each solved frame pose, colored by the worst reprojection
      error among the cameras that observed them in that frame. This is the actual solved
      geometry, not a synthetic replay.</p>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;

// ---- tiny vanilla-JS 3D viewer: perspective projection + mouse-orbit, no dependencies ----
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
function resize() {
  const r = cv.getBoundingClientRect();
  cv.width = r.width * devicePixelRatio; cv.height = r.height * devicePixelRatio;
}
window.addEventListener('resize', resize);
resize();

let az = 0.6, el = 0.35, dist = null, target = [0, 0, 0];

function bounds() {
  let pts = [];
  for (const c of DATA.cameras) pts.push(camPos(c));
  for (const f of DATA.frames) for (const p of f.points) pts.push([p[0], p[1], p[2]]);
  if (!pts.length) return { c: [0, 0, 0], r: 1 };
  let c = [0, 0, 0];
  for (const p of pts) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
  c = c.map(v => v / pts.length);
  let r = 0.001;
  for (const p of pts) r = Math.max(r, Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]));
  return { c, r };
}

function invert4(T) {
  const R = [[T[0][0], T[0][1], T[0][2]], [T[1][0], T[1][1], T[1][2]], [T[2][0], T[2][1], T[2][2]]];
  const t = [T[0][3], T[1][3], T[2][3]];
  const Rt = [[R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]];
  const nt = [
    -(Rt[0][0] * t[0] + Rt[0][1] * t[1] + Rt[0][2] * t[2]),
    -(Rt[1][0] * t[0] + Rt[1][1] * t[1] + Rt[1][2] * t[2]),
    -(Rt[2][0] * t[0] + Rt[2][1] * t[1] + Rt[2][2] * t[2]),
  ];
  return { R: Rt, t: nt };
}

function camPos(c) { return invert4(c.T_c_g).t; }

function camAxes(c) {
  const { R } = invert4(c.T_c_g);
  // columns of R (world-frame camera axes): x-right, y-down, z-forward
  return {
    x: [R[0][0], R[1][0], R[2][0]],
    y: [R[0][1], R[1][1], R[2][1]],
    z: [R[0][2], R[1][2], R[2][2]],
  };
}

function addv(a, b, s) { s = s === undefined ? 1 : s; return [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]; }

function project(p, view) {
  // world -> view (orbit camera) -> perspective
  const [x, y, z] = [p[0] - view.eye[0], p[1] - view.eye[1], p[2] - view.eye[2]];
  const vx = x * view.right[0] + y * view.right[1] + z * view.right[2];
  const vy = x * view.up[0] + y * view.up[1] + z * view.up[2];
  const vz = x * view.fwd[0] + y * view.fwd[1] + z * view.fwd[2];
  if (vz <= 0.01) return null;
  const f = view.f / vz;
  return [cv.width / 2 + vx * f, cv.height / 2 - vy * f, vz];
}

function makeView() {
  const b = bounds();
  if (dist === null) dist = b.r * 2.6 + 1e-6;
  target = b.c;
  const eye = [
    target[0] + dist * Math.cos(el) * Math.sin(az),
    target[1] + dist * Math.sin(el),
    target[2] + dist * Math.cos(el) * Math.cos(az),
  ];
  let fwd = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
  const n = Math.hypot(...fwd) || 1; fwd = fwd.map(v => v / n);
  let right = [fwd[1] * 0 - fwd[2] * 0, 0, 0];
  // world up = (0,-1,0) in typical camera-vision convention (y-down); use (0,1,0) screen-up
  const worldUp = [0, 1, 0];
  right = [
    fwd[1] * worldUp[2] - fwd[2] * worldUp[1],
    fwd[2] * worldUp[0] - fwd[0] * worldUp[2],
    fwd[0] * worldUp[1] - fwd[1] * worldUp[0],
  ];
  const rn = Math.hypot(...right) || 1; right = right.map(v => v / rn);
  const up = [
    right[1] * fwd[2] - right[2] * fwd[1],
    right[2] * fwd[0] - right[0] * fwd[2],
    right[0] * fwd[1] - right[1] * fwd[0],
  ];
  return { eye, fwd, right, up, f: cv.height * 0.9 };
}

function errColor(e) {
  if (e === null || e === undefined) return '#4b5164';
  const t = Math.max(0, Math.min(1, e / 3.0));
  // green -> yellow -> red
  const stops = [[0.0, [74, 222, 128]], [0.5, [250, 204, 21]], [1.0, [248, 113, 113]]];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const k = (t - t0) / (t1 - t0 || 1);
      const c = c0.map((v, j) => Math.round(v + (c1[j] - v) * k));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  return '#f87171';
}

function drawLine(view, a, b, style, width) {
  const pa = project(a, view), pb = project(b, view);
  if (!pa || !pb) return;
  ctx.strokeStyle = style; ctx.lineWidth = width || 1.5;
  ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
}

function drawFrustum(view, cam) {
  const pos = camPos(cam);
  const ax = camAxes(cam);
  const b = bounds();
  const size = Math.max(b.r * 0.12, 0.02);
  const aspect = (cam.h || 1) / (cam.w || 1);
  const corners = [[-1, -aspect], [1, -aspect], [1, aspect], [-1, aspect]].map(([u, v]) =>
    addv(addv(addv(pos, ax.z, size), ax.x, u * size), ax.y, v * size));
  for (let i = 0; i < 4; i++) drawLine(view, pos, corners[i], '#7dd3fc', 1);
  for (let i = 0; i < 4; i++) drawLine(view, corners[i], corners[(i + 1) % 4], '#7dd3fc', 1.5);
  const label = project(addv(pos, ax.z, size * 1.4), view);
  if (label) {
    ctx.fillStyle = '#bfe6ff'; ctx.font = `${12 * devicePixelRatio}px monospace`;
    ctx.fillText(`${cam.name} (${cam.model})`, label[0] + 6, label[1]);
  }
}

let frameIdx = 0, playing = true, lastT = 0;
function draw(t) {
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = '#0b0d12'; ctx.fillRect(0, 0, cv.width, cv.height);
  const view = makeView();
  for (const c of DATA.cameras) drawFrustum(view, c);
  if (DATA.frames.length) {
    if (playing && t - lastT > 700) { frameIdx = (frameIdx + 1) % DATA.frames.length; lastT = t; }
    const fr = DATA.frames[frameIdx];
    document.getElementById('fidx').textContent = frameIdx + 1;
    document.getElementById('fn').textContent = DATA.frames.length;
    for (const p of fr.points) {
      const pr = project([p[0], p[1], p[2]], view);
      if (!pr) continue;
      ctx.fillStyle = errColor(p[3]);
      ctx.beginPath(); ctx.arc(pr[0], pr[1], 2.5 * devicePixelRatio, 0, 7); ctx.fill();
    }
  }
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);

// ---- orbit controls ----
let dragging = false, lastX = 0, lastY = 0;
cv.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  az += (e.clientX - lastX) * 0.006;
  el = Math.max(-1.5, Math.min(1.5, el + (e.clientY - lastY) * 0.006));
  lastX = e.clientX; lastY = e.clientY;
});
cv.addEventListener('wheel', e => {
  dist = Math.max(1e-6, dist * (1 + Math.sign(e.deltaY) * 0.1));
  e.preventDefault();
}, { passive: false });
document.getElementById('play').addEventListener('click', e => {
  playing = !playing; e.target.textContent = playing ? 'pause' : 'play';
});

// ---- side tables ----
function fmt(v) { return (v === null || v === undefined || Number.isNaN(v)) ? '--' : v.toFixed(3); }
function esc(v) { const el = document.createElement('span'); el.textContent = String(v); return el.innerHTML; }
function sig(v) { return (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toPrecision(6); }
(function buildTables() {
  const ct = document.getElementById('camtable');
  ct.innerHTML = '<tr><th>cam</th><th>model</th><th>n</th><th>mean</th><th>median</th>' +
    '<th>p95</th><th>max</th><th>rms</th></tr>' + DATA.cameras.map(c =>
    `<tr><td>${esc(c.name)}</td><td>${esc(c.model)}</td><td>${esc(c.stats.n)}</td><td>${fmt(c.stats.mean)}</td>` +
    `<td>${fmt(c.stats.median)}</td><td>${fmt(c.stats.p95)}</td><td>${fmt(c.stats.max)}</td>` +
    `<td>${fmt(c.stats.rms)}</td></tr>`).join('');
  const ot = document.getElementById('overalltable');
  const o = DATA.overall;
  ot.innerHTML = '<tr><th>n</th><th>mean</th><th>median</th><th>p95</th><th>max</th><th>rms</th></tr>' +
    `<tr><td>${esc(o.n)}</td><td>${fmt(o.mean)}</td><td>${fmt(o.median)}</td><td>${fmt(o.p95)}</td>` +
    `<td>${fmt(o.max)}</td><td>${fmt(o.rms)}</td></tr>`;
  const box = document.getElementById('accuracy');
  const a = DATA.accuracy && DATA.accuracy.ground_truth;
  if (a && a.status !== 'NOT_EVALUATED') {
    const s = a.summary || {}, t = s.task_space || {}, u = a.length_unit || 'scene_unit';
    box.innerHTML = `<b>independent ground truth: ${esc(a.status)}</b><br>` +
      `rotation max: ${sig(s.rotation_error_deg_max)} deg<br>` +
      `camera-center max: ${sig(s.camera_center_error_max)} ${esc(u)}<br>` +
      `translation max: ${sig(s.relative_translation_error_max)} ${esc(u)}<br>` +
      `translation-direction max: ${sig(s.translation_direction_error_deg_max)} deg<br>` +
      `ROI p95 / max: ${sig(t.p95)} / ${sig(t.max)} ${esc(u)}<br>` +
      `worst pair: ${esc(t.worst_pair || '--')}<br>` +
      `baseline-length max (auxiliary): ${sig(s.baseline_length_error_pct_max)}%`;
  }
})();
</script>
</body>
</html>
"""


def write_html_report(path: str, rig: RigState, scn, models: Dict[int, str],
                      per_cam: Dict[int, ErrorStats], overall: ErrorStats,
                      level: str, message: str, *, max_frames: int = 60,
                      metrics: Optional[Dict] = None) -> str:
    """Write a single self-contained ``.html`` file: embedded JSON data + a vanilla-JS
    canvas viewer (no external script/style/font references, works offline from ``file://``).
    Returns ``path``."""
    data = build_report_data(rig, scn, models, per_cam, overall, level, message,
                             max_frames=max_frames, metrics=metrics)
    # Encode for each output context. One substitution pass prevents data containing a
    # placeholder name from being interpreted as another template instruction.
    encoded = json.dumps(data).replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    values = {'SCENARIO': html_lib.escape(str(data['scenario'])),
              'LEVEL': html_lib.escape(level), 'MESSAGE': html_lib.escape(message),
              'DATA_JSON': encoded}
    html = re.sub(r'__(SCENARIO|LEVEL|MESSAGE|DATA_JSON)__',
                  lambda match: values[match[1]], _HTML_TEMPLATE)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(html)
    return path
