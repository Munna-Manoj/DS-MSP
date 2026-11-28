"""How well the provisional lens explains each new frame during live capture.

For every analysed frame with a provisional lens and at least six corners, the board pose is
found by robust PnP with that lens (:func:`.guidance.pose_of`), the board corners are projected
through the lens and pose, and the distance between each detected corner and its projection is
the frame's reprojection error (:func:`frame_error`). Corners are split into centre and
periphery with the observability audit's own angle-space band
(:func:`ds_msp.rig.audit.periphery_mask`).

The pose is fitted to the same corners it is scored on, so a low number says the lens and pose
agree with the board in this frame, not that the lens is right: on a board held face-on a focal
error is absorbed by the distance. Tilted views are the stronger test.

:class:`LiveErrorTracker` keeps the numbers of frames that were *not* saved. A saved frame is
part of the next fit, so its numbers are in-sample and are taken out again when it is saved
after being scored (:meth:`LiveErrorTracker.mark_saved`); so is a frame that nearly repeats a
saved view. What is left is reported over the last :data:`WINDOW_S` seconds and, per
provisional-fit version, over all frames scored while that version was current.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

#: Seconds of analysed frames in the rolling held-out window.
WINDOW_S = 3.0
#: Held-out frames kept per fit version, at most (the oldest are dropped first).
KEEP_PER_FIT = 3000
#: Fit versions kept in the history, at most.
KEEP_FITS = 100
#: Saved frame numbers remembered for in-sample marking, at most.
KEEP_SAVED = 512
#: Corners a pose needs (the same as :func:`.guidance.pose_of`).
MIN_POSE_CORNERS = 6


def stats(res: Sequence[float]) -> Dict[str, Any]:
    """``n``, median, 95th percentile and largest of the residuals ``res`` (px)."""
    r = np.asarray(res, float).ravel()
    r = r[np.isfinite(r)]
    if not len(r):
        return {"n": 0, "median_px": None, "p95_px": None, "max_px": None}
    return {"n": int(len(r)), "median_px": float(np.median(r)),
            "p95_px": float(np.percentile(r, 95)), "max_px": float(np.max(r))}


def project_board(model, board_points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Pixels of the board points ``(N, 3)`` seen at pose ``T`` (board to camera, 4 x 4) through
    ``model``; ``NaN`` rows for points behind the camera or that the model cannot project."""
    X = np.asarray(board_points, float).reshape(-1, 3)
    T = np.asarray(T, float)
    Xc = X @ T[:3, :3].T + T[:3, 3]
    uv, ok = model.project(Xc)
    uv = np.asarray(uv, float).reshape(-1, 2).copy()
    ok = np.asarray(ok, bool).ravel() & (Xc[:, 2] > 0) & np.all(np.isfinite(uv), axis=1)
    uv[~ok] = np.nan
    return uv


def frame_error(model, board_points: np.ndarray, ids: np.ndarray, uv: np.ndarray,
                T: np.ndarray, wh) -> Dict[str, Any]:
    """The reprojection error of one detection at pose ``T`` through ``model``.

    Returns ``ids``, ``projected`` (every board corner's pixel, ``(n_corners, 2)``, ``NaN`` where it does
    not project), ``residual`` (px, one per detected corner, ``NaN`` where its projection
    failed), ``edge`` (per detected corner: in the audit's periphery band, or ``None`` when the
    band cannot be measured), and the ``all`` / ``centre`` / ``edge`` statistics of
    :func:`stats`."""
    from ...rig.audit import periphery_mask

    ids = np.asarray(ids, int).ravel()
    uv = np.asarray(uv, float).reshape(-1, 2)
    projected = project_board(model, board_points, T)
    res = np.linalg.norm(projected[ids] - uv, axis=1)
    edge, ref_deg = periphery_mask(model, uv, wh)
    out = {"ids": ids, "projected": projected, "residual": res, "edge_mask": edge, "reference_deg": ref_deg,
           "all": stats(res)}
    if edge is not None:
        out["centre"] = stats(res[~edge])
        out["edge"] = stats(res[edge])
    else:
        out["centre"] = out["edge"] = None
    return out


def _summary(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Median of per-frame medians and the 95th percentile of all corners of ``entries``."""
    if not entries:
        return {"frames": 0, "corners": 0, "median_px": None, "p95_px": None}
    meds = [e["median"] for e in entries]
    pooled = np.concatenate([e["res"] for e in entries])
    return {"frames": len(entries), "corners": int(len(pooled)),
            "median_px": float(np.median(meds)), "p95_px": float(np.percentile(pooled, 95))}


class LiveErrorTracker:
    """Held-out reprojection error of the provisional lens: a rolling window over the last
    ``window_s`` seconds and one record per fit version. Thread-safe."""

    def __init__(self, window_s: float = WINDOW_S, keep_per_fit: int = KEEP_PER_FIT):
        self.window_s = float(window_s)
        self._keep = int(keep_per_fit)
        self._lock = threading.Lock()
        self._recent: Deque[Dict[str, Any]] = deque()
        self._fits: Dict[int, Dict[str, Any]] = {}
        self._saved: Deque[int] = deque(maxlen=KEEP_SAVED)

    def new_fit(self, fit: int, views: int, saved_views: int,
                median_px: Optional[float], *, rough: bool = False) -> None:
        """Start the record of fit version ``fit``: ``views`` used by the fit, ``saved_views``
        saved when it was made, its own (in-sample) median error. The rough lens used before
        the first background calibration is fit ``0`` with ``rough``; each new rough lens
        restarts that one record, so it never mixes into the calibrations' history."""
        with self._lock:
            self._fits[int(fit)] = {"fit": int(fit), "views": int(views),
                                    "saved_views": int(saved_views),
                                    "fit_median_px": None if median_px is None else float(median_px),
                                    "rough": bool(rough),
                                    "entries": deque(maxlen=self._keep)}
            while len(self._fits) > KEEP_FITS:
                del self._fits[min(self._fits)]

    def is_saved(self, frame: int) -> bool:
        with self._lock:
            return int(frame) in self._saved

    def add(self, frame: int, t: float, fit: int, residual: Sequence[float], *,
            repeat: bool = False) -> bool:
        """Count frame ``frame`` (read at monotonic time ``t``) scored with fit version ``fit``.
        Returns ``False`` (nothing counted) when the frame is saved, ``repeat`` (it nearly
        repeats a saved view), has no finite residual, or ``fit`` has no record."""
        r = np.asarray(residual, float).ravel()
        r = r[np.isfinite(r)].astype(np.float32)
        with self._lock:
            if repeat or int(frame) in self._saved or not len(r) or int(fit) not in self._fits:
                return False
            e = {"frame": int(frame), "t": float(t), "fit": int(fit),
                 "median": float(np.median(r)), "res": r}
            self._recent.append(e)
            self._fits[int(fit)]["entries"].append(e)
            while self._recent and self._recent[0]["t"] < float(t) - self.window_s:
                self._recent.popleft()
            return True

    def mark_saved(self, frame: int) -> None:
        """Frame ``frame`` was saved: it is in-sample from now on; take back what it added."""
        f = int(frame)
        with self._lock:
            self._saved.append(f)
            if any(e["frame"] == f for e in self._recent):
                self._recent = deque(e for e in self._recent if e["frame"] != f)
            for rec in self._fits.values():
                if any(e["frame"] == f for e in rec["entries"]):
                    rec["entries"] = deque((e for e in rec["entries"] if e["frame"] != f),
                                           maxlen=self._keep)

    def window(self, now: float) -> Dict[str, Any]:
        """Held-out frames read within ``window_s`` seconds before ``now``."""
        with self._lock:
            entries = [e for e in self._recent if e["t"] >= float(now) - self.window_s]
        return {"window_s": self.window_s, **_summary(entries)}

    def history(self) -> List[Dict[str, Any]]:
        """One record per fit version, oldest first: the fit's views and own median, and the
        held-out frames scored while it was current."""
        with self._lock:
            recs = [dict(r, entries=list(r["entries"])) for _k, r in sorted(self._fits.items())]
        out = []
        for r in recs:
            s = _summary(r.pop("entries"))
            out.append({**r, "samples": s["frames"], "corners": s["corners"],
                        "held_out_median_px": s["median_px"], "held_out_p95_px": s["p95_px"]})
        return out
