"""Human-readable single-camera calibration reporting: live terminal progress during
detection, a distribution-stats summary (not just one RMS number), and a pass/warn/fail
verdict — the ``ds_msp.calib`` analogue of :mod:`ds_msp.rig.report`.

Single-camera statistics stay independent of the rig pipeline. Both command-line tools
use the dependency-free presentation helpers in ``ds_msp._terminal``.
"""

from __future__ import annotations

import os
import sys
import textwrap
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# Re-export the terminal helpers for existing library callers.
from .._terminal import Stage as Stage, end_live as end_live, live_line as live_line
from .._terminal import terminal_width


def make_detect_progress(*, verbose: bool = True, stream=None):
    """A ``Board.detect`` ``progress_cb(i, n, path)`` that live-updates one terminal line per
    image, mirroring ``ds_msp.rig.calib_param``'s ``_compose_progress`` (minus the per-camera
    dimension single-camera calibration doesn't have)."""
    import os

    def _cb(i: int, n: int, path: str) -> None:
        if not verbose:
            return
        live_line(f"[detect] {i}/{n}  {os.path.basename(path)}", stream=stream, force=i in (1, n))
        if i == n:
            end_live(stream=stream)

    return _cb


# ---------------------------------------------------------------------------------------
# Distribution stats — mean / median / p95 / max / rms, not just one RMS number
# ---------------------------------------------------------------------------------------

@dataclass
class ErrorStats:
    """Reprojection-error distribution summary, in pixels.

    ``n`` is the number of residual observations the other five statistics are computed
    over (not the number of images) — see :meth:`from_result`.
    """

    n: int
    mean: float
    median: float
    p95: float
    max: float
    rms: float

    def to_dict(self) -> Dict[str, float]:
        """Return ``{"n", "mean", "median", "p95", "max", "rms"}`` as a plain dict."""
        return {"n": self.n, "mean": self.mean, "median": self.median, "p95": self.p95,
                "max": self.max, "rms": self.rms}

    @classmethod
    def from_result(cls, result: Dict) -> "ErrorStats":
        """Build from :func:`ds_msp.calib.bundle.calibrate`'s (and thus
        :func:`ds_msp.calib.single_camera.calibrate_camera`'s) result dict — it already carries
        these fields, computed over every reprojection residual."""
        return cls(n=int(result["n_obs"]), mean=float(result["mean_px"]),
                   median=float(result["median_px"]), p95=float(result["p95_px"]),
                   max=float(result["max_px"]), rms=float(result["rms_px"]))


# ---------------------------------------------------------------------------------------
# Verdict — was this calibration any good?
# ---------------------------------------------------------------------------------------

# Defaults, not universal truths: ChArUco/AprilGrid corner detection is itself good to only
# ~0.1-0.3 px (docs/learn/robust_losses_and_evaluation.md), so a converged median well under
# 1 px is the generic sub-pixel bar; p95 catches a fit that is good on average but has a
# systematic tail (bad frames, a wrong model). Override with pass_px/warn_px for a dataset
# with a known, different bar (e.g. this repo's MC-Calib ChArUco set: camera_0 reference
# median 0.481 px, mean 0.593 px — see CLAUDE.md).
DEFAULT_PASS_PX = 1.0
DEFAULT_WARN_PX = 3.0


def verdict(overall: ErrorStats, pass_px: float = DEFAULT_PASS_PX,
           warn_px: float = DEFAULT_WARN_PX) -> Tuple[str, str]:
    """Return ``(level, message)`` with ``level`` in ``{"PASS", "WARN", "FAIL"}``."""
    if overall.n == 0 or not (overall.median == overall.median):  # NaN check, no numpy import
        return "FAIL", "no reprojection observations were produced"
    if overall.median <= pass_px and overall.p95 <= 3 * pass_px:
        return "PASS", (f"median {overall.median:.3f}px, p95 {overall.p95:.3f}px "
                        f"<= {pass_px:.2f}/{3 * pass_px:.2f}px")
    if overall.median <= warn_px and overall.p95 <= 3 * warn_px:
        return "WARN", (f"median {overall.median:.3f}px is above the {pass_px:.2f}px bar "
                        f"but under {warn_px:.2f}px — check detection yield and board geometry")
    if overall.median <= warn_px:
        # a small median does not validate a large systematic tail (see ds_msp.rig.report)
        return "FAIL", (f"p95 {overall.p95:.3f}px exceeds {3 * warn_px:.2f}px although the median "
                        f"is {overall.median:.3f}px — a systematic tail (bad views or a lens model "
                        "that does not fit the image periphery)")
    return "FAIL", (f"median {overall.median:.3f}px exceeds the {warn_px:.2f}px bar — "
                    "likely a wrong model, bad init, or outlier-contaminated detections")


# ---------------------------------------------------------------------------------------
# Terminal rendering
# ---------------------------------------------------------------------------------------

_COLOR = {"PASS": "32", "WARN": "33", "FAIL": "31"}


def _c(code: str, s: str, *, enabled: bool) -> str:
    return f"\x1b[{code}m{s}\x1b[0m" if enabled else s


def render_report(board_type: str, model_name: str, n_detected: int, n_total: int,
                  overall: ErrorStats, level: str, message: str, *,
                  color: Optional[bool] = None) -> str:
    """Render the calibration summary + verdict as plain text (ANSI-colored on a TTY unless
    ``color`` overrides). One board+model, not a per-camera table — single-camera calibration
    has exactly one of each."""
    if color is None:
        color = sys.stdout.isatty() and 'NO_COLOR' not in os.environ
    badge = _c(_COLOR.get(level, "0"), level, enabled=color)
    lines = [f"RESULT: {badge} (training fit)", ""]
    lines.extend(textwrap.wrap(message, terminal_width()))
    lines += ["", "Capture", f"  Board: {board_type}; model: {model_name}",
              f"  Images detected: {n_detected}/{n_total}",
              f"  Observations: {overall.n}", "", "Reprojection error (px)"]
    for label, value in (("Median", overall.median), ("95th percentile", overall.p95),
                         ("Mean", overall.mean), ("RMS", overall.rms), ("Maximum", overall.max)):
        lines.append(f"  {label:<16} {value:.3f}")
    lines += ["", "Physical accuracy: NOT_EVALUATED",
              "  Requires independent metric validation."]
    return "\n".join(lines)


def print_report(board_type: str, model_name: str, n_detected: int, n_total: int,
                 overall: ErrorStats, level: str, message: str) -> None:
    """Print :func:`render_report`'s output to stdout. Arguments are forwarded verbatim."""
    print(render_report(board_type, model_name, n_detected, n_total, overall, level, message))
