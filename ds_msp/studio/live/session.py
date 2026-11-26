"""A live capture session: preview, board detection, frame quality, capture and guidance.

A session reads a :class:`~.sources.FrameSource` on one thread (always keeping only the newest
frame, so the preview does not fall behind), detects the board on the newest frame on another,
and refits the provisional lens on a third after new views are saved. Detection uses the same
board description and ChArUco detector setting as the calibration
(:func:`ds_msp.studio.photos.board_specs`, :func:`~ds_msp.studio.photos.board_detectors`).

Saved frames go to ``<save in>/<session>/frames/NNNN.png`` (8-bit luma unless colour was
asked for, exactly the image the board was detected on); ``<save in>`` is the folder the user
chose, ``<work root>/Intrinsics`` by default. They are listed in ``manifest.json`` next to that
folder (schema :data:`MANIFEST_SCHEMA`): the source and its mode, the camera label the user gave,
the device path and its ``/dev/v4l/by-path`` port link, the detector setting, the board, the lens
model chosen, one entry per start or continue, and per frame its file, SHA-256, corners and
quality. A session continues from its manifest only when the caller asks for it
(:class:`~.manager.LiveManager` checks the camera first) and only in the same mode and size.

Views are kept automatically by the lens-free view-diversity rule of :mod:`.diversity` (the
same rule as the earlier Studio live capture): every view that differs from the kept ones in
image position, apparent size, projective tilt or in-plane angle, or that reaches new image
cells, is kept when it has :data:`AUTO_MIN_CORNERS` corners, fewer than :data:`MAX_FRAMES` views
are kept, :data:`AUTO_COOLDOWN_S` seconds have passed since the last save, its corners are not
visibly moving in this frame (:data:`MOVING_DIAG_PER_S`) and the image is not byte-identical to
a kept one. The provisional lens, the pose overlay, the live error, the observability audit and
the next-pose hint are information only: none of them ever stops a view from being kept.
Sharpness is recorded per frame, not used to refuse one.

A session that nobody has asked about for :data:`LEASE_S` seconds stops and releases the
camera, so a closed browser tab never leaves a stream running.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import background as BG
from . import diversity as D
from . import guidance as G
from . import live_error as LE
from .sources import Frame, FrameSource, SourceError, packed_order_suspect

MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "ds_msp.live_capture.v1"
FRAMES_DIR = "frames"
#: Seconds without a status or preview request after which a session stops.
LEASE_S = 20.0
#: Seconds between two automatic captures, at least (the earlier Studio live capture's value).
AUTO_COOLDOWN_S = 0.75
#: Corners a view needs to be kept automatically.
AUTO_MIN_CORNERS = 10
#: Views kept automatically, at most; a view can still be saved by hand after that.
MAX_FRAMES = 60
#: Corner speed (share of the image diagonal per second) above which a frame is not kept
#: automatically, as it may be blurred by the motion. Lenient: a hand-held board drifts slower.
MOVING_DIAG_PER_S = 0.05
#: Saved views after which the provisional lens is fitted again.
FIT_EVERY = 3
#: Preview width (px), at most.
PREVIEW_W = 960
#: Preview frames drawn and encoded per second, at most. The preview is drawn from the newest
#: camera frame with the newest analysis on it, so it runs at this rate even when the analysis
#: is slower; it is drawn only while a page watches it.
PREVIEW_FPS = 20.0
#: Seconds after the last preview or stream request during which a page counts as watching.
WATCH_S = 3.0
#: Analysis older than this (s) than the frame it is drawn on is drawn as stale.
STALE_S = 0.3
#: Seconds a suggested view may stay unreached (no view kept meanwhile) before the next-best
#: suggestion is shown instead.
HINT_ROTATE_S = 10.0
#: OpenCV worker threads while a session runs, at most. OpenCV's pool is process-wide and sized
#: to every core by default; on the replay of a wide camera at 30 fps, 8 threads analysed 27
#: frames a second at 600 % CPU against 29 at 850 % with all 48 cores (4 threads: 21 at 455 %).
LIVE_CV_THREADS = 8
#: Pose and error scorings per second, at most (the newest detection is scored, none queue).
POSE_HZ = 15.0
#: Reprojection error (px) below which a corner is drawn green, and above which red (amber
#: between the two).
RES_OK_PX = 1.0
RES_BAD_PX = 3.0
#: The residual lines on the preview are this many times their length in the image.
RES_GAIN = 25.0
#: Board axes drawn on the preview, in squares.
AXIS_SQUARES = 2.0
#: Board form keys a session takes (the rest of a calibration's settings are not needed here).
BOARD_KEYS = ("number_x_square", "number_y_square", "length_square", "length_marker",
              "square_size", "charuco_detector", "charuco_legacy")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def residual_colour(r_px: float) -> tuple:
    """BGR colour of a reprojection error: green below :data:`RES_OK_PX`, red above
    :data:`RES_BAD_PX`, amber between."""
    if r_px < RES_OK_PX:
        return (60, 220, 60)
    if r_px <= RES_BAD_PX:
        return (0, 185, 255)
    return (50, 50, 235)


def _px(p) -> tuple:
    return int(round(float(p[0]))), int(round(float(p[1])))


def board_values(values: Dict[str, Any]) -> Dict[str, Any]:
    """The board settings of ``values``, checked like a calibration's. Raises ``ValueError``."""
    from .. import configio

    picked = {k: values[k] for k in BOARD_KEYS if k in values and values[k] not in (None, "")}
    clean, problems = configio.check_values({**picked, "number_camera": 1})
    if problems:
        p = problems[0]
        raise ValueError(f"{p['key']} {p['message']}")
    clean.pop("number_camera", None)
    if "square_size" not in clean:
        raise ValueError("square_size needs a value: the size of one square")
    return clean


class LiveSession:
    """One capture session on one source, saving into ``folder``."""

    def __init__(self, sid: str, name: str, source: FrameSource, folder: Path,
                 values: Dict[str, Any], *, model: str = "kb", auto: bool = True,
                 source_info: Optional[Dict[str, Any]] = None, lease_s: Optional[float] = None,
                 camera: Optional[Dict[str, Any]] = None, moved: bool = False):
        from ..photos import board_detectors, board_specs
        from ...detect.charuco import DEFAULT_DETECTOR, board_object_points

        self.id, self.name, self.source, self.folder = sid, name, source, Path(folder)
        self.values = board_values(values)
        specs = board_specs(self.values)
        self.spec = specs[0]
        self.detectors = board_detectors(self.values, specs)
        self.detector = str(self.values.get("charuco_detector") or DEFAULT_DETECTOR)
        self.board_points = np.asarray(board_object_points(self.spec), float)
        self.n_corners = len(self.board_points)
        self.min_capture = max(6, int(0.25 * self.n_corners))
        self.model = model
        self.auto = bool(auto)
        self.source_info = dict(source_info or {})
        #: The camera as the user named it and where it was found: ``label``, ``device``, ``by_path``.
        self.camera: Dict[str, Any] = {"label": None, "device": None, "by_path": None,
                                       **dict(camera or {})}
        self.moved = bool(moved)
        #: One entry per start or continue of this session.
        self.history: List[Dict[str, Any]] = []
        self.prior_mode: Optional[Dict[str, Any]] = None
        self.lease_s = LEASE_S if lease_s is None else float(lease_s)
        self.state = "starting"
        self.error: Optional[str] = None
        self.created_utc = _now()
        self.size: Optional[tuple] = None
        self.views: List[G.View] = []
        self.meta: Dict[str, Dict[str, Any]] = {}
        self.geometry: Dict[str, Dict[str, Any]] = {}
        #: The image-space description of every kept view (:func:`.diversity.describe`).
        self.described: Dict[str, D.View] = {}
        self.prov: Optional[G.Provisional] = None
        self.audit: Optional[Dict[str, Any]] = None
        self.summary: Optional[Dict[str, Any]] = None
        self.fitted_on = 0
        self.fitting = False
        #: Provisional-fit version: 0 before the first fit, one more at every fit.
        self.fit_id = 0
        self.live_error = LE.LiveErrorTracker()
        #: Where the image is (a fisheye's image circle), from the frames, without a lens.
        self.mask = G.ImageMask()
        #: Suggestions skipped after :data:`HINT_ROTATE_S` seconds unreached; cleared on a save.
        self._skip: List[str] = []
        self._hint_key: Optional[str] = None
        self._hint_since = time.monotonic()
        #: Where the live lens comes from: ``None``, ``"rough"`` (fit 0, before the first
        #: background calibration) or ``"calibration"`` (fit k = background run k).
        self.lens_source: Optional[str] = None
        self.bg = BG.BackgroundCalibration(self.folder, self.values, model, self.spec,
                                           self._on_background)
        self._frame_error: Optional[Dict[str, Any]] = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._fit_wanted = threading.Event()
        self._new_frame = threading.Condition()
        self._latest: Optional[Frame] = None
        self._analysed: Optional[Dict[str, Any]] = None
        self._preview: Optional[bytes] = None
        self._preview_seq = 0
        self._preview_frame = -1
        #: What the preview draws on the newest frame: the newest analysed detection and overlay.
        self._shown: Optional[Dict[str, Any]] = None
        self._preview_cv = threading.Condition()
        self._watch_t = float("-inf")
        self._preview_thread = False
        #: Passes of the preview loop (each one waits for a new frame or for its rate limit).
        self._preview_loops = 0
        self._error_frame = -1
        #: Pose and error scoring runs on its own thread once the session is started (inline
        #: before, so a test can call :meth:`_analyse` directly).
        self._pose_async = False
        self._pose_cv = threading.Condition()
        self._pose_job: Optional[Dict[str, Any]] = None
        self._last_poll = time.monotonic()
        self._last_capture_t = float("-inf")
        self._prev_det: Optional[Dict[str, Any]] = None
        self._stats = {"frames": 0, "analysed": 0, "dropped": 0, "fps": None, "latency_ms": None,
                       "analysis_ms": None, "pose_ms": None, "started": time.monotonic()}
        self._last_frame_t: Optional[float] = None
        self._order_check: Optional[Dict[str, Any]] = None
        self._threads: List[threading.Thread] = []
        self._next_number = 0
        self._resume()

    # -- lifecycle -------------------------------------------------------------------------
    def start(self) -> None:
        try:
            self.source.open()
        except SourceError as exc:
            self.state, self.error = "failed", str(exc)
            raise
        m = self.source.mode
        before = self.prior_mode or {}
        why = None
        if self.size is not None and tuple(self.size) != (m.width, m.height):
            why = (f"This session's frames are {self.size[0]} x {self.size[1]}; the source "
                   f"gives {m.width} x {m.height}.")
        elif before.get("fourcc") and before.get("fourcc") != m.fourcc:
            why = (f"This session was captured in {before.get('fourcc')} frames; the source gives "
                   f"{m.fourcc}.")
        if why:
            self.source.close()
            self.state, self.error = "failed", f"{why} Start a new session."
            raise SourceError(self.error)
        resumed = bool(self.views) or self.prior_mode is not None
        self.size = (m.width, m.height)
        self.history.append({"t_utc": _now(), "action": "continue" if resumed else "start",
                             "label": self.camera.get("label"), "device": self.camera.get("device"),
                             "by_path": self.camera.get("by_path"),
                             "mode": {"fourcc": m.fourcc, "width": m.width, "height": m.height,
                                      "fps": m.fps},
                             "frames_before": len(self.views), "moved": self.moved})
        (self.folder / FRAMES_DIR).mkdir(parents=True, exist_ok=True)
        self._write_manifest()
        self.state = "running"
        self._pose_async = True
        self._preview_thread = True
        import cv2

        self._cv_threads = cv2.getNumThreads()
        if self._cv_threads > LIVE_CV_THREADS:
            cv2.setNumThreads(LIVE_CV_THREADS)
        for target, label in ((self._read_loop, "read"), (self._analyse_loop, "analyse"),
                              (self._pose_loop, "pose"), (self._fit_loop, "fit"),
                              (self._preview_loop, "preview"), (self._lease_loop, "lease")):
            t = threading.Thread(target=target, name=f"dsmsp-live-{label}", daemon=True)
            t.start()
            self._threads.append(t)
        if self.views:
            self._fit_wanted.set()
        else:
            self._refresh_summary()

    def stop(self, reason: Optional[str] = None) -> None:
        """Stop reading and release the source. What was saved stays."""
        if self._stop.is_set():
            return
        if reason and not self.error:
            self.error = reason
        if self.state == "running":
            self.state = "stopping"
        self._stop.set()
        self._fit_wanted.set()
        self.bg.stop()
        with self._new_frame:
            self._new_frame.notify_all()
        with self._pose_cv:
            self._pose_cv.notify_all()
        with self._preview_cv:
            self._preview_cv.notify_all()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=5.0)
        prior = getattr(self, "_cv_threads", None)
        if prior is not None:
            import cv2

            cv2.setNumThreads(prior)
        try:
            self.source.close()
        finally:
            if self.state != "failed":
                self.state = "stopped"

    @property
    def running(self) -> bool:
        return self.state == "running" and not self._stop.is_set()

    def touch(self) -> None:
        self._last_poll = time.monotonic()

    def _lease_loop(self) -> None:
        while not self._stop.wait(1.0):
            if time.monotonic() - self._last_poll > self.lease_s:
                threading.Thread(target=self.stop, args=("Stopped: the page stopped asking for "
                                                         "frames, so the camera was released.",),
                                 daemon=True).start()
                return

    # -- reading ---------------------------------------------------------------------------
    def _read_loop(self) -> None:
        fails = 0
        while not self._stop.is_set():
            try:
                frame = self.source.read(timeout=1.0)
            except (SourceError, OSError, ValueError) as exc:
                self.error = f"The source stopped: {exc}"
                threading.Thread(target=self.stop, daemon=True).start()
                return
            if frame is None:
                fails += 1
                if fails >= 10:
                    self.error = "No frame arrived for 10 tries; the source was released."
                    threading.Thread(target=self.stop, daemon=True).start()
                    return
                continue
            fails = 0
            self._count_frame(frame)
            with self._new_frame:
                self._latest = frame
                self._new_frame.notify_all()

    def _count_frame(self, frame: Frame) -> None:
        s = self._stats
        s["frames"] += 1
        t = frame.device_ms / 1000.0 if frame.device_ms else frame.t
        if self._last_frame_t is not None:
            dt = t - self._last_frame_t
            if dt > 0:
                fps = 1.0 / dt
                s["fps"] = fps if s["fps"] is None else 0.9 * s["fps"] + 0.1 * fps
                nominal = self.source.mode.fps
                if nominal and dt * nominal > 1.5:
                    s["dropped"] += int(round(dt * nominal)) - 1
        self._last_frame_t = t

    # -- analysing -------------------------------------------------------------------------
    def _detect(self, gray: np.ndarray):
        from ...detect.charuco import detect_image

        found = detect_image(self.detectors, gray, min_corners=4)
        if not found:
            return None
        _b, ids, uv = max(found, key=lambda f: len(f[1]))
        keep = np.asarray(ids) < self.n_corners
        return np.asarray(ids, int)[keep], np.asarray(uv, float)[keep]

    def _analyse_loop(self) -> None:
        seen = -1
        while not self._stop.is_set():
            with self._new_frame:
                if self._latest is None or self._latest.index == seen:
                    self._new_frame.wait(timeout=0.5)
                frame = self._latest
            if frame is None or frame.index == seen or self._stop.is_set():
                continue
            seen = frame.index
            try:
                self._analyse(frame)
            except Exception as exc:                    # keep the camera loop alive
                self.error = f"Analysing a frame failed: {exc}"

    def _analyse(self, frame: Frame) -> None:
        t0 = time.monotonic()
        gray = frame.gray
        h, w = gray.shape[:2]
        if self._order_check is None or self._stats["analysed"] % 30 == 0:
            self._order_check = packed_order_suspect(gray)
        det = self._detect(gray)
        before = self.mask.samples
        self.mask.offer(gray)
        if self.mask.samples != before and self.mask.samples <= G.MASK_FRAMES:
            self._refresh_summary()                     # the image circle became known
        cur: Dict[str, Any] = {"frame": frame.index, "corners": 0, "sharpness": None,
                               "motion_px": None, "speed_px_s": None, "steady": False,
                               "sharp": None, "adds": [], "useful": False, "duplicate_of": None,
                               "geometry": None, "capturable": False, "why_not": None}
        ids = uv = None
        prov, fit_id = self.prov, self.fit_id
        views: List[G.View] = []
        geometry: Dict[str, Dict[str, Any]] = {}
        T = None
        view = None
        if det is not None:
            ids, uv = det
            cur["corners"] = int(len(ids))
            cur["sharpness"] = G.sharpness(gray, uv)          # recorded only, never a gate
            prev = self._prev_det
            if prev is not None:
                m = G.motion(prev["ids"], prev["uv"], ids, uv)
                dt = max(frame.t - prev["t"], 1e-3)
                cur["motion_px"] = m
                cur["speed_px_s"] = None if m is None else m / dt
            diag = float(np.hypot(w, h))
            moving = cur["speed_px_s"] is not None and cur["speed_px_s"] > MOVING_DIAG_PER_S * diag
            cur["steady"] = not moving
            with self._lock:
                views = list(self.views)
                geometry = dict(self.geometry)
                kept = [self.described[v.name] for v in views if v.name in self.described]
                prov, fit_id = self.prov, self.fit_id
            self._prev_det = {"ids": ids, "uv": uv, "t": frame.t}
            try:
                view = D.describe(self.board_points[ids], uv, w, h)
            except ValueError:
                view = None
            gain = D.view_gain(view, kept) if view is not None else None
            if gain is not None and gain["useful"] and len(ids) < AUTO_MIN_CORNERS:
                gain = {"useful": False, "reasons": ["Show more of the board for Auto-keep"],
                        "new_cells": gain["new_cells"]}
            cur["useful"] = bool(gain and gain["useful"])
            cur["adds"] = list(gain["reasons"]) if cur["useful"] else []
            if prov is not None:                              # information only
                T = G.pose_of(prov.model, self.board_points, ids, uv)
                geo = None if T is None else G.view_geometry(T, self.board_points[ids])
                cur["geometry"] = geo
                cur["duplicate_of"] = G.near_duplicate(ids, uv, views, w, h, geo=geo,
                                                       geometry=geometry)
            if self._order().get("pending"):
                cur["why_not"] = "checking the pixel order"
            elif gain is None:
                cur["why_not"] = "No reliable board detected"
            elif not gain["useful"]:
                cur["why_not"] = gain["reasons"][0]
            elif len(views) >= MAX_FRAMES:
                cur["why_not"] = f"{MAX_FRAMES} views kept, the most kept by itself; save more by hand"
            elif moving:
                cur["why_not"] = "the board is moving; hold it a moment"
            else:
                cur["capturable"] = True
        else:
            self._prev_det = None
            cur["why_not"] = "no board found"
        with self._lock:
            self._analysed = {"frame": frame, "ids": ids, "uv": uv, "cur": cur}
        if prov is not None and ids is not None and len(ids) >= LE.MIN_POSE_CORNERS:
            job = {"frame": frame, "ids": ids, "uv": uv, "prov": prov, "fit": fit_id, "T": T,
                   "duplicate_of": cur["duplicate_of"], "views": views, "geometry": geometry}
            if self._pose_async:
                with self._pose_cv:                 # newest job only, like the frames
                    self._pose_job = job
                    self._pose_cv.notify_all()
            else:
                self._score(job)
        else:
            self._set_frame_error(frame, None)
            overlay = None
            if prov is not None:
                overlay = {"fit": fit_id, "views": prov.views,
                           "why": f"a pose needs {LE.MIN_POSE_CORNERS} corners"}
            self._show(frame, ids, uv, overlay)
        s = self._stats
        s["analysed"] += 1
        s["analysis_ms"] = 1000.0 * (time.monotonic() - t0)
        if (self.auto and cur["capturable"]
                and frame.t - self._last_capture_t >= AUTO_COOLDOWN_S):
            self._save(frame, ids, uv, cur, auto=True, view=view)

    def _set_frame_error(self, frame: Frame, value: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            if frame.index >= self._error_frame:      # never replace a newer frame's numbers
                self._error_frame = frame.index
                self._frame_error = value

    def _show(self, frame: Frame, ids, uv, overlay: Optional[Dict[str, Any]]) -> None:
        """Make this analysed frame's detection and overlay the one the preview draws."""
        with self._lock:
            if self._shown is not None and frame.index < self._shown["frame"].index:
                return                                # a newer analysis is shown already
            self._shown = {"frame": frame, "ids": ids, "uv": uv, "overlay": overlay}

    def _publish(self, frame: Frame, jpg: bytes) -> None:
        with self._lock:
            if frame.index < self._preview_frame:     # a newer frame is shown already
                return
            self._preview_frame = frame.index
            self._preview = jpg
            self._preview_seq += 1
        with self._preview_cv:
            self._preview_cv.notify_all()
        self._stats["latency_ms"] = 1000.0 * (time.monotonic() - frame.t)

    def _render_preview(self, frame: Optional[Frame] = None) -> Optional[bytes]:
        """Draw ``frame`` (default: the newest analysed one) with the newest analysis on it."""
        with self._lock:
            shown = self._shown
        if frame is None:
            if shown is None:
                with self._new_frame:
                    frame = self._latest
                if frame is None:
                    return None
            else:
                frame = shown["frame"]
        if shown is None:
            return self._draw(frame, None, None, None)
        stale = frame.t - shown["frame"].t > STALE_S
        return self._draw(frame, shown["ids"], shown["uv"], shown["overlay"], stale=stale)

    def _preview_loop(self) -> None:
        seen, last = -1, 0.0
        while not self._stop.is_set():
            with self._new_frame:
                if self._latest is None or self._latest.index == seen:
                    self._new_frame.wait(timeout=0.5)
                frame = self._latest
            self._preview_loops += 1
            if frame is None or frame.index == seen or self._stop.is_set():
                continue
            now = time.monotonic()
            if now - self._watch_t > WATCH_S:           # nobody watches: draw nothing, and
                seen = frame.index                      # wait for the next frame
                continue
            wait = last + 1.0 / PREVIEW_FPS - now
            if wait > 0:
                self._stop.wait(wait)
                continue                                # draw the frame newest by then
            seen, last = frame.index, now
            try:
                jpg = self._render_preview(frame)
            except Exception as exc:                    # keep the camera loop alive
                self.error = f"Drawing the preview failed: {exc}"
                continue
            if jpg:
                self._publish(frame, jpg)

    def _pose_loop(self) -> None:
        last = float("-inf")
        while not self._stop.is_set():
            wait = last + 1.0 / POSE_HZ - time.monotonic()
            if wait > 0:                                # the newest job is taken after the wait
                self._stop.wait(wait)
            with self._pose_cv:
                if self._pose_job is None:
                    self._pose_cv.wait(timeout=0.5)
                job, self._pose_job = self._pose_job, None
            if job is None or self._stop.is_set():
                continue
            last = time.monotonic()
            try:
                self._score(job)
            except Exception as exc:                    # keep the camera loop alive
                self.error = f"Scoring a frame failed: {exc}"

    def _score(self, job: Dict[str, Any]) -> None:
        """Pose one detection with the provisional lens, measure its reprojection error, count
        it as held out unless it is saved or repeats a saved view, and draw the preview."""
        t0 = time.monotonic()
        frame, ids, uv, prov = job["frame"], job["ids"], job["uv"], job["prov"]
        h, w = frame.gray.shape[:2]
        T = job["T"]
        if T is None:
            T = G.pose_of(prov.model, self.board_points, ids, uv)
        overlay: Dict[str, Any] = {"fit": job["fit"], "views": prov.views}
        if T is None:
            self._set_frame_error(frame, None)
            overlay["why"] = "no pose"
        else:
            fe = LE.frame_error(prov.model, self.board_points, ids, uv, T, (w, h))
            geo = G.view_geometry(T, self.board_points[ids])
            repeat = job["duplicate_of"] is not None or G.near_duplicate(
                ids, uv, job["views"], w, h, geo=geo, geometry=job["geometry"]) is not None
            counted = self.live_error.add(frame.index, frame.t, job["fit"], fe["residual"],
                                          repeat=repeat)
            self._set_frame_error(frame, {
                "frame": int(frame.index), "fit": job["fit"], **fe["all"], "centre": fe["centre"],
                "edge": fe["edge"], "reference_deg": fe["reference_deg"], "repeat": bool(repeat),
                "held_out": bool(counted),
                "pose": {"distance_m": geo["distance"], "tilt_deg": geo["tilt_deg"],
                         "nearer": geo["nearer"]}})
            overlay.update(T=T, model=prov.model, fe=fe, geo=geo)
        self._show(frame, ids, uv, overlay)
        self._stats["pose_ms"] = 1000.0 * (time.monotonic() - t0)

    def _draw(self, frame: Frame, ids, uv, overlay: Optional[Dict[str, Any]] = None,
              stale: bool = False) -> bytes:
        """The preview JPEG: the corners found and their hull; with a provisional lens and a pose,
        the board corners projected through them, each detected corner's error as a line
        :data:`RES_GAIN` times its length coloured by size, the board axes and a text strip."""
        import cv2

        img = frame.color if frame.color is not None else frame.gray
        h, w = img.shape[:2]
        scale = min(1.0, PREVIEW_W / float(w))
        small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1.0 else img.copy()
        if small.ndim == 2:                             # colour after the downscale, once
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        if stale:                                       # the board may have moved since
            self._draw_strip(small, ["analysis behind the picture: hold the board still"])
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return jpg.tobytes() if ok else b""
        fe = (overlay or {}).get("fe")
        if uv is not None:
            pts = np.asarray(uv, float) * scale
            hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
            if fe is None:
                cv2.polylines(small, [hull], True, (80, 200, 255), 2, cv2.LINE_AA)
            else:                                   # amber is a residual colour here
                cv2.polylines(small, [hull], True, (230, 200, 120), 1, cv2.LINE_AA)
            if fe is None:
                for p in pts:
                    cv2.circle(small, _px(p), 3, (60, 220, 60), -1, cv2.LINE_AA)
        if fe is not None:
            self._draw_fit(small, scale, np.asarray(uv, float), overlay)
        self._draw_strip(small, self._strip_text(overlay))
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes() if ok else b""

    def _draw_fit(self, small: np.ndarray, scale: float, uv: np.ndarray,
                  overlay: Dict[str, Any]) -> None:
        import cv2

        fe = overlay["fe"]
        for p, q, r in zip(uv, fe["projected"][fe["ids"]], fe["residual"]):
            if not np.isfinite(r):
                continue
            col = residual_colour(float(r))
            end = p + RES_GAIN * (q - p)
            cv2.circle(small, _px(p * scale), 2, col, -1, cv2.LINE_AA)
            cv2.line(small, _px(p * scale), _px(end * scale), col, 2, cv2.LINE_AA)
        for q in fe["projected"]:                   # every board corner, seen or not
            if np.all(np.isfinite(q)):
                cv2.drawMarker(small, _px(q * scale), (255, 255, 255), cv2.MARKER_CROSS, 7, 1,
                               cv2.LINE_AA)
        sq = float(np.linalg.norm(self.board_points[1] - self.board_points[0])) \
            if len(self.board_points) > 1 else 1.0
        L = AXIS_SQUARES * sq
        axes = LE.project_board(overlay["model"], np.array([[0, 0, 0], [L, 0, 0], [0, L, 0],
                                                            [0, 0, L]], float), overlay["T"])
        if np.all(np.isfinite(axes[0])):
            for k, col in ((1, (40, 40, 235)), (2, (40, 200, 40)), (3, (235, 120, 30))):
                if np.all(np.isfinite(axes[k])):
                    cv2.arrowedLine(small, _px(axes[0] * scale), _px(axes[k] * scale), col, 2,
                                    cv2.LINE_AA, tipLength=0.15)

    def _strip_text(self, overlay: Optional[Dict[str, Any]]) -> List[str]:
        if overlay is None:
            n = len(self.views)
            if self.fitting:
                return [f"fitting a rough lens on {n} view{'s' if n != 1 else ''}"]
            return ["a rough lens and the board pose come with the first kept view"]
        v = overlay["views"]
        head = (f"rough lens from {v} view{'s' if v != 1 else ''}" if overlay["fit"] == 0
                else f"lens from calibration #{overlay['fit']} on {v} views")
        fe = overlay.get("fe")
        if fe is None:
            return [f"{head} | {overlay.get('why')}"]
        a, geo = fe["all"], overlay["geo"]
        return [f"{head} | this frame: median {a['median_px']:.2f} px, p95 {a['p95_px']:.2f} px",
                f"{geo['distance']:.2f} m, tilt {geo['tilt_deg']:.0f} deg | error lines x"
                f"{RES_GAIN:g} (green < {RES_OK_PX:g} px, red > {RES_BAD_PX:g} px)"]

    @staticmethod
    def _draw_strip(small: np.ndarray, lines: List[str]) -> None:
        import cv2

        if not lines:
            return
        h, w = small.shape[:2]
        fs = max(0.4, min(0.6, w / 1600.0))
        lh = int(round(24 * fs / 0.5))
        top = h - lh * len(lines) - 8
        band = small[max(0, top):h]
        band[:] = (band * 0.35).astype(small.dtype)
        for k, text in enumerate(lines):
            cv2.putText(small, text, (8, top + lh * (k + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), 1, cv2.LINE_AA)

    # -- saving ----------------------------------------------------------------------------
    def capture(self) -> Dict[str, Any]:
        """Save the newest analysed frame. Raises ``ValueError`` when no board is in it."""
        with self._lock:
            a = self._analysed
        if a is None or a["ids"] is None:
            raise ValueError("No board is in view.")
        if self._order().get("pending"):
            raise ValueError("The pixel order is still being checked; try again in a moment.")
        if len(a["ids"]) < self.min_capture:
            raise ValueError(f"Only {len(a['ids'])} corners are found; {self.min_capture} are needed.")
        return self._save(a["frame"], a["ids"], a["uv"], a["cur"], auto=False)

    def _save(self, frame: Frame, ids, uv, cur: Dict[str, Any], *, auto: bool,
              view: Optional[D.View] = None) -> Optional[Dict[str, Any]]:
        """Save one frame. An automatic save of an image byte-identical to a kept one is
        skipped (``None``); a saved-by-hand one raises ``ValueError``."""
        import cv2

        image = frame.color if frame.color is not None else frame.gray
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("The frame could not be written as PNG.")
        data = png.tobytes()
        digest = hashlib.sha256(data).hexdigest()
        if any(m.get("sha256") == digest for m in self.meta.values()):
            if auto:
                cur["why_not"] = "This exact frame is already kept"
                return None
            raise ValueError("This exact frame is already saved.")
        described = view
        if described is None:
            try:
                described = D.describe(self.board_points[np.asarray(ids, int)], uv,
                                  int(image.shape[1]), int(image.shape[0]))
            except ValueError:
                described = None
        with self._lock:
            number = self._next_number
            self._next_number += 1
            name = f"{number:04d}.png"
            path = self.folder / FRAMES_DIR / name
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            view = G.View(name, np.asarray(ids, int), np.asarray(uv, float))
            self.views.append(view)
            meta = {"file": name, "sha256": digest, "bytes": len(data),
                    "width": int(image.shape[1]), "height": int(image.shape[0]),
                    "channels": 1 if image.ndim == 2 else int(image.shape[2]),
                    "corners": int(len(ids)), "ids": [int(i) for i in ids],
                    "uv": [[round(float(x), 4), round(float(y), 4)] for x, y in uv],
                    "sharpness": cur.get("sharpness"), "speed_px_s": cur.get("speed_px_s"),
                    "auto": auto, "reasons": list(cur.get("adds") or []),
                    "source_frame": int(frame.index), "t_utc": _now(),
                    "pixel_order": self._order().get("order")}
            self.meta[name] = meta
            self.live_error.mark_saved(frame.index)
            if described is not None:
                self.described[name] = described
            if cur.get("geometry"):
                self.geometry[name] = cur["geometry"]
            elif self.prov is not None:
                T = G.pose_of(self.prov.model, self.board_points, view.ids, view.uv)
                if T is not None:
                    self.geometry[name] = G.view_geometry(T, self.board_points[view.ids])
            self._last_capture_t = frame.t
            self._skip = []
            self._write_manifest()
            n = len(self.views)
        self._fit_wanted.set()                  # the fit loop decides: rough lens or a run
        if n < G.MIN_FIT_VIEWS:
            self._refresh_summary()
        return {"name": name, "corners": meta["corners"], "auto": auto}

    def delete(self, name: str) -> None:
        with self._lock:
            if name not in self.meta:
                raise KeyError(name)
            (self.folder / FRAMES_DIR / name).unlink(missing_ok=True)
            self.views = [v for v in self.views if v.name != name]
            del self.meta[name]
            self.geometry.pop(name, None)
            self.described.pop(name, None)
            self._write_manifest()
            if self.prov is not None:
                self.prov.poses.pop(name, None)
        if self.views:
            self._fit_wanted.set()
        else:
            with self._lock:
                self.prov, self.audit, self.fitted_on = None, None, 0
                self.geometry, self.lens_source, self.fit_id = {}, None, 0
            self._refresh_summary()

    def manifest(self) -> Dict[str, Any]:
        return {"schema": MANIFEST_SCHEMA, "name": self.name, "created_utc": self.created_utc,
                "updated_utc": _now(), "camera_folder": FRAMES_DIR,
                "image_size": list(self.size) if self.size else None,
                "camera_label": self.camera.get("label"), "camera": dict(self.camera),
                "pixel_order": self.source_info.get("order") or self.source_info.get("pixel_order"),
                "source": self.source_info, "detector": self.detector,
                "board": {k: v for k, v in self.values.items() if k not in ("charuco_detector",)},
                "model": self.model,
                "sessions": list(self.history),
                "frames": [self.meta[v.name] for v in self.views]}

    def _order(self) -> Dict[str, Any]:
        return dict(getattr(self.source, "order", {}) or {})

    def _write_manifest(self) -> None:
        if self._order():
            self.source_info["order"] = self._order()
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / (MANIFEST + ".tmp")
        tmp.write_text(json.dumps(self.manifest(), indent=1), encoding="utf-8")
        os.replace(tmp, self.folder / MANIFEST)

    def _resume(self) -> None:
        doc = read_manifest(self.folder)
        if doc is None:
            if (self.folder / FRAMES_DIR).exists():
                raise ValueError(f"{self.folder.name} already holds frames that are not from a "
                                 f"live session. Choose another name.")
            return
        board = {k: v for k, v in (doc.get("board") or {}).items()}
        mine = {k: v for k, v in self.values.items() if k != "charuco_detector"}
        if board != mine or doc.get("detector") != self.detector:
            raise ValueError(f"Session {self.folder.name} was captured with another board or "
                             f"detector setting. Choose another name.")
        self.created_utc = doc.get("created_utc") or self.created_utc
        self.history = [h for h in doc.get("sessions") or [] if isinstance(h, dict)]
        self.prior_mode = dict((doc.get("source") or {}).get("mode") or {})
        size = doc.get("image_size")
        self.size = tuple(size) if size else None
        top = -1
        for m in doc.get("frames") or []:
            f = self.folder / FRAMES_DIR / str(m.get("file"))
            if not f.is_file():
                continue
            ids = np.asarray(m.get("ids") or [], int)
            uv = np.asarray(m.get("uv") or [], float).reshape(-1, 2)
            if len(ids) != len(uv) or not len(ids):
                continue
            self.views.append(G.View(f.name, ids, uv))
            self.meta[f.name] = m
            if self.size:
                try:
                    self.described[f.name] = D.describe(self.board_points[ids], uv, *self.size)
                except (ValueError, IndexError):
                    pass
            stem = f.stem
            top = max(top, int(stem)) if stem.isdigit() else top
        self._next_number = top + 1

    # -- the provisional lens --------------------------------------------------------------
    def _fit_loop(self) -> None:
        while not self._stop.is_set():
            if not self._fit_wanted.wait(timeout=1.0):
                continue
            self._fit_wanted.clear()
            if self._stop.is_set():
                return
            self.refit()

    def refit(self) -> None:
        """Start a background calibration when one is due (a started session only), and, until
        the first one has finished, fit the rough lens (fit 0): the quick provisional fit from
        :data:`~.guidance.MIN_FIT_VIEWS` views, the one-focal rough lens before."""
        with self._lock:
            views = list(self.views)
            size = self.size
            source = self.lens_source
        if size is None or not views:
            return
        if self._pose_async and self.bg.wanted(len(views)):
            self.bg.start([(v.name, v.ids, v.uv) for v in views], size, self.folder / FRAMES_DIR)
        n = len(views)
        if source == "calibration" or (
                source == "rough" and n >= G.MIN_FIT_VIEWS and self.fitted_on >= G.MIN_FIT_VIEWS
                and n - self.fitted_on < FIT_EVERY):
            return
        self.fitting = True
        try:
            prov = None
            if n >= G.MIN_FIT_VIEWS:
                prov = G.fit_provisional(views, self.board_points, size[0], size[1], self.model)
            if prov is None:
                prov = G.rough_lens(views, self.board_points, size[0], size[1])
            geometry, audit = self._pose_views(prov, views, size)
            with self._lock:
                if self.lens_source == "calibration":    # a calibration finished meanwhile
                    return
                names = {v.name for v in self.views}
                self.prov = prov
                self.audit = audit
                self.geometry = {k: g for k, g in geometry.items() if k in names}
                self.fitted_on = n
                if prov is not None:
                    self.fit_id, self.lens_source = 0, "rough"
                    self.live_error.new_fit(0, prov.views, n, prov.median_px, rough=True)
        finally:
            self.fitting = False
        self._refresh_summary()

    def _pose_views(self, prov: Optional[G.Provisional], views: List[G.View], size):
        """Each view's pose and geometry with ``prov``, and the audit (from four views)."""
        geometry: Dict[str, Dict[str, Any]] = {}
        if prov is None:
            return geometry, None
        for v in views:
            T = prov.poses.get(v.name)
            if T is None:
                T = G.pose_of(prov.model, self.board_points, v.ids, v.uv)
                if T is not None:
                    prov.poses[v.name] = T
            if T is not None:
                geometry[v.name] = G.view_geometry(T, self.board_points[v.ids])
        audit = (G.audit_views(prov, views, self.spec, size[0], size[1])
                 if len(views) >= G.MIN_FIT_VIEWS else None)
        return geometry, audit

    def _on_background(self, res: BG.Result) -> None:
        """A background calibration finished: its lens becomes the live lens (fit ``res.run``)."""
        with self._lock:
            views = list(self.views)
            size = self.size
        if size is None:
            return
        prov = G.Provisional(res.model, {}, float(res.stats.get("median_px") or np.nan),
                             len(res.views))
        geometry, audit = self._pose_views(prov, views, size)
        with self._lock:
            names = {v.name for v in self.views}
            self.prov, self.audit = prov, audit
            self.geometry = {k: g for k, g in geometry.items() if k in names}
            self.fitted_on = len(res.views)
            self.fit_id, self.lens_source = res.run, "calibration"
            self.live_error.new_fit(res.run, len(res.views), len(views), prov.median_px)
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        with self._lock:
            views = list(self.views)
            size = self.size
            prov, audit, geometry = self.prov, self.audit, dict(self.geometry)
        if size is None:
            return
        shape = G.grid_shape(size[0], size[1])
        summary = G.summarize(views, size[0], size[1], prov, geometry, audit,
                              image_cells=self.mask.cell_fraction(shape), skip=list(self._skip))
        with self._lock:
            source, last = self.lens_source, self.bg.last
        for c in summary["checks"]:                     # the rough lens does not count here
            if c["id"] == "lens":
                c["label"] = "Lens from a background calibration of the kept views"
                c["ok"] = source == "calibration"
                c["value"] = None if last is None or source != "calibration" else (
                    f"#{last.run}, {len(last.views)} views, median "
                    f"{float(last.stats.get('median_px') or 0):.2f} px")
        key = G.target_key(summary["next"]["target"])
        with self._lock:
            self.summary = summary
            if key != self._hint_key:
                self._hint_key, self._hint_since = key, time.monotonic()

    def _rotate_hint(self, now: float) -> None:
        """Show the next-best suggestion when this one has not been reached for a while."""
        with self._lock:
            key, since = self._hint_key, self._hint_since
        if key is None or now - since < HINT_ROTATE_S or key.startswith(("done", "any")):
            return
        with self._lock:
            if key not in self._skip:
                self._skip.append(key)
            self._hint_since = now
        self._refresh_summary()
        with self._lock:
            stuck = self.summary is not None and \
                G.target_key(self.summary["next"]["target"]) in self._skip
            if stuck:                                   # every suggestion was skipped: start over
                self._skip = []
        if stuck:
            self._refresh_summary()

    def recheck_order(self) -> None:
        """Detect a packed byte order again on the next frames (V4L2 sources)."""
        recheck = getattr(self.source, "recheck", None)
        if recheck is None:
            raise ValueError("This source has no byte order to detect.")
        recheck()

    # -- reporting -------------------------------------------------------------------------
    def preview(self) -> Optional[bytes]:
        """The newest preview JPEG. A running session draws it on its preview thread while a
        page watches; before that, or without the thread, it is drawn here."""
        self.touch()
        self._watch_t = time.monotonic()
        if not self._preview_thread or self._preview is None:
            return self._render_preview()
        return self._preview

    def stream(self, max_fps: float = PREVIEW_FPS):
        """Preview JPEGs as they are drawn, at most ``max_fps`` a second, until the session
        stops. Each one counts as watching and as a lease touch, so a stream keeps the session
        alive only while a client reads it."""
        seq, gap = -1, 1.0 / max(float(max_fps), 1.0)
        while not self._stop.is_set():
            self.touch()
            self._watch_t = time.monotonic()
            with self._preview_cv:
                if self._preview_seq == seq:
                    self._preview_cv.wait(timeout=0.5)
            with self._lock:
                jpg, now_seq = self._preview, self._preview_seq
            if not jpg or now_seq == seq:               # nothing new yet: wait, never spin
                self._stop.wait(0.05)
                continue
            seq = now_seq
            yield jpg
            self._stop.wait(gap)

    def status(self) -> Dict[str, Any]:
        self.touch()
        self._rotate_hint(time.monotonic())
        with self._lock:
            a = self._analysed
            cur = dict(a["cur"]) if a else None
            prov = self.prov
            lens = None if prov is None else {
                "source": self.lens_source, "fit": self.fit_id,
                "model": str(getattr(prov.model, "name", self.model)),
                "median_px": prov.median_px, "views": prov.views, "fitted_on": self.fitted_on,
                "params": {n: float(v) for n, v in zip(type(prov.model).param_names,
                                                       np.asarray(prov.model.params, float))}}
            frames = [{"name": v.name, "corners": len(v.ids), "auto": self.meta[v.name].get("auto"),
                       "sharpness": self.meta[v.name].get("sharpness"),
                       "reasons": list(self.meta[v.name].get("reasons") or []),
                       "geometry": self.geometry.get(v.name)} for v in self.views]
            summary = self.summary
            fit_id = self.fit_id if prov is not None else None
            fe = self._frame_error
            kept = [self.described[v.name] for v in self.views if v.name in self.described]
        if fe is not None:
            fe = dict(fe, in_sample=self.live_error.is_saved(fe["frame"]))
            if fe["in_sample"]:
                fe["held_out"] = False
        live_error = {"fit": fit_id, "fit_views": None if prov is None else prov.views,
                      "rough": fit_id == 0,
                      "this_frame": fe, "held_out": self.live_error.window(time.monotonic()),
                      "history": self.live_error.history(),
                      "gain": RES_GAIN, "ok_px": RES_OK_PX, "bad_px": RES_BAD_PX,
                      "min_fit_views": G.MIN_FIT_VIEWS}
        s = self._stats
        elapsed = max(time.monotonic() - s["started"], 1e-6)
        return {"id": self.id, "name": self.name, "state": self.state, "error": self.error,
                "folder": str(self.folder), "save_in": str(self.folder.parent),
                "camera": dict(self.camera), "sessions": len(self.history),
                "source": self.source_info, "size": list(self.size) if self.size else None,
                "detector": self.detector, "model": self.model, "auto": self.auto,
                "board": {k: v for k, v in self.values.items()},
                "stats": {"frames": s["frames"], "analysed": s["analysed"],
                          "dropped": s["dropped"], "fps": s["fps"],
                          "mean_fps": s["frames"] / elapsed,
                          "latency_ms": s["latency_ms"], "analysis_ms": s["analysis_ms"],
                          "pose_ms": s["pose_ms"],
                          "preview_seq": self._preview_seq},
                "pixel_check": self._order_check,
                "pixel_order": dict(getattr(self.source, "order", {}) or {}) or None,
                "current": cur, "frames": frames, "lens": lens, "fitting": self.fitting,
                "guidance": summary, "min_capture": self.min_capture, "live_error": live_error,
                "background": self.bg.status(),
                "keep_rule": {"max_frames": MAX_FRAMES, "min_corners": AUTO_MIN_CORNERS,
                              "cooldown_s": AUTO_COOLDOWN_S,
                              "progress": D.pose_progress(kept)}}


def new_session_id() -> str:
    return hashlib.sha256(f"{time.time_ns()}-{os.getpid()}".encode()).hexdigest()[:12]


def default_save_in(work_root: Path) -> Path:
    """Where sessions are saved when the user chose no folder: ``<work root>/Intrinsics``."""
    return Path(work_root) / "Intrinsics"


def session_folder(save_in: Path, name: str) -> Path:
    """``<save in>/<name>``, with ``name`` checked as a folder name."""
    from ..jobs import folder_name

    return Path(save_in) / folder_name(name)


def read_manifest(folder: Path) -> Optional[Dict[str, Any]]:
    """The live-session manifest in ``folder``, ``None`` when there is none.
    Raises ``ValueError`` for one that cannot be read or is of another kind."""
    path = Path(folder) / MANIFEST
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"The manifest of {Path(folder).name} cannot be read: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{Path(folder).name} holds another kind of manifest.")
    return doc


def describe(folder: Path, doc: Dict[str, Any]) -> Dict[str, Any]:
    """What a page shows of a saved session: where it is, its frames and its camera."""
    cam = doc.get("camera") or {}
    src = doc.get("source") or {}
    return {"name": Path(folder).name, "folder": str(folder), "save_in": str(Path(folder).parent),
            "frames": len(doc.get("frames") or []), "updated_utc": doc.get("updated_utc"),
            "image_size": doc.get("image_size"), "model": doc.get("model"),
            "camera_label": cam.get("label", doc.get("camera_label")),
            "device": cam.get("device") or src.get("id"), "by_path": cam.get("by_path"),
            "mode": src.get("mode"), "sessions": len(doc.get("sessions") or [])}


def manifests(save_in: Path) -> List[Dict[str, Any]]:
    """The live sessions saved directly in ``save_in`` (see :func:`describe`)."""
    base = Path(save_in)
    out = []
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return []
    for d in entries:
        try:
            doc = read_manifest(d)
        except (OSError, ValueError):
            continue
        if doc is not None:
            out.append(describe(d, doc))
    return out
