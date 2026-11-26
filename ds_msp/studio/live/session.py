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

from . import guidance as G
from .sources import Frame, FrameSource, SourceError, packed_order_suspect

MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "ds_msp.live_capture.v1"
FRAMES_DIR = "frames"
#: Seconds without a status or preview request after which a session stops.
LEASE_S = 20.0
#: Seconds between two automatic captures, at least.
AUTO_COOLDOWN_S = 1.2
#: Seconds the board must stay still before an automatic capture.
STEADY_FOR_S = 0.4
#: Saved views after which the provisional lens is fitted again.
FIT_EVERY = 3
#: Preview width (px), at most.
PREVIEW_W = 960
#: Board form keys a session takes (the rest of a calibration's settings are not needed here).
BOARD_KEYS = ("number_x_square", "number_y_square", "length_square", "length_marker",
              "square_size", "charuco_detector", "charuco_legacy")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        self.prov: Optional[G.Provisional] = None
        self.audit: Optional[Dict[str, Any]] = None
        self.summary: Optional[Dict[str, Any]] = None
        self.fitted_on = 0
        self.fitting = False
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._fit_wanted = threading.Event()
        self._new_frame = threading.Condition()
        self._latest: Optional[Frame] = None
        self._analysed: Optional[Dict[str, Any]] = None
        self._preview: Optional[bytes] = None
        self._preview_seq = 0
        self._last_poll = time.monotonic()
        self._last_capture_t = 0.0
        self._steady_since: Optional[float] = None
        self._prev_det: Optional[Dict[str, Any]] = None
        self._stats = {"frames": 0, "analysed": 0, "dropped": 0, "fps": None, "latency_ms": None,
                       "analysis_ms": None, "started": time.monotonic()}
        self._last_frame_t: Optional[float] = None
        self._sharp: List[float] = []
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
        for target, label in ((self._read_loop, "read"), (self._analyse_loop, "analyse"),
                              (self._fit_loop, "fit"), (self._lease_loop, "lease")):
            t = threading.Thread(target=target, name=f"dsmsp-live-{label}", daemon=True)
            t.start()
            self._threads.append(t)
        if len(self.views) >= G.MIN_FIT_VIEWS:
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
        with self._new_frame:
            self._new_frame.notify_all()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=5.0)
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
        cur: Dict[str, Any] = {"frame": frame.index, "corners": 0, "sharpness": None,
                               "motion_px": None, "speed_px_s": None, "steady": False,
                               "sharp": None, "adds": [], "duplicate_of": None, "geometry": None,
                               "capturable": False, "why_not": None}
        ids = uv = None
        if det is not None:
            ids, uv = det
            cur["corners"] = int(len(ids))
            cur["sharpness"] = G.sharpness(gray, uv)
            prev = self._prev_det
            if prev is not None:
                m = G.motion(prev["ids"], prev["uv"], ids, uv)
                dt = max(frame.t - prev["t"], 1e-3)
                cur["motion_px"] = m
                cur["speed_px_s"] = None if m is None else m / dt
            diag = float(np.hypot(w, h))
            still = cur["speed_px_s"] is not None and cur["speed_px_s"] <= max(5.0, 0.004 * diag)
            if still:
                self._steady_since = self._steady_since or frame.t
            else:
                self._steady_since = None
            cur["steady"] = bool(still and frame.t - (self._steady_since or frame.t) >= STEADY_FOR_S)
            with self._lock:
                views = list(self.views)
                ref = float(np.median(self._sharp)) if len(self._sharp) >= 3 else None
                prov = self.prov
            cur["sharp"] = bool(ref is None or (cur["sharpness"] or 0) >= 0.5 * ref)
            self._prev_det = {"ids": ids, "uv": uv, "t": frame.t}
            if self._order().get("pending"):
                cur["why_not"] = "checking the pixel order"
            elif len(ids) < self.min_capture:
                cur["why_not"] = f"needs {self.min_capture} corners"
            elif not cur["steady"]:
                cur["why_not"] = "hold the board still"
            elif not cur["sharp"]:
                cur["why_not"] = "blurred"
            else:
                geo = None
                if prov is not None:
                    T = G.pose_of(prov.model, self.board_points, ids, uv)
                    geo = None if T is None else G.view_geometry(T, self.board_points[ids])
                cur["geometry"] = geo
                cur["duplicate_of"] = G.near_duplicate(ids, uv, views, w, h, geo=geo,
                                                       geometry=self.geometry)
                cur["adds"] = G.adds_coverage(uv, geo, views, self.geometry, w, h, prov)
                cur["capturable"] = True
                if cur["duplicate_of"]:
                    cur["why_not"] = f"repeats {cur['duplicate_of']}"
                elif not cur["adds"]:
                    cur["why_not"] = "adds nothing new"
        else:
            self._prev_det = None
            self._steady_since = None
            cur["why_not"] = "no board found"
        with self._lock:
            self._analysed = {"frame": frame, "ids": ids, "uv": uv, "cur": cur}
        self._preview = self._draw(frame, ids, uv)
        self._preview_seq += 1
        s = self._stats
        s["analysed"] += 1
        s["analysis_ms"] = 1000.0 * (time.monotonic() - t0)
        s["latency_ms"] = 1000.0 * (time.monotonic() - frame.t)
        if (self.auto and cur["capturable"] and cur["adds"] and not cur["duplicate_of"]
                and frame.t - self._last_capture_t >= AUTO_COOLDOWN_S):
            self._save(frame, ids, uv, cur, auto=True)

    def _draw(self, frame: Frame, ids, uv) -> bytes:
        import cv2

        img = frame.color if frame.color is not None else cv2.cvtColor(frame.gray, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        scale = min(1.0, PREVIEW_W / float(w))
        small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1.0 else img.copy()
        if uv is not None:
            pts = np.asarray(uv, float) * scale
            hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
            cv2.polylines(small, [hull], True, (80, 200, 255), 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(small, (int(round(p[0])), int(round(p[1]))), 3, (60, 220, 60), -1,
                           cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes() if ok else b""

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

    def _save(self, frame: Frame, ids, uv, cur: Dict[str, Any], *, auto: bool) -> Dict[str, Any]:
        import cv2

        image = frame.color if frame.color is not None else frame.gray
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("The frame could not be written as PNG.")
        data = png.tobytes()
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
            meta = {"file": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                    "width": int(image.shape[1]), "height": int(image.shape[0]),
                    "channels": 1 if image.ndim == 2 else int(image.shape[2]),
                    "corners": int(len(ids)), "ids": [int(i) for i in ids],
                    "uv": [[round(float(x), 4), round(float(y), 4)] for x, y in uv],
                    "sharpness": cur.get("sharpness"), "speed_px_s": cur.get("speed_px_s"),
                    "auto": auto, "reasons": list(cur.get("adds") or []),
                    "source_frame": int(frame.index), "t_utc": _now(),
                    "pixel_order": self._order().get("order")}
            self.meta[name] = meta
            if cur.get("sharpness"):
                self._sharp.append(float(cur["sharpness"]))
            if cur.get("geometry"):
                self.geometry[name] = cur["geometry"]
            elif self.prov is not None:
                T = G.pose_of(self.prov.model, self.board_points, view.ids, view.uv)
                if T is not None:
                    self.geometry[name] = G.view_geometry(T, self.board_points[view.ids])
            self._last_capture_t = frame.t
            self._write_manifest()
            n = len(self.views)
        if n >= G.MIN_FIT_VIEWS and (self.prov is None or n - self.fitted_on >= FIT_EVERY):
            self._fit_wanted.set()
        else:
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
            self._sharp = [m["sharpness"] for m in self.meta.values() if m.get("sharpness")]
            self._write_manifest()
            if self.prov is not None:
                self.prov.poses.pop(name, None)
        if len(self.views) >= G.MIN_FIT_VIEWS:
            self._fit_wanted.set()
        else:
            with self._lock:
                self.prov, self.audit, self.fitted_on = None, None, 0
                self.geometry = {}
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
            if m.get("sharpness"):
                self._sharp.append(float(m["sharpness"]))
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
        """Fit the provisional lens to the saved views, pose every view, run the audit."""
        with self._lock:
            views = list(self.views)
            size = self.size
        if size is None or len(views) < G.MIN_FIT_VIEWS:
            return
        self.fitting = True
        try:
            prov = G.fit_provisional(views, self.board_points, size[0], size[1], self.model)
            geometry: Dict[str, Dict[str, Any]] = {}
            audit = None
            if prov is not None:
                for v in views:
                    T = prov.poses.get(v.name)
                    if T is None:
                        T = G.pose_of(prov.model, self.board_points, v.ids, v.uv)
                        if T is not None:
                            prov.poses[v.name] = T
                    if T is not None:
                        geometry[v.name] = G.view_geometry(T, self.board_points[v.ids])
                audit = G.audit_views(prov, views, self.spec, size[0], size[1])
            with self._lock:
                names = {v.name for v in self.views}
                self.prov = prov
                self.audit = audit
                self.geometry = {k: g for k, g in geometry.items() if k in names}
                self.fitted_on = len(views)
        finally:
            self.fitting = False
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        with self._lock:
            views = list(self.views)
            size = self.size
            prov, audit, geometry = self.prov, self.audit, dict(self.geometry)
        if size is None:
            return
        summary = G.summarize(views, size[0], size[1], prov, geometry, audit)
        with self._lock:
            self.summary = summary

    def recheck_order(self) -> None:
        """Detect a packed byte order again on the next frames (V4L2 sources)."""
        recheck = getattr(self.source, "recheck", None)
        if recheck is None:
            raise ValueError("This source has no byte order to detect.")
        recheck()

    # -- reporting -------------------------------------------------------------------------
    def preview(self) -> Optional[bytes]:
        self.touch()
        return self._preview

    def status(self) -> Dict[str, Any]:
        self.touch()
        with self._lock:
            a = self._analysed
            cur = dict(a["cur"]) if a else None
            prov = self.prov
            lens = None if prov is None else {
                "model": str(getattr(prov.model, "name", self.model)),
                "median_px": prov.median_px, "views": prov.views, "fitted_on": self.fitted_on,
                "params": {n: float(v) for n, v in zip(type(prov.model).param_names,
                                                       np.asarray(prov.model.params, float))}}
            frames = [{"name": v.name, "corners": len(v.ids), "auto": self.meta[v.name].get("auto"),
                       "sharpness": self.meta[v.name].get("sharpness"),
                       "geometry": self.geometry.get(v.name)} for v in self.views]
            summary = self.summary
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
                          "preview_seq": self._preview_seq},
                "pixel_check": self._order_check,
                "pixel_order": dict(getattr(self.source, "order", {}) or {}) or None,
                "current": cur, "frames": frames, "lens": lens, "fitting": self.fitting,
                "guidance": summary, "min_capture": self.min_capture}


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
