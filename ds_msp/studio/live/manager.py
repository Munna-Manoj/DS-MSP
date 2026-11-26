"""The live sessions of one Studio: which sources exist, starting, finding and stopping
sessions, and handing a captured folder to the normal rig job.

At most one session runs at a time: a camera is one physical device, and a second reader would
only take frames from the first. Sources are named, never given as free paths: a V4L2 camera by
its ``/dev/videoN`` path (checked against the pattern and against the devices this computer
lists), a replay folder by ``replay:<k>``, the k-th folder Studio was started with
(``ds-msp studio --live-replay DIR``).
"""
from __future__ import annotations

import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import sources as S
from .session import FRAMES_DIR, LiveSession, manifests, new_session_id, session_folder


class LiveError(ValueError):
    """A request about live capture cannot be done; the message is shown to the user."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


#: Lens models a live session may name for its calibration.
MODELS = ("kb", "eucm", "ds", "ucm", "radtan")


class LiveManager:
    """Live capture for a Studio whose results are written under ``work_root``."""

    def __init__(self, work_root: Path, *, replay: Sequence[str] = (),
                 profiles: Optional[str] = None,
                 v4l2: Optional[Callable[[], bool]] = None,
                 devices: Optional[Callable[[Sequence[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
                 probe: Optional[Callable[..., Dict[str, Any]]] = None):
        self.work_root = Path(work_root)
        self.replay = [Path(p).expanduser().resolve() for p in replay]
        self.profiles_file = profiles
        self._v4l2 = v4l2 or S.v4l2_available
        self._devices = devices or S.list_devices
        self._probe = probe or S.probe
        self._probed: Dict[str, Dict[str, Any]] = {}
        self._sessions: Dict[str, LiveSession] = {}
        self._lock = threading.Lock()

    # -- what exists -----------------------------------------------------------------------
    def _profiles(self):
        try:
            return S.load_profiles(self.profiles_file), None
        except ValueError as exc:
            return [], str(exc)

    def capability(self) -> Dict[str, Any]:
        v4l2 = bool(self._v4l2())
        profiles, error = self._profiles()
        return {"available": v4l2 or bool(self.replay), "v4l2": v4l2,
                "replay": [{"id": f"replay:{k}", "name": p.name,
                            "images": len(S.folder_images(p))} for k, p in enumerate(self.replay)],
                "profiles": {"file": S.profiles_path(self.profiles_file).name,
                             "count": len(profiles), "error": error},
                "sessions": manifests(self.work_root)}

    def devices(self) -> List[Dict[str, Any]]:
        profiles, _ = self._profiles()
        out = []
        mine = self.running()
        held = mine.source_info.get("id") if mine is not None else None
        if self._v4l2():
            for d in self._devices(profiles):
                tried = self._probed.get(d["path"])
                out.append({**d, "id": d["path"], "kind": "v4l2", "in_session": d["path"] == held,
                            "probe": tried})
        for k, p in enumerate(self.replay):
            out.append({"id": f"replay:{k}", "kind": "replay", "name": p.name,
                        "path": None, "modes": [], "current": None, "capture": True,
                        "busy": [], "profile": None, "images": len(S.folder_images(p))})
        return out

    def probe(self, device: str) -> Dict[str, Any]:
        """Open a listed, idle capture device briefly and say whether it delivers frames."""
        if not isinstance(device, str) or not S.DEVICE_PATH.fullmatch(device):
            raise LiveError("A camera is chosen by its /dev/videoN path.")
        if not self._v4l2():
            raise LiveError("This computer cannot read V4L2 cameras.", 409)
        with self._lock:
            mine = self.running()
            if mine is not None and mine.source_info.get("id") == device:
                raise LiveError(f"{device} is in use by the running live session.", 409)
            profiles, _ = self._profiles()
            dev = {d["path"]: d for d in self._devices(profiles)}.get(device)
            if dev is None:
                raise LiveError(f"{device} is not a camera on this computer.")
            if dev.get("capture") is False:
                raise LiveError(f"{device} does not capture video.")
            if dev.get("busy"):
                raise LiveError(f"{device} is in use by process "
                                f"{', '.join(map(str, dev['busy']))}.", 409)
            cur = S.Mode(**dev["current"]) if dev.get("current") else None
            prof = S.profile_for(profiles, dev, cur)
            result = self._probe(device, stride=cur.stride if cur else None,
                                 profile_order=(prof or {}).get("pixel_order"))
            self._probed[device] = result
            return result

    # -- sessions --------------------------------------------------------------------------
    def get(self, sid: str) -> LiveSession:
        try:
            return self._sessions[str(sid)]
        except KeyError:
            raise LiveError("unknown live session", 404) from None

    def running(self) -> Optional[LiveSession]:
        return next((s for s in self._sessions.values() if s.running), None)

    def _source(self, body: Dict[str, Any]):
        device = body.get("device")
        if not isinstance(device, str) or not device:
            raise LiveError("Choose a camera.")
        color = bool(body.get("color", False))
        if device.startswith("replay:"):
            k = device[len("replay:"):]
            if not k.isdigit() or int(k) >= len(self.replay):
                raise LiveError("unknown replay source")
            folder = self.replay[int(k)]
            hold = float(body.get("hold_s", 1.5))
            src = S.ReplaySource(folder, fps=float(body.get("fps", 10.0)),
                                 hold_s=min(max(hold, 0.2), 10.0), color=color)
            return src, {"kind": "replay", "id": device, "name": folder.name, "hold_s": src.hold_s}
        if not S.DEVICE_PATH.fullmatch(device):
            raise LiveError("A camera is chosen by its /dev/videoN path.")
        if not self._v4l2():
            raise LiveError("This computer cannot read V4L2 cameras.", 409)
        profiles, _ = self._profiles()
        listed = {d["path"]: d for d in self._devices(profiles)}
        dev = listed.get(device)
        if dev is None:
            raise LiveError(f"{device} is not a camera on this computer.")
        if dev.get("capture") is False:
            raise LiveError(f"{device} does not capture video.")
        if dev.get("busy"):
            raise LiveError(f"{device} is in use by process {', '.join(map(str, dev['busy']))}.", 409)
        mode = None
        want = body.get("mode")
        if want:
            try:
                mode = S.Mode(str(want["fourcc"]), int(want["width"]), int(want["height"]),
                              float(want["fps"]) if want.get("fps") else None)
            except (KeyError, TypeError, ValueError):
                raise LiveError("bad camera mode") from None
            known = [S.Mode(**m) for m in dev.get("modes") or []]
            if known and not any((m.fourcc, m.width, m.height) == (mode.fourcc, mode.width, mode.height)
                                 and (mode.fps is None or m.fps is None or abs(m.fps - mode.fps) < 0.01)
                                 for m in known):
                raise LiveError(f"{device} does not list the mode {mode.label()}.")
        cur = S.Mode(**dev["current"]) if dev.get("current") else None
        in_use = mode or cur
        prof = S.profile_for(profiles, dev, in_use)
        order = str(body.get("pixel_order") or "auto")
        if order not in S.PIXEL_ORDERS:
            raise LiveError(f"pixel order must be one of {', '.join(S.PIXEL_ORDERS)}")
        if prof is not None and prof.get("color") is not None and "color" not in body:
            color = bool(prof["color"])
        stride = cur.stride if cur is not None and in_use is not None and \
            (cur.width, cur.height, cur.fourcc) == (in_use.width, in_use.height, in_use.fourcc) else None
        src = S.V4L2Source(device, mode, pixel_order=order, color=color,
                           profile_order=(prof or {}).get("pixel_order"), stride=stride)
        info = {"kind": "v4l2", "id": device, "name": dev.get("name"),
                "mode": None if mode is None else asdict(mode), "pixel_order": order,
                "profile": None if prof is None else {"pixel_order": prof.get("pixel_order"),
                                                      "note": prof.get("note")}}
        return src, info

    def start(self, body: Dict[str, Any]) -> LiveSession:
        """Start a session: ``device``, ``name``, board ``values``, and optionally ``mode``,
        ``pixel_order``, ``color``, ``model`` and ``auto``."""
        with self._lock:
            if self.running() is not None:
                raise LiveError("A live session is already running. Stop it first.", 409)
            model = str(body.get("model") or "kb").lower()
            if model not in MODELS:
                raise LiveError(f"lens model must be one of {', '.join(MODELS)}")
            try:
                folder = session_folder(self.work_root, str(body.get("name") or ""))
            except ValueError as exc:
                raise LiveError(str(exc)) from None
            src, info = self._source(body)
            try:
                session = LiveSession(new_session_id(), folder.name, src, folder,
                                      dict(body.get("values") or {}), model=model,
                                      auto=bool(body.get("auto", True)), source_info=info)
            except ValueError as exc:
                raise LiveError(str(exc)) from None
            try:
                session.start()
            except S.SourceError as exc:
                raise LiveError(str(exc), 409) from None
            if isinstance(src, S.V4L2Source):
                session.source_info["decode"] = src.decode
                session.source_info["mode"] = asdict(src.mode)
            elif isinstance(src, S.ReplaySource):
                session.source_info["mode"] = asdict(src.mode)
            session._write_manifest()
            self._sessions[session.id] = session
            return session

    def stop(self, sid: str) -> LiveSession:
        s = self.get(sid)
        s.stop()
        return s

    def shutdown(self) -> None:
        for s in list(self._sessions.values()):
            s.stop()

    def calibrate(self, sid: str, jobs, root: int, name: str, model: Optional[str] = None):
        """Stop the session and start the normal one-camera rig job on its frames folder."""
        from .. import lineup

        s = self.get(sid)
        s.stop()
        if len(s.views) < 3:
            raise LiveError("Save at least 3 views before calibrating.")
        model = str(model or s.model).lower()
        if model not in MODELS:
            raise LiveError(f"lens model must be one of {', '.join(MODELS)}")
        try:
            staged = lineup.stage(s.folder, [FRAMES_DIR], self.work_root)
        except ValueError as exc:
            raise LiveError(str(exc)) from None
        values = {**s.values, "root_path": str(staged), "number_camera": 1,
                  "camera_models": [model]}
        return jobs.submit(root, name, values)
