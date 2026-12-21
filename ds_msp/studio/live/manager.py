"""The live sessions of one Studio: which sources exist, starting, finding and stopping
sessions, and handing a captured folder to the normal rig job.

At most one session runs at a time: a camera is one physical device, and a second reader would
only take frames from the first. Sources are named, never given as free paths: a V4L2 camera by
its ``/dev/videoN`` path (checked against the pattern and against the devices this computer
lists), a replay folder by ``replay:<k>``, the k-th folder Studio was started with
(``ds-msp studio --live-replay DIR``).

A session is saved in ``<save_in>/<name>``: ``save_in`` is a folder the user chose (it must
exist), ``<work root>/Intrinsics`` when none is given. A device path is not a camera: after a
restart or a replug another camera can get the same ``/dev/videoN``. So a session records the
label the user gave the camera and the ``/dev/v4l/by-path`` port it was on, an existing folder is
never added to unless ``resume`` is asked for, and a continued session must be the same camera
label, mode and size; a different device or port also needs ``confirm_moved``.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import sources as S
from .session import (FRAMES_DIR, LiveSession, default_save_in, describe, manifests,
                      new_session_id, read_manifest, session_folder)


class LiveError(ValueError):
    """A request about live capture cannot be done; the message is shown to the user."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


#: Lens models a live session may name for its calibration.
MODELS = ("kb", "eucm", "ds", "ucm", "radtan")
#: Characters a camera label may have, at most.
LABEL_MAX = 80
#: The file written next to a calibration result of a live session: which camera and capture.
CAPTURE_SOURCE = "capture_source.json"


def camera_label(value: Any) -> str:
    """The camera label the user typed, checked: required, printable, at most :data:`LABEL_MAX`."""
    text = " ".join(str(value or "").split())
    if not text:
        raise LiveError("Give the camera a label, such as the name written on it: the device "
                        "path does not say which camera it is.")
    if len(text) > LABEL_MAX or not text.isprintable():
        raise LiveError(f"A camera label is printable text of up to {LABEL_MAX} characters.")
    return text


class LiveManager:
    """Live capture for a Studio whose results are written under ``work_root``."""

    def __init__(self, work_root: Path, *, replay: Sequence[str] = (),
                 profiles: Optional[str] = None,
                 v4l2: Optional[Callable[[], bool]] = None,
                 devices: Optional[Callable[[Sequence[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
                 probe: Optional[Callable[..., Dict[str, Any]]] = None,
                 by_path: Optional[Callable[[str], Optional[str]]] = None,
                 index: Optional[Callable[[], bool]] = None,
                 scan: Optional[Callable[..., List[Dict[str, Any]]]] = None,
                 opener: Optional[Callable[..., Any]] = None):
        self.work_root = Path(work_root)
        self.default_save_in = default_save_in(self.work_root)
        #: Folders sessions were saved in during this Studio run, the default first.
        self.save_dirs: List[Path] = [self.default_save_in]
        self._by_path = by_path or S.by_path
        self.replay = [Path(p).expanduser().resolve() for p in replay]
        self.profiles_file = profiles
        self._v4l2 = v4l2 or S.v4l2_available
        self._devices = devices or S.list_devices
        self._probe = probe or S.probe
        self._index = index or S.index_available
        self._route = (lambda: "index") if index is not None else S.index_route
        self._scan = scan or S.scan_indices
        self._opener = opener                      # tests: a fake cv2.VideoCapture
        #: Cameras found by number in the last scan (``None``: not scanned yet).
        self._found: Optional[List[Dict[str, Any]]] = None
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
        index = bool(self._index())
        profiles, error = self._profiles()
        return {"available": True, "v4l2": v4l2, "index": index, "folders": True,
                "platform": sys.platform, "v4l2_platform": sys.platform.startswith("linux"),
                "scanned": self._found is not None,
                "replay": [{"id": f"replay:{k}", "name": p.name,
                            "images": len(S.folder_images(p))} for k, p in enumerate(self.replay)],
                "profiles": {"file": S.profiles_path(self.profiles_file).name,
                             "count": len(profiles), "error": error},
                "default_save_in": str(self.default_save_in),
                "sessions": self.sessions(),
                "current": self.current()}

    def current(self) -> Optional[Dict[str, Any]]:
        """The session a reopened Live page should show: the running one, else the one started
        last in this run (stopped or failed), so a page reload never loses its session."""
        s = self.running() or next(reversed(list(self._sessions.values())), None)
        if s is None:
            return None
        return {"id": s.id, "name": s.name, "state": s.state, "running": s.running}

    def sessions(self) -> List[Dict[str, Any]]:
        """The saved sessions in every folder used during this run, and in the default one."""
        out: List[Dict[str, Any]] = []
        for d in self.save_dirs:
            out += manifests(d)
        return out

    def save_in(self, value: Any) -> Path:
        """The folder a session or result is saved in: an existing folder given by its full
        path, or the default when ``value`` is empty."""
        if value in (None, ""):
            return self.default_save_in
        text = str(value)
        if not os.path.isabs(os.path.expanduser(text)):
            raise LiveError("Give the folder to save in as a full path.")
        folder = Path(text).expanduser().resolve()
        if folder == self.default_save_in.resolve():
            return self.default_save_in                 # made on the first start
        if not folder.is_dir():
            raise LiveError(f"There is no folder {folder}. Choose an existing folder.", 404)
        return folder

    def existing(self, save_in: Any, name: Any) -> Dict[str, Any]:
        """Whether ``<save_in>/<name>`` exists, and what it holds when it is a live session."""
        base = self.save_in(save_in)
        try:
            folder = session_folder(base, str(name or ""))
        except ValueError as exc:
            raise LiveError(str(exc)) from None
        out: Dict[str, Any] = {"folder": str(folder), "save_in": str(base),
                               "exists": folder.exists(), "session": None, "problem": None}
        if folder.exists():
            try:
                doc = read_manifest(folder)
            except ValueError as exc:
                out["problem"] = str(exc)
            else:
                if doc is None:
                    out["problem"] = f"{folder.name} is not a live capture session."
                else:
                    out["session"] = describe(folder, doc)
        return out

    def devices(self) -> List[Dict[str, Any]]:
        profiles, _ = self._profiles()
        out = []
        mine = self.running()
        held = mine.source_info.get("id") if mine is not None else None
        if self._v4l2():
            for d in self._devices(profiles):
                tried = self._probed.get(d["path"])
                out.append({**d, "id": d["path"], "kind": "v4l2", "in_session": d["path"] == held,
                            "probe": tried, "by_path": self._by_path(d["path"])})
        for c in self._found or []:
            cid = f"index:{c['index']}"
            out.append({"id": cid, "kind": "index", "name": f"Camera {c['index']}", "path": None,
                        "modes": [], "current": {"fourcc": "", "width": c["width"],
                                                 "height": c["height"], "fps": c.get("fps")},
                        "capture": True, "busy": [], "profile": None, "by_path": None,
                        "in_session": cid == held, "backend": c.get("backend")})
        for k, p in enumerate(self.replay):
            out.append({"id": f"replay:{k}", "kind": "replay", "name": p.name,
                        "path": None, "modes": [], "current": None, "capture": True,
                        "busy": [], "profile": None, "images": len(S.folder_images(p)),
                        "by_path": None})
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

    def scan(self) -> List[Dict[str, Any]]:
        """Find cameras by number: open 0..MAX_INDEX-1 briefly, one at a time. A number the
        running session reads is not opened, and stays listed."""
        if not self._index():
            raise LiveError("This computer's OpenCV has no camera backend for this platform.", 409)
        with self._lock:
            mine = self.running()
            held = mine.source_info.get("id") if mine is not None else None
            skip = [int(held[6:])] if isinstance(held, str) and held.startswith("index:") else []
            found = self._scan(S.MAX_INDEX, skip=skip, opener=self._opener)
            kept = [c for c in (self._found or []) if c["index"] in skip]
            self._found = sorted(found + kept, key=lambda c: c["index"])
        return self.devices()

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
        if device == "folder":
            # ``_folder`` is set by the server after checking the path lies under a root.
            checked = body.get("_folder")
            if not isinstance(checked, str) or not checked:
                raise LiveError("Choose a folder of images.")
            folder = Path(checked)
            if not folder.is_dir():
                raise LiveError(f"There is no folder {folder}.", 404)
            n = len(S.folder_images(folder))
            if n == 0:
                raise LiveError(f"{folder.name} holds no photos that can be read.")
            hold = float(body.get("hold_s", 1.5))
            src = S.ReplaySource(folder, fps=float(body.get("fps", 10.0)),
                                 hold_s=min(max(hold, 0.2), 10.0), color=color)
            return src, {"kind": "replay", "id": f"folder:{folder}", "name": folder.name,
                         "hold_s": src.hold_s, "images": n}
        m = S.INDEX_ID.fullmatch(device)
        if m and self._route() == "v4l2":
            # Linux: camera N is /dev/videoN, checked and read like any listed V4L2 device.
            device = f"/dev/video{m.group(1)}"
            body = {**body, "device": device}
            m = None
        if m:
            if not self._index():
                raise LiveError("This computer's OpenCV has no camera backend for this platform.", 409)
            size = None
            want = body.get("size")
            if want:
                try:
                    size = (int(want[0]), int(want[1]))
                except (TypeError, ValueError, IndexError):
                    raise LiveError("bad camera size") from None
                if not (16 <= size[0] <= 16384 and 16 <= size[1] <= 16384):
                    raise LiveError("bad camera size")
            src = S.IndexSource(int(m.group(1)), size, color=color, opener=self._opener)
            return src, {"kind": "index", "id": device, "name": f"Camera {m.group(1)}",
                         "size": None if size is None else list(size)}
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
            raise LiveError("Choose a listed camera, a camera by number or a folder of images.")
        if not self._v4l2():
            raise LiveError("This computer cannot read V4L2 cameras (they are read on Linux "
                            "only); choose a camera by number.", 409)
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
        """Start a session: ``device``, ``name``, ``camera_label``, board ``values``, and
        optionally ``save_in``, ``resume``, ``confirm_moved``, ``mode``, ``pixel_order``,
        ``color``, ``model`` and ``auto``."""
        with self._lock:
            if self.running() is not None:
                raise LiveError("A live session is already running. Stop it first.", 409)
            model = str(body.get("model") or "kb").lower()
            if model not in MODELS:
                raise LiveError(f"lens model must be one of {', '.join(MODELS)}")
            base = self.save_in(body.get("save_in"))
            try:
                folder = session_folder(base, str(body.get("name") or ""))
            except ValueError as exc:
                raise LiveError(str(exc)) from None
            src, info = self._source(body)
            label = camera_label(body.get("camera_label"))
            device = str(info["id"])
            port = self._by_path(device) if info.get("kind") == "v4l2" else None
            resume = body.get("resume") is True
            moved = self._check_folder(folder, base, resume, label, device, port,
                                       body.get("confirm_moved") is True)
            try:
                session = LiveSession(new_session_id(), folder.name, src, folder,
                                      dict(body.get("values") or {}), model=model,
                                      auto=bool(body.get("auto", True)), source_info=info,
                                      camera={"label": label, "device": device, "by_path": port},
                                      moved=moved)
            except ValueError as exc:
                raise LiveError(str(exc)) from None
            try:
                session.start()
            except S.SourceError as exc:
                raise LiveError(str(exc), 409) from None
            if isinstance(src, S.V4L2Source):
                session.source_info["decode"] = src.decode
                session.source_info["mode"] = asdict(src.mode)
            elif isinstance(src, (S.ReplaySource, S.IndexSource)):
                session.source_info["mode"] = asdict(src.mode)
                if isinstance(src, S.ReplaySource):
                    session.source_info["left_out"] = src.notes
                if isinstance(src, S.IndexSource):
                    session.source_info["backend"] = src.backend
            session._write_manifest()
            self._sessions[session.id] = session
            if base not in self.save_dirs:
                self.save_dirs.append(base)
            return session

    @staticmethod
    def _check_folder(folder: Path, base: Path, resume: bool, label: str, device: str,
                      port: Optional[str], confirm_moved: bool) -> bool:
        """Refuse to add to an existing folder unless asked, and to continue another camera's
        session. Returns whether the camera is on another device or port than before."""
        name = folder.name
        if not folder.exists():
            if resume:
                raise LiveError(f"There is no capture named {name} in {base} to continue.", 404)
            return False
        if not resume:
            raise LiveError(f"A capture named {name} already exists in {base}. Pick another "
                            f"name, or choose Continue this session to add to it.", 409)
        try:
            doc = read_manifest(folder)
        except ValueError as exc:
            raise LiveError(str(exc)) from None
        if doc is None:
            return False                    # the session itself says what the folder holds
        cam = doc.get("camera") or {}
        before = cam.get("label", doc.get("camera_label"))
        if before is not None and before != label:
            raise LiveError(f"{name} was captured from the camera labelled \"{before}\", not "
                            f"\"{label}\". Continue it only with the same camera, or start a "
                            f"new capture.", 409)
        old_device = cam.get("device") or (doc.get("source") or {}).get("id")
        moved = bool(old_device and old_device != device) or \
            ("by_path" in cam and cam.get("by_path") != port)
        if moved and not confirm_moved:
            raise LiveError(f"{name} was captured from {old_device or 'an unknown device'} "
                            f"(port {cam.get('by_path') or 'unknown'}); the camera chosen now is "
                            f"{device} (port {port or 'unknown'}). If it is the same camera on "
                            f"another port, confirm that it moved to continue.", 409)
        return moved

    def stop(self, sid: str) -> LiveSession:
        s = self.get(sid)
        s.stop()
        return s

    def shutdown(self) -> None:
        for s in list(self._sessions.values()):
            s.stop()

    def calibrate(self, sid: str, jobs, root: int, name: str, model: Optional[str] = None,
                  parent: str = "", frames: Optional[Sequence[str]] = None):
        """Stop the session and start the normal one-camera rig job on its frames folder, the
        result in ``<roots[root]>/<parent>/<name>``. The result folder gets
        :data:`CAPTURE_SOURCE`: the camera and the capture folder it was made from.

        ``frames`` names the saved views the page showed when Calibrate was pressed; only those
        are calibrated. Auto-keep can save another view between the page's last refresh and
        the click: that view stays in the capture folder, is listed as not calibrated, and is
        not used, so the result has the number of photos the button named."""
        from .. import lineup

        s = self.get(sid)
        s.stop()
        saved = [v.name for v in s.views]
        chosen = saved if frames is None else [str(f) for f in frames]
        gone = [f for f in chosen if f not in saved]
        if gone:
            raise LiveError(f"{len(gone)} of the photos shown {'was' if len(gone) == 1 else 'were'} "
                            f"deleted since. Check the saved photos and calibrate again.", 409)
        if len(chosen) < 3:
            raise LiveError("Save at least 3 views before calibrating.")
        later = [n for n in saved if n not in set(chosen)]
        model = str(model or s.model).lower()
        if model not in MODELS:
            raise LiveError(f"lens model must be one of {', '.join(MODELS)}")
        try:
            staged = lineup.stage_files(s.folder, FRAMES_DIR, chosen, self.work_root) if later \
                else lineup.stage(s.folder, [FRAMES_DIR], self.work_root)
        except ValueError as exc:
            raise LiveError(str(exc)) from None
        values = {**s.values, "root_path": str(staged), "number_camera": 1,
                  "camera_models": [model],
                  # the result is named after the camera the user picked, not the capture folder
                  "camera_names": [str(s.camera.get("label") or s.name)]}
        job = jobs.submit(root, name, values, parent)
        doc = {"schema": "ds_msp.live_capture_source.v1", "camera_label": s.camera.get("label"),
               "camera": dict(s.camera), "capture_folder": str(s.folder),
               "capture_name": s.name, "frames": len(chosen), "not_calibrated": later,
               "image_size": list(s.size) if s.size else None,
               "mode": s.source_info.get("mode"), "source": s.source_info.get("kind"),
               "sessions": list(s.history), "model": model}
        (Path(job.folder) / CAPTURE_SOURCE).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        return job
