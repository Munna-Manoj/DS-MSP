"""Frame sources for live capture: a V4L2 camera (Linux), a camera by its number (every
platform), or a folder of images played as a camera (every platform).

Every source follows :class:`FrameSource`: ``open()``, ``read(timeout)`` returning a
:class:`Frame` (8-bit luma, optionally a BGR colour image) or ``None`` when no frame arrived in
time, and ``close()``. ``mode`` describes what the source delivers.

**V4L2** (:class:`V4L2Source`) is available on Linux when OpenCV was built with its V4L2 backend
(:func:`v4l2_available`). Only paths of the form ``/dev/videoN`` are accepted. The device is
opened through ``cv2.VideoCapture(path, cv2.CAP_V4L2)`` in the mode the user picked from the
modes the device lists (or the one it already uses); no other control is changed. Packed 4:2:2
frames (``YUYV``, ``UYVY``) are read raw (``CAP_PROP_CONVERT_RGB`` off) and decoded here, so the
byte order can be chosen: some capture drivers report one order and deliver the other, which a
default decode turns into a wrong but plausible image. The order comes from, in turn, the
user's choice, a matching local capture profile, and what the driver reports.
:func:`packed_order_suspect` flags a luma image whose columns alternate the way chroma bytes
read as luma do, so a wrong order is reported instead of silently saved.

**A camera by number** (:class:`IndexSource`) is read through ``cv2.VideoCapture(index,
backend)`` with the platform's own camera backend (:func:`index_backend`: AVFoundation on
macOS, Media Foundation on Windows, V4L2 on Linux). OpenCV cannot list cameras, and opening one
can ask the user for camera permission, so cameras are found only on request
(:func:`scan_indices`), by opening each number briefly. A frame whose size is not the size the
camera was opened at stops the session instead of being decoded.

On Linux, camera N is ``/dev/videoN`` and is read as a V4L2 device (:class:`V4L2Source`), never
through ``VideoCapture(N)``: measured on a 2592 x 1800 packed-YUV capture device, opening by
number gave 640 x 480 frames of striped noise with no error (OpenCV's default size and fixed
YUV conversion), while the V4L2 path read the device's own mode and detected its byte order.
:func:`index_route` says which path a platform takes.

**Local capture profiles.** Device-specific quirks are kept out of the code, in a JSON file on
the computer that runs Studio (default ``~/.config/ds-msp/capture_profiles.json``; the
environment variable ``DSMSP_CAPTURE_PROFILES`` or ``ds-msp studio --capture-profiles`` names
another)::

    {"schema": "ds_msp.capture_profiles.v1",
     "profiles": [{"match": {"name": "example-card*", "fourcc": "YUYV", "size": [1280, 720]},
                   "pixel_order": "UYVY", "color": false,
                   "note": "this card swaps the byte order"}]}

``match`` keys are all optional and must all hold: ``name`` (the device name, shell-style
wildcards allowed), ``path`` (``/dev/videoN``), ``fourcc`` and ``size`` (of the mode in use).
``pixel_order`` is ``YUYV`` or ``UYVY``; ``color`` presets saving colour. The first matching
profile wins.

**Replay** (:class:`ReplaySource`) plays the images of a folder in name order, holding each one
for a while as a person holds the board still, so tests and demos run the live session without
a camera.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

#: The only device paths a V4L2 source accepts.
DEVICE_PATH = re.compile(r"/dev/video[0-9]{1,4}\Z")
#: Packed 4:2:2 byte orders this module decodes itself.
PACKED = ("YUYV", "UYVY")
PIXEL_ORDERS = ("auto", *PACKED)
PROFILE_SCHEMA = "ds_msp.capture_profiles.v1"
PROFILE_ENV = "DSMSP_CAPTURE_PROFILES"
_SYSFS = Path("/sys/class/video4linux")


class SourceError(RuntimeError):
    """A source cannot be opened or read; the message is shown to the user."""


@dataclass(frozen=True)
class Mode:
    """What a source delivers: pixel format (four-character code), size, frame rate."""

    fourcc: str
    width: int
    height: int
    fps: Optional[float] = None
    stride: Optional[int] = None          # bytes per row of a raw packed frame, when known

    def label(self) -> str:
        rate = f" at {self.fps:g} fps" if self.fps else ""
        return f"{self.fourcc} {self.width} x {self.height}{rate}"


@dataclass
class Frame:
    """One frame: ``gray`` (H x W uint8 luma) and, when asked for, ``color`` (H x W x 3 BGR)."""

    gray: np.ndarray
    t: float                              # time.monotonic() when the frame was read
    index: int                            # frames delivered by this source so far
    color: Optional[np.ndarray] = None
    device_ms: Optional[float] = None     # the device's own timestamp, when it gives one


class FrameSource(Protocol):
    kind: str

    @property
    def mode(self) -> Mode: ...

    def open(self) -> None: ...

    def read(self, timeout: float = 1.0) -> Optional[Frame]: ...

    def close(self) -> None: ...

    def describe(self) -> Dict[str, Any]: ...


# -- decoding -----------------------------------------------------------------------------
def decode_packed(buf: np.ndarray, width: int, height: int, order: str, *,
                  stride: Optional[int] = None, color: bool = False):
    """Luma (and, with ``color``, BGR) of one raw packed 4:2:2 frame in byte ``order``.

    ``buf`` holds the frame's bytes in any shape: ``height`` rows of ``stride`` bytes (padding at
    the end of a row is dropped), or ``2 * width * height`` bytes without padding. ``YUYV`` is
    ``Y0 U Y1 V``, ``UYVY`` is ``U Y0 V Y1``. Returns ``(gray, bgr or None)``."""
    if order not in PACKED:
        raise ValueError(f"pixel order must be one of {', '.join(PACKED)}")
    if width <= 0 or height <= 0 or width % 2:
        raise ValueError("a packed 4:2:2 frame needs a positive, even width")
    rows = _packed_rows(buf, width, height, stride)
    gray = np.ascontiguousarray(rows[:, 0::2] if order == "YUYV" else rows[:, 1::2])
    bgr = None
    if color:
        import cv2
        code = cv2.COLOR_YUV2BGR_YUYV if order == "YUYV" else cv2.COLOR_YUV2BGR_UYVY
        bgr = cv2.cvtColor(np.ascontiguousarray(rows).reshape(height, width, 2), code)
    return gray, bgr


def packed_order_suspect(gray: np.ndarray) -> Dict[str, Any]:
    """Whether ``gray`` looks like chroma bytes read as luma (a wrong packed byte order).

    Read in the wrong order, the "luma" of a 4:2:2 frame alternates U and V bytes from one
    column to the next, so neighbouring columns differ far more than columns two apart. In a
    real image neighbours differ less than or about as much as columns two apart. Returns
    ``{"ratio", "suspect"}`` with ``ratio`` = mean |column k+1 - k| / mean |column k+2 - k|."""
    g = np.asarray(gray)[::4, :].astype(np.int16)
    if g.ndim != 2 or g.shape[1] < 8 or g.shape[0] == 0:
        return {"ratio": None, "suspect": False}
    adjacent = float(np.abs(g[:, 1:] - g[:, :-1]).mean())
    paired = float(np.abs(g[:, 2:] - g[:, :-2]).mean())
    ratio = adjacent / max(paired, 0.25)
    return {"ratio": ratio, "suspect": bool(adjacent >= 2.0 and ratio >= SUSPECT_RATIO)}


#: :func:`packed_order_suspect` ratio from which an order is called suspect (a real image stays
#: below 1.2 on smooth content; a swapped order measured well above 2 on real frames).
SUSPECT_RATIO = 2.0


def _packed_rows(buf: np.ndarray, width: int, height: int,
                 stride: Optional[int] = None) -> np.ndarray:
    data = np.ascontiguousarray(buf, dtype=np.uint8).reshape(-1)
    row = 2 * width
    if stride and stride >= row and data.size == stride * height:
        return data.reshape(height, stride)[:, :row]
    if data.size == row * height:
        return data.reshape(height, row)
    if data.size % height == 0 and data.size // height >= row:
        return data.reshape(height, data.size // height)[:, :row]
    raise SourceError(f"a frame of {data.size} bytes does not hold {width} x {height} "
                      f"packed pixels")


def _phase_detail(phase: np.ndarray) -> float:
    """Image detail carried by one byte phase of packed rows: spread times the mean step
    between samples two apart (two pixels for luma, the same chroma channel for chroma)."""
    p = phase.astype(np.float32)
    spread = float(p.std())
    step = float(np.abs(p[:, 2:] - p[:, :-2]).mean()) if p.shape[1] > 2 else 0.0
    return spread * (1.0 + step)


def detect_packed_order(buf: np.ndarray, width: int, height: int, *,
                        stride: Optional[int] = None) -> Dict[str, Any]:
    """Which byte order a packed 4:2:2 frame is in, from its content alone.

    In ``YUYV`` the even bytes are luma, in ``UYVY`` the odd bytes. Luma carries the image's
    detail: its bytes spread widely and change from pixel to pixel. Chroma is sampled at half
    the horizontal rate, has little detail and clusters near 128. The phase with the larger
    :func:`_phase_detail` is taken as luma. Returns ``{"order", "confidence", "even", "odd"}``;
    ``order`` is ``None`` when the two phases differ by less than :data:`ORDER_MARGIN`
    (a flat or dark view), so the caller falls back to another source of the order."""
    rows = _packed_rows(buf, width, height, stride)[::2]          # every other row is plenty
    even, odd = _phase_detail(rows[:, 0::2]), _phase_detail(rows[:, 1::2])
    hi, lo = max(even, odd), min(even, odd)
    confidence = hi / max(lo, 1e-6)
    order = None
    if hi > 1.0 and confidence >= ORDER_MARGIN:
        order = "YUYV" if even > odd else "UYVY"
    return {"order": order, "confidence": float(confidence), "even": even, "odd": odd}


def vote_packed_order(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One decision from :func:`detect_packed_order` on several frames: the order every
    confident frame agrees on, with the smallest confidence among them; ``None`` when the
    frames disagree or none is confident."""
    orders = {r["order"] for r in results if r.get("order")}
    confident = [r for r in results if r.get("order")]
    if len(orders) != 1:
        return {"order": None, "confidence": None, "frames": len(results),
                "agree": len(confident)}
    return {"order": orders.pop(), "confidence": min(r["confidence"] for r in confident),
            "frames": len(results), "agree": len(confident)}


#: Ratio of luma-phase to chroma-phase detail needed to call a packed byte order.
ORDER_MARGIN = 1.5


# -- local capture profiles ---------------------------------------------------------------
def profiles_path(path: Optional[str] = None) -> Path:
    """The capture-profile file in use: ``path``, else ``$DSMSP_CAPTURE_PROFILES``, else
    ``~/.config/ds-msp/capture_profiles.json``."""
    given = path or os.environ.get(PROFILE_ENV)
    if given:
        return Path(given).expanduser()
    return Path.home() / ".config" / "ds-msp" / "capture_profiles.json"


def load_profiles(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """The profiles in the local file, or ``[]`` when there is none. A file that is not a
    profile file raises ``ValueError`` with the reason."""
    p = profiles_path(path)
    if not p.is_file():
        return []
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{p.name} cannot be read: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != PROFILE_SCHEMA:
        raise ValueError(f"{p.name} is not a capture profile file (schema {PROFILE_SCHEMA})")
    out = []
    for k, prof in enumerate(doc.get("profiles") or []):
        if not isinstance(prof, dict) or not isinstance(prof.get("match", {}), dict):
            raise ValueError(f"profile {k} must be an object with a match object")
        order = prof.get("pixel_order")
        if order is not None and order not in PACKED:
            raise ValueError(f"profile {k}: pixel_order must be one of {', '.join(PACKED)}")
        out.append(prof)
    return out


def profile_for(profiles: Sequence[Dict[str, Any]], device: Dict[str, Any],
                mode: Optional[Mode]) -> Optional[Dict[str, Any]]:
    """The first profile whose every ``match`` key holds for ``device`` in ``mode``."""
    for prof in profiles:
        match = prof.get("match") or {}
        ok = True
        if "name" in match:
            ok &= fnmatch.fnmatchcase(str(device.get("name") or ""), str(match["name"]))
        if "path" in match:
            ok &= str(device.get("path")) == str(match["path"])
        if "fourcc" in match:
            ok &= mode is not None and mode.fourcc == str(match["fourcc"]).upper()
        if "size" in match:
            size = list(match["size"]) if isinstance(match["size"], (list, tuple)) else None
            ok &= mode is not None and size == [mode.width, mode.height]
        if ok:
            return prof
    return None


# -- V4L2 ---------------------------------------------------------------------------------
def v4l2_available() -> bool:
    """True on Linux when OpenCV has its V4L2 capture backend."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import cv2
        from cv2 import videoio_registry
        return hasattr(cv2, "CAP_V4L2") and bool(videoio_registry.hasBackend(cv2.CAP_V4L2))
    except (ImportError, AttributeError):
        return False


def valid_device_path(path: str) -> bool:
    """``path`` is ``/dev/videoN`` and, on this computer, a character device."""
    if not isinstance(path, str) or not DEVICE_PATH.fullmatch(path):
        return False
    try:
        import stat
        return stat.S_ISCHR(os.stat(path).st_mode)
    except OSError:
        return False


def _v4l2_ctl(path: str, *args: str) -> Optional[str]:
    tool = shutil.which("v4l2-ctl")
    if tool is None:
        return None
    try:
        r = subprocess.run([tool, "-d", path, *args], capture_output=True, text=True, timeout=3.0,
                           env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def parse_formats(text: str) -> List[Mode]:
    """Modes from ``v4l2-ctl --list-formats-ext`` output (discrete sizes and intervals)."""
    modes: List[Mode] = []
    fourcc, size, rates = None, None, []

    def flush():
        if fourcc and size:
            for fps in (rates or [None]):
                modes.append(Mode(fourcc, size[0], size[1], fps))

    for line in text.splitlines():
        m = re.match(r"\s*\[\d+\]:\s*'([^']{1,4})'", line)
        if m:
            flush()
            fourcc, size, rates = m.group(1).strip(), None, []
            continue
        m = re.match(r"\s*Size:\s*Discrete\s+(\d+)x(\d+)", line)
        if m:
            flush()
            size, rates = (int(m.group(1)), int(m.group(2))), []
            continue
        m = re.match(r"\s*Interval:\s*Discrete\s+[\d.]+s\s*\(([\d.]+)\s*fps\)", line)
        if m and size:
            rates.append(float(m.group(1)))
    flush()
    return modes


def parse_current(text: str) -> Optional[Mode]:
    """The mode in use, from ``v4l2-ctl --get-fmt-video`` output."""
    size = re.search(r"Width/Height\s*:\s*(\d+)/(\d+)", text)
    code = re.search(r"Pixel Format\s*:\s*'([^']{1,4})'", text)
    if not size or not code:
        return None
    stride = re.search(r"Bytes per Line\s*:\s*(\d+)", text)
    return Mode(code.group(1).strip(), int(size.group(1)), int(size.group(2)),
                stride=int(stride.group(1)) if stride else None)


def holders(path: str) -> List[int]:
    """Process ids of this user's processes that hold ``path`` open (others are not visible)."""
    try:
        target = os.stat(path)
    except OSError:
        return []
    out = []
    me = os.getpid()
    for proc in Path("/proc").iterdir() if Path("/proc").is_dir() else []:
        if not proc.name.isdigit() or int(proc.name) == me:
            continue
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    st = os.stat(fd)
                except OSError:
                    continue
                if st.st_rdev == target.st_rdev and st.st_ino == target.st_ino:
                    out.append(int(proc.name))
                    break
        except OSError:
            continue
    return out


#: ``VIDIOC_QUERYCAP``: ``_IOR('V', 0, struct v4l2_capability)``, a 104-byte struct.
_VIDIOC_QUERYCAP = (2 << 30) | (104 << 16) | (ord("V") << 8) | 0
_CAP_VIDEO_CAPTURE = 0x00000001
_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
_CAP_STREAMING = 0x04000000
_CAP_DEVICE_CAPS = 0x80000000


def query_caps(path: str) -> Optional[Dict[str, Any]]:
    """The node's V4L2 capabilities (``VIDIOC_QUERYCAP``; the device is opened read-only and no
    stream is started): ``capture`` when it captures video (single- or multi-planar), and
    ``streaming``. ``None`` when the node cannot be queried."""
    import fcntl
    import struct

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
    except OSError:
        return None
    finally:
        os.close(fd)
    caps, device_caps = struct.unpack_from("<II", buf, 84)
    use = device_caps if caps & _CAP_DEVICE_CAPS else caps
    return {"capture": bool(use & (_CAP_VIDEO_CAPTURE | _CAP_VIDEO_CAPTURE_MPLANE)),
            "multiplanar": bool(use & _CAP_VIDEO_CAPTURE_MPLANE) and not use & _CAP_VIDEO_CAPTURE,
            "streaming": bool(use & _CAP_STREAMING)}


def list_devices(profiles: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """The V4L2 devices on this computer: path, name, whether they capture video
    (:func:`query_caps`), the modes they list and the mode in use (from ``v4l2-ctl`` when it is
    installed), the processes of this user that hold them, and the local profile that matches.
    Reading this opens no stream and changes nothing."""
    if not v4l2_available() or not _SYSFS.is_dir():
        return []
    out = []
    nodes = sorted((p for p in _SYSFS.iterdir() if re.fullmatch(r"video\d{1,4}", p.name)),
                   key=lambda p: int(p.name[5:]))
    for node in nodes:
        path = f"/dev/{node.name}"
        if not valid_device_path(path):
            continue
        try:
            name = (node / "name").read_text(encoding="utf-8").strip()
        except OSError:
            name = node.name
        name = "".join(c for c in name[:80] if c.isprintable())
        caps = query_caps(path)
        capture = caps["capture"] if caps is not None else None
        listed = _v4l2_ctl(path, "--list-formats-ext") if capture is not False else None
        current_text = _v4l2_ctl(path, "--get-fmt-video") if capture is not False else None
        modes = parse_formats(listed) if listed is not None else []
        current = parse_current(current_text) if current_text else None
        if capture is None and listed is not None:
            capture = bool(modes)
        dev = {"path": path, "name": name, "modes": [asdict(m) for m in modes],
               "current": asdict(current) if current else None, "capture": capture,
               "streaming": None if caps is None else caps["streaming"],
               "busy": holders(path)}
        prof = profile_for(profiles, dev, current)
        dev["profile"] = None if prof is None else {
            "pixel_order": prof.get("pixel_order"), "color": prof.get("color"),
            "note": prof.get("note")}
        out.append(dev)
    return out


#: udev's links named after the port a camera is plugged into.
BY_PATH = Path("/dev/v4l/by-path")


def by_path(device: str, base: Optional[Path] = None) -> Optional[str]:
    """The ``/dev/v4l/by-path`` link that points at ``device``, or ``None`` when there is none.

    The link names the port (bus and connector) the camera is on, which stays the same across
    reboots, unlike ``/dev/videoN``. It does not name the camera itself: another camera put on
    the same port gets the same link."""
    folder = BY_PATH if base is None else Path(base)
    try:
        target = os.path.realpath(device)
        links = sorted(folder.iterdir())
    except OSError:
        return None
    for link in links:
        try:
            if os.path.realpath(link) == target:
                return str(link)
        except OSError:
            continue
    return None


def _fourcc_text(code: float) -> str:
    c = int(code)
    return "".join(chr((c >> (8 * k)) & 0xFF) for k in range(4)).strip("\x00 ")


class V4L2Source:
    """A V4L2 camera read through OpenCV. ``mode`` (``None``: the mode the device uses now)
    must be one the device lists.

    A packed 4:2:2 frame is decoded with, in turn: ``pixel_order`` when it is ``YUYV`` or
    ``UYVY`` (the user's choice); with ``auto``, the order :func:`detect_packed_order` finds on
    the first :data:`ORDER_FRAMES` frames when they agree with a confident margin; else
    ``profile_order`` from a matching local profile; else the order the driver reports.
    :attr:`order` records the decision and how it was made; :meth:`recheck` decides again on
    the next frames."""

    kind = "v4l2"

    def __init__(self, path: str, mode: Optional[Mode] = None, *, pixel_order: str = "auto",
                 color: bool = False, profile_order: Optional[str] = None,
                 stride: Optional[int] = None):
        if not valid_device_path(path):
            raise SourceError("A camera is chosen by its /dev/videoN path.")
        if pixel_order not in PIXEL_ORDERS:
            raise SourceError(f"pixel order must be one of {', '.join(PIXEL_ORDERS)}")
        self.path = path
        self.requested = mode
        self.pixel_order = pixel_order
        self.profile_order = profile_order
        self.color = bool(color)
        self.stride = stride
        self._cap = None
        self._mode: Optional[Mode] = None
        self._packed = False
        self._decode: Optional[str] = None
        self.order: Dict[str, Any] = {}
        self._votes: List[Dict[str, Any]] = []
        self._count = 0
        self._lock = threading.Lock()

    @property
    def mode(self) -> Mode:
        if self._mode is None:
            raise SourceError("the camera is not open")
        return self._mode

    @property
    def decode(self) -> Optional[str]:
        """The packed byte order frames are decoded with, or ``None`` when OpenCV decodes."""
        return self._decode

    def open(self) -> None:
        import cv2

        if not v4l2_available():
            raise SourceError("This computer cannot read V4L2 cameras through OpenCV.")
        busy = holders(self.path)
        if busy:
            raise SourceError(f"{self.path} is in use by process {', '.join(map(str, busy))}.")
        if self.requested is None:
            # Ask for the mode the device is in now. Opening with no size lets OpenCV fall back
            # to its own default (640 x 480): a device that cannot switch modes then keeps
            # streaming its native frames into buffers sized for the default, and every frame
            # arrives truncated -- a plausible-looking but wrong image instead of an error.
            text = _v4l2_ctl(self.path, "--get-fmt-video")
            current = parse_current(text) if text else None
            if current is None:
                raise SourceError(f"Could not read the current mode of {self.path} "
                                  "(is v4l2-ctl installed?); choose a mode explicitly.")
            self.requested = current
            if self.stride is None:
                self.stride = current.stride
        params: List[int] = []
        if self.requested is not None:
            params += [cv2.CAP_PROP_FRAME_WIDTH, int(self.requested.width),
                       cv2.CAP_PROP_FRAME_HEIGHT, int(self.requested.height)]
            if len(self.requested.fourcc) == 4:
                params += [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.requested.fourcc)]
            if self.requested.fps:
                params += [cv2.CAP_PROP_FPS, int(round(self.requested.fps))]
        cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2, params)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"{self.path} could not be opened as a V4L2 camera.")
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            try:
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000)
            except cv2.error:
                pass
        fourcc = _fourcc_text(cap.get(cv2.CAP_PROP_FOURCC))
        self._packed = fourcc in PACKED
        if self._packed:
            # Raw bytes: the byte order is decided here, not by OpenCV's fixed conversion.
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            self._decide(fourcc)
        else:
            self._decode = None
            self.order = {"order": None, "how": "decoded by OpenCV", "confidence": None}
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
        want = self.requested
        if want is not None and (w, h) != (int(want.width), int(want.height)):
            cap.release()
            raise SourceError(f"{self.path} delivers {w} x {h}, not the {want.width} x "
                              f"{want.height} mode it was opened in; choose a mode it supports.")
        self._cap = cap
        self._mode = Mode(fourcc or "?", w, h, fps, self.stride)

    def _decide(self, reported: str) -> None:
        """Choose the byte order from what is known now (frames still to be voted on keep the
        fallback until :data:`ORDER_FRAMES` have been seen)."""
        if self.pixel_order in PACKED:
            self._decode = self.pixel_order
            self.order = {"order": self.pixel_order, "how": "chosen", "confidence": None,
                          "reported": reported}
            return
        vote = vote_packed_order(self._votes) if len(self._votes) >= ORDER_FRAMES else None
        if vote and vote["order"]:
            self._decode = vote["order"]
            self.order = {"order": vote["order"], "how": "detected from the frames",
                          "confidence": vote["confidence"], "reported": reported}
        elif self.profile_order in PACKED:
            self._decode = self.profile_order
            self.order = {"order": self.profile_order, "how": "local capture profile",
                          "confidence": None, "reported": reported,
                          "detected": vote}
        else:
            self._decode = reported
            self.order = {"order": reported, "how": "reported by the driver",
                          "confidence": None, "reported": reported, "detected": vote}
        self.order["pending"] = self.pixel_order == "auto" and len(self._votes) < ORDER_FRAMES

    def recheck(self) -> None:
        """Detect the byte order again on the next frames."""
        with self._lock:
            self._votes = []
            if self._mode is not None and self._packed:
                self._decide(self.order.get("reported") or self._mode.fourcc)

    def read(self, timeout: float = 1.0) -> Optional[Frame]:
        import cv2

        with self._lock:
            cap = self._cap
            if cap is None:
                return None
            ok, buf = cap.read()
            t = time.monotonic()
            stamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) if ok else 0.0
            if not ok or buf is None:
                return None
            m = self.mode
            if self._packed:
                expect = {2 * m.width * m.height}
                if m.stride:
                    expect.add(m.stride * m.height)
                if int(buf.size) not in expect:
                    # Never decode a frame whose size does not match its mode: the result is a
                    # wrong image, not an error, and calibration would silently use it.
                    raise SourceError(f"{self.path} sent a frame of {int(buf.size)} bytes; "
                                      f"{m.width} x {m.height} packed needs "
                                      f"{' or '.join(str(e) for e in sorted(expect))}.")
            if self._packed and self.pixel_order == "auto" and len(self._votes) < ORDER_FRAMES:
                self._votes.append(detect_packed_order(buf, m.width, m.height, stride=m.stride))
                self._decide(self.order.get("reported") or m.fourcc)
            order = self._decode
        if order is not None:
            gray, bgr = decode_packed(buf, m.width, m.height, order, stride=m.stride,
                                      color=self.color)
        elif buf.ndim == 2:
            gray, bgr = buf, (cv2.cvtColor(buf, cv2.COLOR_GRAY2BGR) if self.color else None)
        else:
            gray = cv2.cvtColor(buf, cv2.COLOR_BGR2GRAY)
            bgr = buf if self.color else None
        self._count += 1
        return Frame(gray=gray, t=t, index=self._count, color=bgr,
                     device_ms=stamp if stamp > 0 else None)

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def describe(self) -> Dict[str, Any]:
        mode = asdict(self._mode) if self._mode else None
        return {"kind": self.kind, "path": self.path, "mode": mode,
                "pixel_order": self.pixel_order, "decode": self._decode, "order": dict(self.order),
                "color": self.color}


#: Frames the byte order is detected on before it is decided.
ORDER_FRAMES = 3


def probe(path: str, *, seconds: float = 3.0, stride: Optional[int] = None,
          profile_order: Optional[str] = None) -> Dict[str, Any]:
    """Open ``path`` briefly in the mode it uses now, read frames for up to ``seconds``, and
    release it. Returns whether frames arrived, how many, their rate, the mode and the byte-order
    decision. Changes no control of the device."""
    src = V4L2Source(path, None, stride=stride, profile_order=profile_order)
    out: Dict[str, Any] = {"path": path, "ok": False, "frames": 0, "fps": None, "mode": None,
                           "order": None, "error": None, "suspect": None}
    try:
        src.open()
    except SourceError as exc:
        out["error"] = str(exc)
        return out
    try:
        out["mode"] = asdict(src.mode)
        t0, first, last, frame = time.monotonic(), None, None, None
        while time.monotonic() - t0 < seconds:
            f = src.read(timeout=1.0)
            if f is None:
                break
            frame = f
            first = f.t if first is None else first
            last = f.t
            out["frames"] += 1
        if out["frames"] >= 2 and last is not None and first is not None and last > first:
            out["fps"] = (out["frames"] - 1) / (last - first)
        out["ok"] = out["frames"] > 0
        out["order"] = dict(src.order)
        if frame is not None:
            out["suspect"] = packed_order_suspect(frame.gray)
            out["mean"] = float(frame.gray.mean())
    except (SourceError, ValueError) as exc:
        out["error"] = str(exc)
    finally:
        src.close()
    return out


# -- a camera by number (every platform) ----------------------------------------------------
#: Camera numbers tried by :func:`scan_indices`.
MAX_INDEX = 6
INDEX_ID = re.compile(r"index:([0-9]{1,2})\Z")


def index_backend() -> Optional[Tuple[str, int]]:
    """The OpenCV camera backend for this platform, as (name, id), when OpenCV has it."""
    try:
        import cv2
        from cv2 import videoio_registry
    except ImportError:
        return None
    if sys.platform == "darwin":
        name = "AVFOUNDATION"
    elif sys.platform.startswith("win"):
        name = "MSMF"
    elif sys.platform.startswith("linux"):
        name = "V4L2"
    else:
        return None
    code = getattr(cv2, f"CAP_{name}", None)
    try:
        ok = code is not None and bool(videoio_registry.hasBackend(code))
    except (AttributeError, cv2.error):
        ok = False
    return (name, int(code)) if ok else None


def index_available() -> bool:
    """True when cameras are found by number here: OpenCV has the platform's camera backend and
    the platform is not Linux, where every camera is listed by its device path instead."""
    return index_route() == "index"


def index_route() -> Optional[str]:
    """How a camera number is read here: ``"index"`` (``VideoCapture(N, backend)``),
    ``"v4l2"`` (Linux: as ``/dev/videoN``) or ``None`` (no camera backend)."""
    if sys.platform.startswith("linux"):
        return "v4l2" if v4l2_available() else None
    return "index" if index_backend() is not None else None


class IndexSource:
    """Camera number ``index`` through the platform backend (:func:`index_backend`). ``size``
    (width, height) asks for that size; ``None`` takes what the camera gives. The first frame
    fixes the mode; a later frame of another size raises :class:`SourceError`."""

    kind = "index"

    def __init__(self, index: int, size: Optional[Tuple[int, int]] = None, *,
                 color: bool = False, opener: Optional[Callable[..., Any]] = None):
        if not isinstance(index, int) or not 0 <= index < 100:
            raise SourceError("A camera number is between 0 and 99.")
        self.index = index
        self.size = None if size is None else (int(size[0]), int(size[1]))
        self.color = bool(color)
        self._opener = opener
        self._cap = None
        self._mode: Optional[Mode] = None
        self._first: Optional[np.ndarray] = None
        self._count = 0
        self.backend: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def mode(self) -> Mode:
        if self._mode is None:
            raise SourceError("the camera is not open")
        return self._mode

    def open(self) -> None:
        import cv2

        if sys.platform.startswith("linux") and self._opener is None:
            raise SourceError(f"On Linux, camera {self.index} is read as /dev/video{self.index}.")
        be = index_backend()
        if be is None and self._opener is None:
            raise SourceError("This computer's OpenCV has no camera backend for this platform.")
        self.backend = be[0] if be else "test"
        params: List[int] = []
        if self.size is not None:
            params = [cv2.CAP_PROP_FRAME_WIDTH, self.size[0], cv2.CAP_PROP_FRAME_HEIGHT, self.size[1]]
        open_ = self._opener or cv2.VideoCapture
        cap = open_(self.index, be[1] if be else 0, params) if params else \
            open_(self.index, be[1] if be else 0)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"Camera {self.index} could not be opened. It may not exist, be in "
                              "use, or this program may not have camera permission.")
        # Cameras often send a few empty frames while they start; wait up to 3 s for one.
        t0, buf = time.monotonic(), None
        while time.monotonic() - t0 < 3.0:
            ok, b = cap.read()
            if ok and b is not None and b.size:
                buf = b
                break
            time.sleep(0.05)
        if buf is None:
            cap.release()
            raise SourceError(f"Camera {self.index} opened but sent no frame. Check the camera "
                              "permission for the program running Studio.")
        h, w = buf.shape[:2]
        if self.size is not None and (w, h) != self.size:
            cap.release()
            raise SourceError(f"Camera {self.index} sends {w} x {h}, not the {self.size[0]} x "
                              f"{self.size[1]} asked for; choose another size.")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
        self._cap, self._first = cap, buf
        self._mode = Mode("BGR" if buf.ndim == 3 else "GREY", int(w), int(h),
                          fps if fps and fps < 1000 else None)

    def read(self, timeout: float = 1.0) -> Optional[Frame]:
        import cv2

        with self._lock:
            cap = self._cap
            if cap is None:
                return None
            if self._first is not None:
                buf, self._first = self._first, None
            else:
                ok, buf = cap.read()
                if not ok or buf is None:
                    return None
            t = time.monotonic()
            m = self.mode
            if buf.shape[:2] != (m.height, m.width):
                # Never use a frame of another size than the session's: a backend that changes
                # size would mix two images into one calibration.
                raise SourceError(f"Camera {self.index} changed its frame size from {m.width} x "
                                  f"{m.height} to {buf.shape[1]} x {buf.shape[0]}.")
        if buf.ndim == 2:
            gray, bgr = buf, (cv2.cvtColor(buf, cv2.COLOR_GRAY2BGR) if self.color else None)
        else:
            bgr3 = buf[..., :3]
            gray = cv2.cvtColor(bgr3, cv2.COLOR_BGR2GRAY)
            bgr = bgr3 if self.color else None
        self._count += 1
        return Frame(gray=gray, t=t, index=self._count, color=bgr)

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def describe(self) -> Dict[str, Any]:
        return {"kind": self.kind, "index": self.index, "backend": self.backend,
                "mode": asdict(self._mode) if self._mode else None, "color": self.color}


def scan_indices(n: int = MAX_INDEX, *, skip: Sequence[int] = (),
                 opener: Optional[Callable[..., Any]] = None) -> List[Dict[str, Any]]:
    """Open cameras 0..n-1 one at a time (except ``skip``), read one frame and release each.
    Returns, for every number that delivered a frame, its size and the backend."""
    found = []
    for i in range(n):
        if i in skip:
            continue
        src = IndexSource(i, opener=opener)
        try:
            src.open()
        except SourceError:
            continue
        try:
            m = src.mode
            frame = src.read()
            found.append({"index": i, "width": m.width, "height": m.height, "fps": m.fps,
                          "backend": src.backend,
                          "mean": None if frame is None else round(float(frame.gray.mean()), 1)})
        finally:
            src.close()
    return found


# -- replay -------------------------------------------------------------------------------
def folder_images(folder: Path) -> List[Path]:
    """The photos of ``folder`` in name order, chosen as a calibration chooses them
    (:func:`ds_msp.detect.photo_set.split_folder`): files that cannot be read as photos, such
    as notes or depth data, are not among them."""
    return [Path(p) for p in _split(folder)[0]]


def _split(folder: Path) -> Tuple[List[str], Dict[str, List[str]]]:
    from ...detect.photo_set import split_folder

    try:
        return split_folder(os.fspath(folder))
    except OSError:
        return [], {}


@dataclass
class ReplaySource:
    """The images of ``folder``, in name order, as a camera: ``fps`` frames a second, each image
    held for ``hold_s`` seconds (a person holding the board still), then the next; with ``loop``
    it starts again after the last. ``realtime=False`` delivers frames without waiting."""

    folder: Path
    fps: float = 10.0
    hold_s: float = 1.5
    loop: bool = True
    realtime: bool = True
    color: bool = False
    kind: str = "replay"
    _files: List[Path] = field(default_factory=list, repr=False)
    _mode: Optional[Mode] = field(default=None, repr=False)
    _count: int = 0
    _next_t: float = 0.0
    _cache: Dict[int, Any] = field(default_factory=dict, repr=False)
    _open: bool = False
    #: What was left out of the replay and why, one sentence each, for the user.
    notes: List[str] = field(default_factory=list, repr=False)

    @property
    def mode(self) -> Mode:
        if self._mode is None:
            raise SourceError("the replay source is not open")
        return self._mode

    def open(self) -> None:
        import cv2

        from ...detect.photo_set import left_out_note

        self.folder = Path(self.folder)
        photos, left_out = _split(self.folder)
        self._files = [Path(p) for p in photos]
        self.notes[:] = left_out_note(self.folder.name, left_out)
        first = None
        while self._files and first is None:
            first = cv2.imread(os.fspath(self._files[0]), cv2.IMREAD_GRAYSCALE)
            if first is None:
                self._skip(0)
        if first is None:
            raise SourceError("The replay folder holds no photos that can be read."
                              + (f" {self.notes[0]}" if self.notes else ""))
        self._mode = Mode("FILE", int(first.shape[1]), int(first.shape[0]), float(self.fps))
        self._count, self._next_t, self._open = 0, time.monotonic(), True

    def position(self, k: Optional[int] = None) -> int:
        """Index of the image shown at delivered-frame ``k`` (default: the next one)."""
        k = self._count if k is None else k
        per = max(1, int(round(self.hold_s * self.fps)))
        return k // per

    def read(self, timeout: float = 1.0) -> Optional[Frame]:
        import cv2

        if not self._open:
            return None
        k = self.position()
        if k >= len(self._files):
            if not self.loop:
                return None
            k %= len(self._files)
        if self.realtime:
            wait = self._next_t - time.monotonic()
            if wait > timeout:
                time.sleep(timeout)
                return None
            if wait > 0:
                time.sleep(wait)
            self._next_t = max(self._next_t + 1.0 / self.fps, time.monotonic() - 1.0)
        while k not in self._cache:
            img = cv2.imread(os.fspath(self._files[k]), cv2.IMREAD_UNCHANGED)
            if img is None:                    # a photo damaged inside: the next one is shown
                self._skip(k)
                if not self._files:
                    raise SourceError("None of the photos in the replay folder can be read.")
                if k >= len(self._files):
                    if not self.loop:
                        return None
                    k %= len(self._files)
                continue
            if img.dtype != np.uint8:
                img = cv2.convertScaleAbs(img, alpha=255.0 / max(float(img.max()), 1.0))
            gray = img if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
            self._cache = {k: (gray, img if img.ndim == 3 else None)}
        gray, bgr = self._cache[k]
        self._count += 1
        if self.color and bgr is None:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return Frame(gray=gray, t=time.monotonic(), index=self._count,
                     color=bgr if self.color else None)

    def _skip(self, k: int) -> None:
        """Leave out the photo at ``k``, which did not decode, and say so."""
        name = self._files.pop(k).name
        self._cache = {}
        self.notes.append(f"{name} left out, damaged: it could not be decoded.")

    def close(self) -> None:
        self._open = False
        self._cache = {}

    def describe(self) -> Dict[str, Any]:
        return {"kind": self.kind, "folder": self.folder.name,
                "mode": asdict(self._mode) if self._mode else None, "images": len(self._files),
                "hold_s": self.hold_s, "color": self.color}
