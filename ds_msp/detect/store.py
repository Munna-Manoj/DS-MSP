"""Board detections kept per photo, so one photo is detected once for every step that needs it.

Checking the board, advising on a lens and calibrating all detect ChArUco corners on the same
photos. :func:`detect_photo` keeps each photo's result in a store and gives it back to the
next step instead of detecting again: a calibration started after the setup checks only
detects the photos they did not look at, and a calibration run again with other settings
(lens model, gates, cameras' order) detects nothing.

A stored result is used only when it must equal a new detection: its key is the hash of the
photo's bytes and the hash of everything that can change the result -- the boards (layout,
dictionary, ids), the detector level, the legacy corner layout, sub-pixel refinement, the
OpenCV build and the detection functions and constants as loaded. Change any of them
and the photo is detected again. The photo folders are never written to: the store lives in
the user's cache folder (``$XDG_CACHE_HOME/ds-msp/detections``), or where
``DS_MSP_DETECTION_CACHE`` says; ``DS_MSP_DETECTION_CACHE=off`` turns it off.

A result is stored with every board found, whatever ``min_corners`` the step asks for, and
filtered on the way out; :func:`ds_msp.detect.charuco.detect_image` judges each board on
its own, so filtering afterwards gives exactly what detecting with that minimum gives.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import types
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ENV = "DS_MSP_DETECTION_CACHE"
_OFF = {"0", "off", "false", "no", "none"}
#: Format of a stored entry; bump when the file layout below changes.
FORMAT = 1

Hit = Tuple[int, np.ndarray, np.ndarray]          # (board_id, corner_ids (m,), pts_2d (m, 2))


def cache_dir() -> Optional[Path]:
    """Where detections are kept, or ``None`` when the store is off."""
    value = os.environ.get(ENV, "").strip()
    if value.lower() in _OFF:
        return None
    if value:
        return Path(value).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or (
        os.environ.get("LOCALAPPDATA") if os.name == "nt" else None) or "~/.cache"
    return Path(base).expanduser() / "ds-msp" / "detections"


def _describe(value: Any, seen: set) -> Any:
    """``value`` as text that is the same in every process: the byte code and constants of a
    function, then of every function and constant of its module it names."""
    if isinstance(value, types.CodeType):
        return ["code", value.co_code.hex(), list(value.co_names),
                [_describe(c, seen) for c in value.co_consts]]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted(repr(v) for v in value)]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_describe(v, seen) for v in value]]
    if isinstance(value, types.FunctionType):
        if value in seen:
            return ["seen", value.__qualname__]
        seen.add(value)
        module = value.__globals__
        used = [[n, _describe(module[n], seen)] for n in sorted(_names(value.__code__))
                if n in module and _is_detection_code(module[n], module["__name__"])]
        return ["function", _describe(value.__code__, seen), _describe(value.__defaults__, seen),
                _describe(sorted((value.__kwdefaults__ or {}).items()), seen), used]
    return repr(value)


def _names(code: types.CodeType) -> set:
    """Every global name ``code`` and the functions inside it read."""
    out = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names(c)
    return out


#: Modules outside ``detect`` whose functions a detection runs: the marker definitions it
#: shares with the print renderer (ADR-0051).
_SHARED_DETECTION_MODULES = ("ds_msp.markers",)


def _is_detection_code(value: Any, module: str) -> bool:
    if isinstance(value, types.FunctionType):
        return value.__module__ == module or value.__module__ in _SHARED_DETECTION_MODULES
    return isinstance(value, (bool, int, float, str, tuple, list, set, frozenset))


def _code_hash() -> str:
    """What turns a photo into corners besides the settings a step passes: the detection code
    and constants as loaded in this process (not the files on disk, which an upgrade may have
    replaced under a running Studio), the OpenCV build, and whether its optimised code and
    this machine's instruction sets are used. A change to any of them misses the store."""
    from . import charuco

    doc = [FORMAT, cv2.__version__, cv2.getBuildInformation(), cv2.useOptimized(),
           cv2.getCPUFeaturesLine(), np.__version__,
           [_describe(fn, set()) for fn in (_detect_new, charuco.detect_image,
                                            charuco.make_detectors)]]
    return hashlib.sha256(json.dumps(doc).encode()).hexdigest()


def settings_key(specs: Sequence[Any], *, legacy: bool, detector: Optional[str],
                 subpix: bool = False) -> str:
    """The hash of every setting a detection depends on (see the module): per board the
    squares across and down, the square and marker lengths the markers are generated with and
    the first marker id, as :func:`ds_msp.detect.charuco.make_detectors` resolves it,
    the number of markers and their dictionary; not the metric ``square_size``, which only scales the 3-D points
    afterwards."""
    from ..markers import dictionary_name
    from .charuco import detector_level

    boards, offset = [], 0
    for s in specs:
        if s.id_offset is not None:
            offset = int(s.id_offset)
        boards.append([int(s.n_x), int(s.n_y), float(s.length_square), float(s.length_marker),
                       offset, int(s.n_markers),
                       dictionary_name(getattr(s, "dictionary", None))])
        offset += int(s.n_markers)
    doc = {"code": _code_hash(), "legacy": bool(legacy),
           "detector": detector_level(detector), "subpix": bool(subpix), "boards": boards}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


def _entry(root: Path, key: str, digest: str) -> Path:
    return root / key[:20] / digest[:2] / f"{digest}.npz"


def _load(path: Path) -> Optional[Tuple[Tuple[int, int], List[Hit]]]:
    try:
        with np.load(path, allow_pickle=False) as z:
            if int(z["format"]) != FORMAT:
                return None
            size = (int(z["size"][0]), int(z["size"][1]))
            boards, counts = z["boards"].astype(int), z["counts"].astype(int)
            ids, pts = z["ids"].astype(int), z["pts"].astype(float)
    except Exception:                                 # noqa: BLE001 - damaged or partial
        return None                                   # (zip, pickle, key errors): detect again
    if len(boards) != len(counts) or counts.sum() != len(ids) or pts.shape != (len(ids), 2):
        return None
    hits: List[Hit] = []
    start = 0
    for b, n in zip(boards, counts):
        hits.append((int(b), ids[start:start + n].copy(), pts[start:start + n].copy()))
        start += n
    return size, hits


def _save(path: Path, size: Tuple[int, int], hits: List[Hit]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            np.savez(f, format=np.int64(FORMAT), size=np.asarray(size, np.int64),
                     boards=np.asarray([h[0] for h in hits], np.int64),
                     counts=np.asarray([len(h[1]) for h in hits], np.int64),
                     ids=(np.concatenate([h[1] for h in hits]).astype(np.int64)
                          if hits else np.zeros(0, np.int64)),
                     pts=(np.concatenate([h[2] for h in hits]).astype(np.float64)
                          if hits else np.zeros((0, 2), np.float64)))
        os.replace(tmp, path)                         # whole entries only, even with threads
    except OSError:
        try:
            os.unlink(tmp)
        except (OSError, UnboundLocalError):
            pass                                      # a store that cannot be written is skipped


def _detect_new(path: str, detectors, subpix: bool
                ) -> Tuple[Optional[Tuple[int, int]], List[Hit]]:
    """Decode and detect, as without the store: only the image is held, not its bytes too."""
    from .charuco import detect_image

    gray = cv2.imread(os.fspath(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, []
    return ((int(gray.shape[1]), int(gray.shape[0])),
            detect_image(detectors, gray, min_corners=1, subpix=subpix))


def detect_photo(path: str, detectors, key: Optional[str], *, min_corners: int = 4,
                 subpix: bool = False) -> Tuple[Optional[Tuple[int, int]], List[Hit], bool]:
    """Detect every board in the photo ``path`` (as :func:`ds_msp.detect.charuco.detect_image`
    on its grayscale image), or give back the stored result of an identical detection.

    Returns ``((width, height), hits, from_store)``; ``(None, [], False)`` when the photo
    cannot be read. ``key`` is :func:`settings_key` of the boards ``detectors`` were made
    from; ``None`` detects without the store."""
    root = cache_dir() if key else None
    entry = None
    stamp = None
    if root is not None and key is not None:
        try:
            stamp = _stamp(path)
            digest = _file_digest(path)
        except OSError:
            return None, [], False
        entry = _entry(root, key, digest)
        got = _load(entry) if entry.is_file() else None
        if got is not None:
            size, hits = got
            return size, [h for h in hits if len(h[1]) >= min_corners], True
    size, hits = _detect_new(path, detectors, subpix)
    if size is None:
        return None, [], False
    if entry is not None:
        try:
            unchanged = _stamp(path) == stamp        # not rewritten while it was detected
        except OSError:
            unchanged = False
        if unchanged:
            _save(entry, size, hits)
    return size, [h for h in hits if len(h[1]) >= min_corners], False


def _stamp(path: str) -> Tuple[int, int, int]:
    st = os.stat(path)
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def _file_digest(path: str, chunk: int = 1 << 20) -> str:
    """The photo's hash, read in 1 MiB pieces so the whole file is never held in memory."""
    h = hashlib.blake2b(digest_size=20)
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


_LOCAL = threading.local()


def prefetch(paths: Sequence[str], make_detectors, key: Optional[str], *,
             subpix: bool = False, workers: Optional[int] = None) -> int:
    """Detect the photos ``paths`` in parallel and keep their results, so the steps that read
    them next (one at a time, in their own order) find them stored. Changes no result: a step
    still decides from each photo's detection exactly as before. ``make_detectors()`` builds
    one detector set (one per worker thread). Returns the number of photos detected now;
    0 when the store is off."""
    from concurrent.futures import ThreadPoolExecutor

    if key is None or cache_dir() is None or not paths:
        return 0

    def one(path: str) -> bool:
        dets = getattr(_LOCAL, "dets", None)
        if dets is None or getattr(_LOCAL, "key", None) != key:
            dets = make_detectors()
            _LOCAL.dets, _LOCAL.key = dets, key
        size, _hits, stored = detect_photo(path, dets, key, min_corners=0, subpix=subpix)
        return size is not None and not stored

    n = max(1, min(len(paths), workers or os.cpu_count() or 4))
    if n == 1:
        return sum(one(p) for p in paths)
    with ThreadPoolExecutor(max_workers=n) as ex:
        return sum(ex.map(one, list(paths)))
