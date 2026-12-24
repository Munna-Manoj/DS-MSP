"""Which files of a capture are photos, and which photos belong to the same moment.

Studio's checks and the rig calibration both go through this module, so a folder that passes the
check is read the same way by the run. In order:

1. Every visible file is judged by its content, not by its extension (:func:`unreadable`). What the
   detector cannot decode is left out: notes and settings files, cut-off photos, raw or depth data
   in 32-bit pixels. A TIFF that decodes is a photo like any other.
2. The rest get one frame number per moment from their names (:func:`number_frames`): by
   ``frame_pattern`` if given, by the trailing counter, else by a part of the names the cameras
   share exactly (:mod:`ds_msp.io.frame_keys`). When a camera holds two kinds of images of the
   same moments, the kind the board shows in is used if it shows in only one. Nothing is paired by its place in the folder, by
   its extension or by a nearest time. Names that do not settle it are refused with the reason.

What is left out is always stated. No file is moved or changed.
"""
from __future__ import annotations

import contextlib
import functools
import glob
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..io.frame_keys import _kinds, match_frames, plan_photos

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
#: Photos of each kind looked at for board markers, and how many must show them, when a camera
#: holds two kinds of images of the same moments.
_KIND_SAMPLE, _KIND_MIN = 12, 2
#: Why a photo that decodes was left out: the camera's other kind of image of the same moments
#: was used (see :func:`number_frames`).
OTHER_KIND = "another kind of image of the same moments"


@dataclass
class PhotoSet:
    """The photos of one capture. ``problem`` is set when the frames could not be matched."""

    files: Dict[int, List[str]] = field(default_factory=dict)   #: camera -> photos, by name
    frame_of: Dict[str, int] = field(default_factory=dict)      #: photo -> frame number
    notes: List[str] = field(default_factory=list)              #: what was left out, and why
    left_out: Dict[str, str] = field(default_factory=dict)      #: file -> why it was left out
    problem: Optional[str] = None

    def frames(self, cam: int) -> set:
        """The frame numbers camera ``cam`` has a photo of."""
        return {self.frame_of[f] for f in self.files.get(cam, []) if f in self.frame_of}


# -- photos and other files ------------------------------------------------------------------
_LOG_LOCK = threading.Lock()
_log_users, _log_level = 0, 0


@contextlib.contextmanager
def _opencv_quiet() -> Iterator[None]:
    """OpenCV prints a line for every file it cannot decode; the note about the files left out
    says it once. The log level belongs to the whole process, so the last of several threads to
    leave restores it."""
    global _log_users, _log_level
    with _LOG_LOCK:
        if _log_users == 0:
            _log_level = cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        _log_users += 1
    try:
        yield
    finally:
        with _LOG_LOCK:
            _log_users -= 1
            if _log_users == 0:
                cv2.utils.logging.setLogLevel(_log_level)


@functools.lru_cache(maxsize=65536)
def _unreadable(path: str, _mtime_ns: int, size: int) -> Optional[str]:
    if not cv2.haveImageReader(path):
        return "not an image"
    # PNG and JPEG hold 8- or 16-bit pixels only, so a complete file is a photo; decoding every
    # large PNG here would take minutes. Any other format can hold anything, and only decoding it
    # the way the detector does tells.
    whole = _complete(path, size)
    if whole is False:
        return "cut off before its end"
    if whole is None:
        try:
            with _opencv_quiet():
                gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        except cv2.error:
            gray = None
        if gray is None:
            return "not readable as a photo, such as raw or depth data"
    return None


def _complete(path: str, size: int) -> Optional[bool]:
    """Whether a PNG or JPEG file has its end; ``None`` for another format."""
    with open(path, "rb") as fh:
        head = fh.read(8)
        if head == b"\x89PNG\r\n\x1a\n":
            fh.seek(max(0, size - 4096))               # some writers append a few bytes
            return b"IEND" in fh.read()
        if head[:3] == b"\xff\xd8\xff":
            fh.seek(max(0, size - 2))
            if fh.read() == b"\xff\xd9":
                return True
            fh.seek(0)                                 # an end mark after the last scan start: the
            data = fh.read()                           # bytes behind it were appended by the camera
            return data.rfind(b"\xff\xd9") > data.rfind(b"\xff\xda")
    return None


def unreadable(path: str) -> Optional[str]:
    """Why the detector cannot use ``path``, or ``None`` when it is a photo. A PNG or
    JPEG with damaged pixels inside passes; :func:`sample` skips it and a run states it."""
    try:
        st = os.stat(path)
        return _unreadable(os.fspath(path), st.st_mtime_ns, st.st_size)
    except OSError as exc:
        return f"not readable ({exc.strerror})"


def split_folder(folder: str, pattern: str = "*") -> Tuple[List[str], Dict[str, List[str]]]:
    """``(photos, left_out)`` of one camera folder, in name order. ``left_out`` maps a reason to
    the files it applies to. Images of a type cameras rarely write (no extension, ``.pgm``,
    ``.webp``) are the photos of a folder that has no others, and are left out beside others."""
    photos: List[str] = []
    other: List[str] = []
    left_out: Dict[str, List[str]] = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(os.fspath(folder)), pattern))):
        if not os.path.isfile(path):
            continue
        why = unreadable(path)
        if why is not None:
            left_out.setdefault(why, []).append(path)
        else:
            (photos if path.lower().endswith(IMAGE_EXT) else other).append(path)
    if photos and other:
        left_out["images of another type beside the photos"] = other
    return photos or other, left_out


def count_photos(folder: str) -> int:
    """How many photos ``folder`` holds, for a list of folders to choose from. Files whose names
    have the same words and extension count together if one of three of them can be read, so a
    folder of many thousands stays quick to list. :func:`split_folder` judges every file."""
    alike: Dict[Tuple[str, ...], List[str]] = {}
    with os.scandir(folder) as entries:
        for e in entries:
            name = e.name.lower()
            if name.endswith(IMAGE_EXT) and not name.startswith(".") and e.is_file():
                stem, ext = os.path.splitext(name)
                words = [w for w in re.split(r"[^a-z0-9]+", stem) if w.isalpha()]
                alike.setdefault((ext, *words), []).append(e.path)
    return sum(len(files) for files in map(sorted, alike.values())
               if any(unreadable(files[i]) is None for i in spread(len(files), 3)))


def left_out_note(camera: str, left_out: Mapping[str, Sequence[str]]) -> List[str]:
    """One sentence for the camera, with an example for each reason; none when nothing is left out."""
    if not left_out:
        return []
    n = sum(len(files) for files in left_out.values())
    start = f"{camera}: {n} file{'' if n == 1 else 's'} left out"
    why = sorted(left_out.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if len(why) == 1:
        return [f"{start}, {why[0][0]} (e.g. {os.path.basename(why[0][1][0])})."]
    return [f"{start}: " + "; ".join(f"{len(files)} {reason} (e.g. {os.path.basename(files[0])})"
                                     for reason, files in why) + "."]


def spread(count: int, n: int) -> List[int]:
    """Up to ``n`` evenly spaced places among ``count``."""
    step = max(1, count // n)
    return list(range(step // 2, count, step))[:n]


def sample(files: Sequence[str], n: int) -> Iterator[Tuple[str, np.ndarray]]:
    """Up to ``n`` photos spread over ``files``, as ``(path, grayscale image)``. A file that does
    not decode is replaced by the next one that does, so it never uses up a place."""
    files = [os.fspath(f) for f in files]
    step = max(1, len(files) // n)
    starts = spread(len(files), n)
    tried: set = set()
    given = 0

    def first(candidates) -> Optional[Tuple[str, np.ndarray]]:
        for i in candidates:
            if i in tried:
                continue
            tried.add(i)
            gray = cv2.imread(files[i], cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                return files[i], gray
        return None

    for s in starts:
        got = first(range(s, min(s + step, len(files))))
        if got is not None:
            given += 1
            yield got
    while given < min(n, len(files)):          # places whose whole stretch did not decode
        got = first(range(len(files)))
        if got is None:
            return
        given += 1
        yield got


# -- frames ----------------------------------------------------------------------------------
def _camera_label(folder: str) -> str:
    """The user's own folder name: a linked ``Cam_001`` is named after what it links to."""
    path = os.path.realpath(folder) if os.path.islink(folder) else os.path.abspath(folder)
    return os.path.basename(path)


def _has_counter(files: Sequence[str]) -> bool:
    """Whether the number at the end of the names counts photos: what precedes it in the last
    word is the same in every name. In ``shot_4100_aa01`` it is the tail of a random tag."""
    words = [re.split(r"[^A-Za-z0-9]+", os.path.splitext(os.path.basename(f))[0])[-1] for f in files]
    return len({re.sub(r"\d+$", "", w).lower() for w in words}) <= 1


def _same_moments(files: Sequence[str]) -> bool:
    """Whether one camera's names are several kinds of images that share moments."""
    kinds = {k.pattern: k.files for k in _kinds(sorted(files))}
    return len(kinds) > 1 and match_frames(kinds).shared_by_2plus > 0


def number_frames(files: Mapping[int, Sequence[str]], pattern: Optional[str] = None,
                  labels: Optional[Mapping[int, str]] = None, look: bool = False
                  ) -> Tuple[Dict[int, List[str]], Dict[str, int], List[str]]:
    """Give every photo a frame number that is the same for photos of one moment.

    Returns ``(files, frame_of, notes)``. ``files`` can be fewer than given: when a camera holds
    several kinds of photos and only one kind pairs with the other cameras, the others are left
    out and named in ``notes``. With ``look``, two kinds that both pair are told apart by which of
    them shows the board (:func:`_kinds_with_board`); this opens some photos. Raises ``ValueError``
    when the names do not settle the pairing."""
    from .charuco import _validate_frame_association, _validate_frame_names, _frame_id_from_name

    used = {c: list(f) for c, f in files.items() if f}

    def by_number() -> Dict[str, int]:
        _validate_frame_association({c: _validate_frame_names(f, pattern) for c, f in used.items()})
        return {p: _frame_id_from_name(p, pattern) for f in used.values() for p in f}

    if pattern:
        try:
            return used, by_number(), []
        except (re.error, IndexError) as exc:
            raise ValueError(f"the file-name pattern cannot be used: {exc}") from None
    first = "the names end in a changing word, not in a frame number"
    if len(used) < 2 or all(_has_counter(f) for f in used.values()):
        try:
            return used, by_number(), []
        except ValueError as exc:
            if len(used) < 2:
                raise
            first = str(exc)

    # No usable counter: pair by a part of the names the cameras share exactly, or refuse.
    name = {c: (labels or {}).get(c) or f"camera {c}" for c in used}
    if len(set(name.values())) < len(name):
        name = {c: f"{name[c]} (camera {c})" for c in used}
    cam_of = {v: k for k, v in name.items()}
    path_of = {(c, os.path.basename(p)): p for c, f in used.items() for p in f}
    names = {name[c]: [os.path.basename(p) for p in f] for c, f in used.items()}
    notes: List[str] = []
    match = match_frames(names)
    # Several kinds of images of the same moments (colour and depth) must never count as several
    # moments, also when the names of all cameras would pair kind by kind.
    double = {cam for cam, f in names.items() if _same_moments(f)}
    if double or not match.ok:
        plan = plan_photos(names)
        chosen = _kinds_with_board(plan.question, names, path_of, cam_of) if look else {}
        if chosen:
            plan = plan_photos(names, choose=chosen)
        open_cams = [q for q in (plan.question or {"cameras": []})["cameras"] if q["camera"] in double]
        if open_cams:
            raise ValueError("photos cannot be matched across cameras: " + "; ".join(
                f"{q['camera']} holds " + " and ".join(f"{o['count']} like {o['example']}" for o in q["options"])
                + " of the same moments, and the board does not show which kind to use"
                for q in open_cams) + ". Keep one kind of photo in each camera folder")
        if plan.match is not None and plan.match.ok:
            match, names = plan.match, plan.chosen
            notes = [f"{cam}: {e['count']} photo{'' if e['count'] == 1 else 's'} like "
                     f"{e['examples'][0]} left out, "
                     + ("the board shows only in the other photos of the same moments." if cam in chosen
                        else f"{e['why']}.")
                     for cam, kinds in sorted(plan.set_aside.items()) for e in kinds]
        elif double or not match.ok:
            why = match if not match.ok else plan.match
            reason = plan.reason if why is None else why.reason
            raise ValueError(f"photos cannot be matched across cameras by their file names: {first}. "
                             f"{reason.rstrip('.')}. Or set frame_pattern to the part of the name "
                             f"that identifies the moment")
    for cam in sorted(names):
        alone = set(match.unmatched.get(cam, []))
        if cam not in match.frame_of or alone.issuperset(names[cam]):
            why = ("has a single photo, so its name does not show which part identifies the moment"
                   if len(names[cam]) == 1 else "shares no moment with any other camera")
            raise ValueError(f"photos cannot be matched across cameras: {cam} {why}")
    kept = {cam_of[cam]: [path_of[cam_of[cam], f] for f in sorted(fs)] for cam, fs in names.items()}
    frame_of = {path_of[cam_of[cam], f]: k for cam, m in match.frame_of.items() for f, k in m.items()}
    return {c: kept[c] for c in used}, frame_of, notes


@functools.lru_cache(maxsize=4096)
def _markers(path: str, _mtime_ns: int, _size: int) -> int:
    """How many board markers show in a photo, or -1 when it does not decode: the most that
    one kind of marker gives, the default dictionary's first (a photo shows one kind)."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return -1
    from ..markers import MARKER_KINDS, aruco_dictionary
    best = 0
    for name in ("DICT_6X6_1000", *MARKER_KINDS):
        _corners, ids, _rejected = cv2.aruco.ArucoDetector(aruco_dictionary(name)).detectMarkers(gray)
        best = max(best, 0 if ids is None else len(ids))
        if best >= 4:
            break
    return best


def _kinds_with_board(question, names: Mapping[str, Sequence[str]], path_of, cam_of) -> Dict[str, str]:
    """For cameras that hold several kinds of images of the same moments, such as a colour and a
    depth image: the kind the board shows in, when it shows in one kind and in no image of the
    others. All kinds are looked at in the same moments, so a board that was out of view does not
    decide, and a camera whose kinds both show the board is left for the user."""
    chosen: Dict[str, str] = {}
    for q in (question or {"cameras": []})["cameras"]:
        cam = q["camera"]
        kinds = {k.pattern: k.files for k in _kinds(sorted(names[cam]))}
        pairs = match_frames(kinds)
        if not pairs.ok or pairs.shared_by_all < _KIND_MIN or set(pairs.frame_of) != set(kinds):
            continue
        at = {pattern: {frame: f for f, frame in m.items()} for pattern, m in pairs.frame_of.items()}
        both = sorted(set.intersection(*(set(m) for m in at.values())))
        hits = {pattern: 0 for pattern in kinds}
        for i in spread(len(both), _KIND_SAMPLE):
            for pattern in kinds:
                path = path_of[cam_of[cam], at[pattern][both[i]]]
                st = os.stat(path)
                hits[pattern] += _markers(path, st.st_mtime_ns, st.st_size) >= 4
        with_board = [pattern for pattern, n in hits.items() if n]
        if len(with_board) == 1 and hits[with_board[0]] >= _KIND_MIN:
            chosen[cam] = with_board[0]
    return chosen


def read_capture(folders: Mapping[int, str], pattern: Optional[str] = None) -> PhotoSet:
    """The photos in the camera ``folders`` with their frame numbers. A camera whose folder is
    empty is left out; one whose files all cannot be read is a problem, not a missing camera."""
    out = PhotoSet()
    labels = {c: _camera_label(d) for c, d in folders.items()}
    for c, folder in folders.items():
        photos, left_out = split_folder(folder)
        out.notes += left_out_note(labels[c], left_out)
        out.left_out.update((f, why) for why, files in left_out.items() for f in files)
        if photos:
            out.files[c] = photos
        elif left_out:
            n = sum(len(f) for f in left_out.values())
            out.problem = out.problem or f"{labels[c]}: none of its {n} files can be read as a photo"
    if out.problem:
        return out
    try:
        kept, out.frame_of, notes = number_frames(out.files, pattern, labels, look=True)
    except ValueError as exc:
        out.problem = str(exc)
        return out
    for c, photos in out.files.items():
        used = set(kept.get(c, ()))
        out.left_out.update((f, OTHER_KIND) for f in photos if f not in used)
    out.files, out.notes = kept, out.notes + notes
    return out


def capture_folders(root: str, cam_prefix: str, number_camera: int) -> Dict[int, str]:
    """The camera folders of a rig capture that exist, as the rig run reads them."""
    folders = {c: os.path.join(os.fspath(root), f"{cam_prefix}{c + 1:03d}")
               for c in range(int(number_camera))}
    return {c: d for c, d in folders.items() if os.path.isdir(d)}
