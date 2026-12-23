"""The user's camera names, on everything a person reads or opens.

Inside a run, cameras are numbers: camera ``i`` is the folder ``<cam_prefix><i+1:03d>`` (the
MC-Calib layout), and the solver, the decision rules and the machine-readable keys of every
result file use that number. People name their cameras by their folders, so a run records one
name per camera and every text written for a person, every per-camera file name and every
table shows that name:

* ``camera_names`` in the config, when given (one per camera);
* else the folder each camera stands for, when the camera folders are links made by the
  Studio or the assistant tools (``camera_lineup.json`` beside them);
* else the camera folder's own name (``Cam_001``, ...).

Texts are written in camera numbers by the code that finds the problem and are translated
once, at the point where a result is written (:func:`label_text`, :func:`label_decision`), so
a name that itself contains digits is never translated twice.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

LINEUP_FILE = "camera_lineup.json"

#: Characters kept in a per-camera file name; anything else becomes ``_``.


def folder_name(cam_prefix: str, cam: int) -> str:
    """The MC-Calib folder of camera ``cam``: ``Cam_001`` for camera 0."""
    return f"{cam_prefix}{cam + 1:03d}"


def _lineup_names(root_path: str) -> Dict[str, str]:
    """``{camera folder: user folder}`` from a lineup file, else empty."""
    try:
        with open(os.path.join(root_path, LINEUP_FILE), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or not isinstance(doc.get("cameras"), list):
        return {}
    root_name = os.path.basename(str(doc.get("root", "")).rstrip("/\\"))
    out: Dict[str, str] = {}
    for item in doc["cameras"]:
        if not isinstance(item, dict):
            continue
        camera, folder = str(item.get("camera", "")), str(item.get("folder", ""))
        if folder == ".":
            folder = root_name
        if camera and folder:
            out[camera] = folder
    return out


def check_names(names: Sequence[Any], n_cam: int) -> List[str]:
    """``names`` as strings, or ``ValueError`` when they cannot name ``n_cam`` cameras."""
    out = [str(x).strip() for x in names]
    if len(out) != n_cam:
        raise ValueError(f"camera_names has {len(out)} names for {n_cam} cameras")
    if any(not x for x in out):
        raise ValueError("camera_names has an empty name")
    seen: Dict[str, int] = {}
    for i, x in enumerate(out):
        if x.lower() in seen:
            raise ValueError(f"camera_names uses {x!r} for cameras {seen[x.lower()]} and {i}")
        seen[x.lower()] = i
    return out


def resolve_names(n_cam: int, *, explicit: Optional[Sequence[Any]] = None,
                  root_path: Optional[str] = None, cam_prefix: str = "Cam_") -> List[str]:
    """One name per camera: ``explicit``, else the lineup's folders, else the folder names."""
    if explicit:
        return check_names(explicit, n_cam)
    lineup = _lineup_names(root_path) if root_path else {}
    names = [lineup.get(folder_name(cam_prefix, c), folder_name(cam_prefix, c))
             for c in range(n_cam)]
    if len({x.lower() for x in names}) != len(names):     # never ambiguous: fall back
        return [folder_name(cam_prefix, c) for c in range(n_cam)]
    return names


def name_of(names: Optional[Mapping[int, str]], cam: Any) -> str:
    """The name of camera ``cam``, or its number when no name is known."""
    try:
        c = int(cam)
    except (TypeError, ValueError):
        return str(cam)
    return (names or {}).get(c, str(c))


def as_map(names: Optional[Sequence[str] | Mapping[Any, str]]) -> Dict[int, str]:
    """``{camera number: name}`` from a list or a mapping with int or str keys."""
    if not names:
        return {}
    if isinstance(names, Mapping):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def is_default(names: Mapping[int, str], cam_prefix: str = "Cam_") -> bool:
    """Whether ``names`` are just the MC-Calib folder names (nothing to translate)."""
    return all(v == folder_name(cam_prefix, c) for c, v in names.items())


def file_stems(names: Mapping[int, str]) -> Dict[int, str]:
    """A file-system-safe, unique file name stem per camera, from its name
    (:func:`ds_msp.io.camera_file.file_stems`, the one rule for every per-camera file)."""
    from ..io.camera_file import file_stems as stems

    cams = sorted(names)
    return dict(zip(cams, stems([names[c] for c in cams], ids=cams)))


# One number, a list ("1, 2 and 4", "1/2"), or a Python list ("[1, 2]") after the word camera,
# or the short form "cam3" / "cam 3". One pattern, one pass: a name is never read again.
_NUM_LIST = r"\d+(?:(?:, | and |/|-)\d+(?! more\b))*"     # "and 2 more" is a count
_CAMERA_REF = re.compile(
    r"\b(?:(?P<word>[Cc]ameras?)(?P<sep>\s+)(?:(?P<list>" + _NUM_LIST + r")"
    r"|\[(?P<py>\d+(?:, \d+)*)\])|cam\s?(?P<num>\d+)"
    r"|(?P<fword>[Ff]rames?)(?P<fsep>\s+)(?P<flist>\d+(?:(?:, | and |-)\d+(?! more\b))*))(?!\d|\.\d|%)")   # not part of 0.5 or 45%; a full stop ends it
_SPLIT = re.compile(r"(, | and |/|-)")


def label_text(text: str, names: Optional[Mapping[int, str]],
               frames: Optional[Mapping[int, str]] = None) -> str:
    """``text`` with every camera number replaced by that camera's name: ``camera 3``,
    ``cameras 1, 2 and 4``, ``camera 1/2``, ``cameras [1, 2]``, ``cam3:`` and ``cam 3``; and,
    with ``frames``, every ``frame 12`` / ``frames 3, 4`` by the frame's label
    (:func:`frame_labels`). Run it once on a text written in numbers. A number with no name
    is kept."""
    if not (names or frames) or not isinstance(text, str):
        return text

    def one(num: str) -> str:
        return name_of(names, num)

    def sub(m: re.Match) -> str:
        if m.group("fword") is not None:
            body = "".join(name_of(frames, p) if p.isdigit() else p
                           for p in _SPLIT.split(m.group("flist")))
            return f"{m.group('fword')}{m.group('fsep')}{body}"
        if m.group("num") is not None:
            return f"camera {one(m.group('num'))}"
        if m.group("py") is not None:
            body = "[" + ", ".join(one(x.strip()) for x in m.group("py").split(",")) + "]"
        else:
            body = "".join(one(p) if p.isdigit() else p for p in _SPLIT.split(m.group("list")))
        return f"{m.group('word')}{m.group('sep')}{body}"

    return _CAMERA_REF.sub(sub, text)


#: Keys of result records that hold text written for a person.
_TEXT_KEYS = {"what", "fix", "headline", "message", "why", "advice", "note", "summary"}


def label_tree(value: Any, names: Optional[Mapping[int, str]],
               frames: Optional[Mapping[int, str]] = None) -> Any:
    """A copy of a JSON-like result with :func:`label_text` applied to its person-facing texts
    (the values of :data:`_TEXT_KEYS`, and lists of strings under them); keys, codes and numbers
    are unchanged, so programs keep reading it as before."""
    if not (names or frames):
        return value
    if isinstance(value, Mapping):
        out: Dict[Any, Any] = {}
        for k, v in value.items():
            if k in _TEXT_KEYS and isinstance(v, str):
                out[k] = label_text(v, names, frames)
            elif k in _TEXT_KEYS and isinstance(v, list) and all(isinstance(x, str) for x in v):
                out[k] = [label_text(x, names, frames) for x in v]
            else:
                out[k] = label_tree(v, names, frames)
        return out
    if isinstance(value, list):
        return [label_tree(v, names, frames) for v in value]
    return value


def frame_labels(object_obs: Sequence[Any], root_path: Optional[str] = None) -> Dict[int, str]:
    """``{frame id: label}`` naming each frame the way a person finds its photos.

    Frame ids are read from file names and then counted from the first frame found, so they
    need not appear in any name. The label is the frame's key as recorded by the photo
    staging (``frame_labels`` in the lineup file: the part of the original names shared by
    the cameras), else the photo's own file name, with the id kept as ``#<id>`` (the number
    ``exclude_views`` takes). Frames whose label would just repeat the id are left out.
    Corners read from a keypoints file carry no photo: see :func:`recorded_frame_names`."""
    recorded: Dict[str, str] = {}
    if root_path:
        try:
            with open(os.path.join(root_path, LINEUP_FILE), encoding="utf-8") as f:
                doc = json.load(f)
            recorded = {str(k): str(v) for k, v in (doc.get("frame_labels") or {}).items()}
        except (OSError, ValueError, AttributeError):
            recorded = {}
    first: Dict[int, tuple] = {}
    for o in object_obs:
        path = getattr(o, "image_path", None)
        if not path:
            continue
        key = (int(o.cam_id), os.path.basename(str(path)))
        if o.frame_id not in first or key < first[o.frame_id]:
            first[int(o.frame_id)] = key
    out: Dict[int, str] = {}
    for fid, (_, base) in sorted(first.items()):
        stem = os.path.splitext(base)[0]
        text = recorded.get(stem.lstrip("0") or "0", stem) if stem.isdigit() else stem
        if text != str(fid):
            out[fid] = f"{text} (#{fid})"
    return out


#: Beside a copied keypoints file: the frame names of the result the corners came from.
FRAME_NAMES_FILE = "frame_names.json"


def recorded_frame_names(keypoints_path: Optional[str]) -> Dict[int, str]:
    """The frame names recorded with the corners of a keypoints file: ``frame_names.json``
    beside it (written where Studio reuses a result's corners), else the ``frame_names`` of a
    ``calibration_report.json`` beside it (a result folder). Keypoints files keep frame ids,
    not photos, so these names, made when the photos were detected, are the only exact ones."""
    if not keypoints_path or str(keypoints_path) == "None":
        return {}
    folder = os.path.dirname(str(keypoints_path))
    for name in (FRAME_NAMES_FILE, "calibration_report.json"):
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                got = json.load(f).get("frame_names") or {}
            return {int(k): str(v) for k, v in got.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            continue
    return {}


def label_decision(decision: Optional[Mapping], names: Optional[Mapping[int, str]]
                   ) -> Optional[Dict]:
    """A copy of a decision (:func:`ds_msp.rig.decision.decide`) whose texts name cameras by
    their names; ``reasons[*].cams`` and the ``cameras`` keys stay numbers."""
    if decision is None:
        return None
    return label_tree(dict(decision), names)


def names_record(names: Mapping[int, str]) -> Dict[str, str]:
    """The ``camera_names`` entry of a result file: ``{"0": "front_left", ...}``."""
    return {str(c): names[c] for c in sorted(names)}


def parse_cameras(text: str | Sequence[Any], names: Mapping[int, str],
                  cam_ids: Sequence[int]) -> List[int]:
    """Camera numbers from a comma-separated list (or a list) of camera names or 0-based
    numbers, e.g. ``"front_left,3"``. A name is matched first, case-insensitively, so a camera
    named ``"2"`` is that camera; a number must be one of ``cam_ids``. Raises ``ValueError``
    naming the entry that matches no camera."""
    items = ([s.strip() for s in text.split(",")] if isinstance(text, str)
             else [str(s).strip() for s in text])
    by_name = {str(v).lower(): int(c) for c, v in names.items()}
    ids = {int(c) for c in cam_ids}
    out: List[int] = []
    for item in items:
        if not item:
            continue
        if item.lower() in by_name:
            c = by_name[item.lower()]
        elif item.isdigit() and int(item) in ids:
            c = int(item)
        else:
            known = ", ".join(str(names.get(c, c)) for c in sorted(ids))
            raise ValueError(f"no camera is called {item!r} (cameras: {known})")
        if c not in out:
            out.append(c)
    return sorted(out)
