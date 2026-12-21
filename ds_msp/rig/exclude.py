"""Leaving chosen views out of a calibration (``exclude_views``).

A view is one camera's photo of the target in one frame. An entry is ``"cam:frame"`` (the
whole view) or ``"cam:frame:board"`` (one board in it). The camera is its number counted from
0 or its name (``camera_names``, the folder names by default). The frame is its number as the
result files give it (``detected_keypoints_data.yml``; the first frame with a detection is
frame 0), written ``12`` or ``#12``, or the name results show for it: the part of the photo
names the cameras share, or a photo's file name, with or without the ``" (#12)"`` the label
ends with. A plain number is the frame number when the camera has a frame with that number,
else a name; a number with leading zeros (``000013``) is always a name. Corners read from a
keypoints file keep no photos: their frames go by the names recorded with them
(:func:`name_recorded_frames`). Excluded corners are removed before the target is built and before any lens or
pose is fitted, so they influence nothing; the result records the list.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .types import BoardObs, Object3D, ObjectObs

#: ``(camera, frame, board or None)``; the frame is a number, or a name resolved against the
#: detections (:func:`_resolve`).
Exclusion = Tuple[int, Union[int, str], Optional[int]]

_LABEL = re.compile(r"^(?P<text>.*?)\s*\(#(?P<id>\d+)\)$")


def parse_exclusions(items: Iterable, names: Optional[Sequence[str]] = None) -> Set[Exclusion]:
    """``{(cam, frame, board or None)}`` from ``"cam:frame"`` / ``"cam:frame:board"`` entries.
    ``names`` are the camera names a camera may be given by. Raises ``ValueError`` naming an
    entry that is not of that form."""
    out: Set[Exclusion] = set()
    names = [str(n) for n in names or []]
    for item in items or []:
        text = str(item).strip()
        parts = [p.strip() for p in text.split(":")]
        board = parts[2] if len(parts) == 3 else None
        cam_tok = parts[0] if len(parts) in (2, 3) else ""
        if cam_tok.isdigit():
            cam: Optional[int] = int(cam_tok)
        else:
            cam = names.index(cam_tok) if cam_tok in names else None
        frame: Union[int, str, None] = None
        if len(parts) in (2, 3) and parts[1]:
            tok = parts[1]
            label = _LABEL.match(tok)
            if label:                                  # "shot_0412 (#67)" as results show it
                tok = "#" + label.group("id")
            # a frame number is written 12 or #12; 000012 is a photo's name (results show
            # "000013 (#12)" when the photos are numbered from 1), resolved by _resolve
            frame = (int(tok[1:]) if tok.startswith("#") and tok[1:].isdigit()
                     else int(tok) if tok.isdigit() and tok == str(int(tok)) else tok)
        if (cam is None or frame is None or (isinstance(frame, str) and frame.startswith("#"))
                or (board is not None and not board.isdigit())):
            known = f" or one of the camera names {names}" if names else ""
            raise ValueError(f"exclude_views entry {text!r} is not 'cam:frame' or "
                             f"'cam:frame:board' (camera counted from 0{known}; frame and board "
                             f"as whole numbers, or the frame's name)")
        out.add((cam, frame, int(board) if board is not None else None))
    return out


def name_recorded_frames(ex: Set[Exclusion], frame_names: Dict[int, str]) -> Set[Exclusion]:
    """Exclusions whose frame is a name with that name replaced by the frame's number, from
    frame names recorded with corners read from a keypoints file (which keep no photos);
    a name no recorded frame has is kept as it is, and reported as matching nothing."""
    if not frame_names:
        return set(ex)
    ids: Dict[str, List[int]] = {}
    for fid, label in frame_names.items():
        m = _LABEL.match(label)
        ids.setdefault(m.group("text") if m else label, []).append(int(fid))
    out: Set[Exclusion] = set()
    for cam, frame, board in ex:
        found = ids.get(frame) if isinstance(frame, str) else None
        out.update((cam, f, board) for f in found) if found else out.add((cam, frame, board))
    return out


def _recorded(lineup: str, _cache: Dict[Tuple[str, int], Dict[str, str]] = {}
              ) -> Dict[str, str]:
    """``frame_labels`` of a photo lineup file (staged frame number -> shared name part)."""
    try:
        stamp = os.stat(lineup).st_mtime_ns
    except OSError:
        return {}
    if (lineup, stamp) not in _cache:
        try:
            with open(lineup, encoding="utf-8") as f:
                doc = json.load(f)
            got = {str(k): str(v) for k, v in (doc.get("frame_labels") or {}).items()}
        except (OSError, ValueError, AttributeError):
            got = {}
        _cache[(lineup, stamp)] = got
    return _cache[(lineup, stamp)]


def _names_of(path: Optional[str]) -> Set[str]:
    """The names a photo's frame goes by: its file name, its stem and, for photos linked by a
    lineup, the part of the original names the cameras share."""
    if not path:
        return set()
    from .camera_names import LINEUP_FILE

    base = os.path.basename(str(path))
    stem = os.path.splitext(base)[0]
    out = {base, stem}
    if stem.isdigit():
        key = _recorded(os.path.join(os.path.dirname(os.path.dirname(str(path))), LINEUP_FILE))
        text = key.get(str(int(stem)))
        if text:
            out.add(text)
    return out


def _resolve(ex: Set[Exclusion], obs: Sequence) -> Dict[Exclusion, List[Tuple[int, int, Optional[int]]]]:
    """Each exclusion with its frame as numbers: a number the camera has a frame for is that
    frame; otherwise the frames of that camera whose photo goes by that name."""
    ids = {(int(o.cam_id), int(o.frame_id)) for o in obs}
    by_name: Dict[Tuple[int, str], Set[int]] = {}
    for o in obs:
        for n in _names_of(getattr(o, "image_path", None)):
            for form in {n, str(int(n))} if n.isdigit() else {n}:     # 0012 is also 12
                by_name.setdefault((int(o.cam_id), form), set()).add(int(o.frame_id))
    out: Dict[Exclusion, List[Tuple[int, int, Optional[int]]]] = {}
    for key in ex:
        cam, frame, board = key
        if isinstance(frame, int) and (cam, frame) in ids:
            out[key] = [(cam, frame, board)]
            continue
        hits = sorted(by_name.get((cam, str(frame)), ()))
        out[key] = ([(cam, f, board) for f in hits] if hits
                    else [(cam, frame, board)] if isinstance(frame, int) else [])
    return out


def _hit(ex: Set[Exclusion], cam: int, frame: int, board: int) -> Optional[Exclusion]:
    for key in ((cam, frame, None), (cam, frame, board)):
        if key in ex:
            return key
    return None


def drop_board_obs(board_obs: Sequence[BoardObs], ex: Set[Exclusion]
                   ) -> Tuple[List[BoardObs], Set[Exclusion]]:
    """Board observations without the excluded ones, and the exclusions that matched."""
    if not ex:
        return list(board_obs), set()
    back: Dict[Exclusion, Exclusion] = {r: k for k, rs in _resolve(ex, board_obs).items()
                                        for r in rs}
    numbered: Set[Exclusion] = set(back)
    kept, used = [], set()
    for o in board_obs:
        key = _hit(numbered, o.cam_id, o.frame_id, o.board_id)
        if key is None:
            kept.append(o)
        else:
            used.add(back[key])
    return kept, used


def drop_object_obs(object_obs: Sequence[ObjectObs], objects: Dict[int, Object3D],
                    ex: Set[Exclusion], min_corners: int = 4
                    ) -> Tuple[List[ObjectObs], Set[Exclusion]]:
    """Target observations without the excluded views and without the corners of excluded
    boards; an observation left with fewer than ``min_corners`` corners is dropped whole."""
    if not ex:
        return list(object_obs), set()
    back: Dict[Exclusion, Exclusion] = {r: k for k, rs in _resolve(ex, object_obs).items()
                                        for r in rs}
    ex = set(back)                                    # numbered; ``used`` reports the entries
    kept, used = [], set()
    for o in object_obs:
        if (o.cam_id, o.frame_id, None) in ex:
            used.add(back[(o.cam_id, o.frame_id, None)])
            continue
        obj = objects.get(o.object_id)
        rows = np.asarray(o.point_rows, int)
        if obj is None or not len(rows):
            kept.append(o)
            continue
        boards = np.asarray(obj.pts_obj_2_board, int)[rows, 0]
        gone = np.zeros(len(rows), bool)
        for b in np.unique(boards):
            if (o.cam_id, o.frame_id, int(b)) in ex:
                gone |= boards == b
                used.add(back[(o.cam_id, o.frame_id, int(b))])
        if not gone.any():
            kept.append(o)
        elif (~gone).sum() >= min_corners:
            o.point_rows = rows[~gone]
            o.pts_2d = np.asarray(o.pts_2d, float)[~gone]
            if o.pixel_covariances is not None:
                o.pixel_covariances = np.asarray(o.pixel_covariances)[~gone]
            kept.append(o)
    return kept, used


def _order(k: Exclusion):
    return (k[0], (0, k[1], "") if isinstance(k[1], int) else (1, 0, str(k[1])),
            -1 if k[2] is None else k[2])


def describe(ex: Iterable[Exclusion]) -> List[str]:
    """Exclusions back as sorted ``"cam:frame[:board]"`` strings (what result files record)."""
    return [":".join(str(v) for v in key if v is not None) for key in sorted(ex, key=_order)]


def describe_named(ex: Iterable[Exclusion], names: Sequence[str],
                   frames: Optional[Dict[int, str]] = None) -> List[str]:
    """Exclusions as a person reads them: the camera's name and the frame's label
    (``front_left:shot_0412 (#6)``), in the form ``exclude_views`` accepts back."""
    frames = frames or {}
    out = []
    for cam, frame, board in sorted(ex, key=_order):
        c = names[cam] if 0 <= cam < len(names) else str(cam)
        f = frames.get(frame, f"#{frame}") if isinstance(frame, int) else str(frame)
        out.append(":".join([c, f] + ([str(board)] if board is not None else [])))
    return out
