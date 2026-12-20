"""Work out which photos of different cameras were taken at the same moment, from names alone.

A rig calibration needs one integer frame id per moment, shared by every camera that saw it.
:func:`match_frames` reads only the file names. It either finds a pairing that follows exactly
from one part of the names that the cameras share, or refuses with a plain reason. It never
guesses: no tolerances, no nearest timestamp, no file times, no image content. The same input
always gives the same output.

How it works:

1. Each stem (name without its last extension) is split into words at every run of characters
   that are not ASCII letters or digits. In one camera, a word position where every file has
   letters followed by digits with the same letters (``img007``, ``t1700000000123``) is split
   into those two tokens; any other word stays whole, so a hex hash like ``aa01`` is one.
2. Every file of a camera must have the same number of words, otherwise the folder mixes kinds
   of files (photos and depth maps, say) and the call refuses.
3. In each camera a token is constant if all its files share it, else it is a changing part.
   A camera with fewer than 2 files cannot show which parts change: its files are reported as
   unmatched and it is left out, without failing the other cameras.
4. The candidates are "the k-th changing part" (counted the same way in every camera) and "all
   changing parts together". Digits compare as integers (``0012`` == ``12``), other text
   case-insensitively. A candidate is invalid when a camera lacks it or repeats a value.
5. The valid candidate that pairs the most photos wins. It is accepted only if every other valid
   candidate that pairs anything pairs a subset of the same photos; two parts of the names
   that pair photos differently is a contradiction the names cannot settle, so it refuses.

6. A changing part is *shared* when some value of it appears in 2 or more cameras (a date, a
   random tag the cameras share). Photos paired by the key must agree on every shared part:
   otherwise the names contradict themselves and the call refuses. If the key is one part and
   another shared part repeats within a camera (a date beside a time of day), the key becomes
   all changing parts together, so the time alone is never the silent key.

Deviations from the first plan: "all changing parts" is only a candidate when some camera has
2 or more changing parts; with exactly one it is the 1st changing part again. Step 6 was added
because the subset test of step 5 only looks one way: with ``IMG_<date>_<time>``, a time that
recurs on another day in another camera pairs two different moments while "all parts" pairs
fewer photos, a subset, so step 5 alone would accept the wrong pair. A shared part that
matches by chance on one frame (two free-running clocks reading the same millisecond) also
makes the names disagree, so it refuses; that is rare and never wrong. Limitation: the key
must have the same rank among the changing parts in every camera; names that put it in a
different order per camera are refused (no shared key), never mis-paired.

:func:`plan_photos` runs before matching when a camera folder holds more than the photos:
it sets aside other file types, unreadable or depth/raw images, and kinds of names that pair
with no other camera, and asks the user only when two kinds both pair. Files are never moved.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_SEP = re.compile(r"([^A-Za-z0-9]+)")
_LETTERS_DIGITS = re.compile(r"^([A-Za-z]+)([0-9]+)$")
_ALL = -1  # candidate index meaning "all changing parts together"

Value = Tuple[int, Any]  # (0, int) for digits, (1, lowercase str) otherwise: ints sort first
Key = Tuple[Value, ...]
Pair = Tuple[Tuple[str, str], Tuple[str, str]]


@dataclass
class FrameMatch:
    """Result of :func:`match_frames`. ``frame_of`` is empty unless ``ok``."""

    ok: bool
    reason: str
    key: Optional[str] = None
    frame_of: Dict[str, Dict[str, int]] = field(default_factory=dict)
    n_frames: int = 0
    shared_by_all: int = 0
    shared_by_2plus: int = 0
    unmatched: Dict[str, List[str]] = field(default_factory=dict)
    regex: Optional[str] = None
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    #: frame id -> the key as written in the file names (e.g. '4100'), so a
    #: person can find the photos of a frame; taken from the first camera that has it.
    frame_label: Dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """A compact JSON-ready summary: frame counts per camera, at most 10 unmatched names."""
        return {
            "ok": self.ok, "reason": self.reason, "key": self.key, "regex": self.regex,
            "n_frames": self.n_frames, "shared_by_all": self.shared_by_all,
            "shared_by_2plus": self.shared_by_2plus,
            "frames_per_camera": {c: len(m) for c, m in self.frame_of.items()},
            "unmatched": {c: {"count": len(f), "files": f[:10]} for c, f in self.unmatched.items()},
            "candidates": self.candidates,
        }


@dataclass
class _Cam:
    name: str
    files: List[str]          # sorted, as given
    tokens: List[List[str]]   # per file
    glues: List[List[str]]    # per file: the separator text before each token
    varying: List[int]        # token positions that change between files


def _norm(tok: str) -> Value:
    return (0, int(tok)) if tok.isdigit() else (1, tok.lower())


def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(name))[0]


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _label(k: int) -> str:
    return "all changing parts together" if k == _ALL else f"the {_ordinal(k + 1)} changing part"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _both(a: int, b: int) -> str:
    """'the 1st and 2nd changing parts' for two candidates, in words."""
    if _ALL not in (a, b):
        return f"the {_ordinal(min(a, b) + 1)} and {_ordinal(max(a, b) + 1)} changing parts"
    return f"{_label(max(a, b))} and all changing parts together"


def _words(stem: str) -> Tuple[List[str], List[str]]:
    parts = _SEP.split(stem)
    words, seps = parts[0::2], parts[1::2]
    return words, [""] + seps[: len(words) - 1]


def _structure_problem(name: str, files: List[str], counts: List[int]) -> Optional[str]:
    kinds: Dict[int, List[str]] = {}
    for f, n in zip(files, counts):
        kinds.setdefault(n, []).append(f)
    if len(kinds) < 2:
        return None
    desc = ", ".join(f"{len(v)} like '{os.path.basename(v[0])}'"
                     for _, v in sorted(kinds.items(), key=lambda kv: (-len(kv[1]), kv[0])))
    return f"camera '{name}' mixes {len(kinds)} kinds of file names ({desc})"


def _tokenize(name: str, files: List[str]) -> _Cam:
    split = [_words(_stem(f)) for f in files]
    n_words = len(split[0][0]) if split else 0
    tokens: List[List[str]] = [[] for _ in files]
    glues: List[List[str]] = [[] for _ in files]
    for w in range(n_words):
        found = [_LETTERS_DIGITS.match(words[w]) for words, _ in split]
        lead = found[0].group(1) if found and found[0] else None
        both = lead is not None and all(m is not None and m.group(1) == lead for m in found)
        for i, (words, gl) in enumerate(split):
            m = found[i]
            if both and m is not None:
                tokens[i] += [m.group(1), m.group(2)]
                glues[i] += [gl[w], ""]
            else:
                tokens[i].append(words[w])
                glues[i].append(gl[w])
    n_tok = len(tokens[0]) if tokens else 0
    varying = [p for p in range(n_tok) if len({_norm(t[p]) for t in tokens}) > 1]
    return _Cam(name, files, tokens, glues, varying)


def _key(cam: _Cam, i: int, k: int) -> Key:
    pos = cam.varying if k == _ALL else [cam.varying[k]]
    return tuple(_norm(cam.tokens[i][p]) for p in pos)


def _evaluate(k: int, cams: List[_Cam]) -> Dict[str, Any]:
    """Check one candidate: its keys per camera, matched file count and photo pairs."""
    cand: Dict[str, Any] = {"name": "all-varying" if k == _ALL else f"varying[{k}]",
                            "label": _label(k), "valid": True, "why_invalid": None, "matched": 0}
    if k == _ALL and len({len(c.varying) for c in cams}) > 1:
        counts = ", ".join(f"'{c.name}' {len(c.varying)}" for c in cams)
        cand.update(valid=False, why_invalid="the cameras' names have different numbers of "
                    f"changing parts ({counts})")
        return cand
    keys: Dict[str, Dict[str, Key]] = {}
    for c in cams:
        if k != _ALL and len(c.varying) <= k:
            cand.update(valid=False, why_invalid=f"camera '{c.name}' has only "
                        f"{len(c.varying)} changing part(s) in its names")
            return cand
        seen: Dict[Key, str] = {}
        for i, f in enumerate(c.files):
            key = _key(c, i, k)
            if key in seen:
                cand.update(valid=False, why_invalid=f"camera '{c.name}' has two photos with the "
                            f"same value: '{seen[key]}' and '{f}'")
                return cand
            seen[key] = f
        keys[c.name] = {f: key for key, f in seen.items()}
    groups: Dict[Key, List[Tuple[str, str]]] = {}
    for cname in sorted(keys):
        for f, key in sorted(keys[cname].items()):
            groups.setdefault(key, []).append((cname, f))
    pairs = {p for g in groups.values() for p in combinations(g, 2)}
    cand["matched"] = sum(len(g) for g in groups.values() if len(g) > 1)
    cand["_keys"], cand["_groups"], cand["_pairs"] = keys, groups, pairs
    return cand


def _conflicts(other: Dict[str, Any], best: Dict[str, Any]) -> List[str]:
    """Up to 3 photo pairs the other candidate makes that the best one does not, in words."""
    out = []
    for (ca, fa), (cb, fb) in sorted(other["_pairs"] - best["_pairs"])[:3]:
        key = best["_keys"][ca][fa]
        partner = [f for c, f in best["_groups"].get(key, []) if c == cb]
        alt = f"'{partner[0]}'" if partner else "no photo"
        out.append(f"by {other['label']}, '{ca}' photo '{fa}' goes with '{cb}' photo '{fb}', "
                   f"but by {best['label']} it goes with {alt}")
    return out


def _build_regex(k: int, cams: List[_Cam], keys: Dict[str, Dict[str, Key]]) -> Optional[str]:
    """A ``frame_pattern`` regex whose ``frame`` group is the key, or None if none verifies."""
    if k == _ALL or not all(c.tokens[i][c.varying[k]].isdigit()
                            for c in cams for i in range(len(c.files))):
        return None
    prefixes = set()
    for c in cams:
        p, parts = c.varying[k], []
        for j in range(p + 1):
            gl = {g[j] for g in c.glues}
            parts.append(re.escape(gl.pop()) if len(gl) == 1 else "[^A-Za-z0-9]+")
            if j < p:
                raw = {t[j] for t in c.tokens}
                parts.append(re.escape(raw.pop()) if len(raw) == 1 else "[A-Za-z0-9]+")
        prefixes.add("".join(parts))
    order = sorted(prefixes, key=lambda s: (-len(s), s))
    rx = "^(?:" + "|".join(order) + r")(?P<frame>\d+)"
    for c in cams:
        for f in c.files:
            m = re.search(rx, _stem(f))
            if m is None or (0, int(m.group("frame"))) != keys[c.name][f][0]:
                return None
    return rx


def _shared_parts(cams: List[_Cam], n_var: int) -> List[bool]:
    """For each changing-part rank: does some value of it appear in 2 or more cameras?"""
    out = []
    for j in range(n_var):
        seen: Dict[Value, str] = {}
        hit = False
        for c in cams:
            if len(c.varying) <= j:
                hit = False
                break
            for v in sorted({_norm(t[c.varying[j]]) for t in c.tokens}):
                hit = hit or seen.setdefault(v, c.name) != c.name
        out.append(hit)
    return out


def _disagreements(cams: List[_Cam], k: int, shared: List[bool],
                   groups: Dict[Key, List[Tuple[str, str]]]) -> List[str]:
    """Up to 3 photo pairs that share the key but differ in another shared part."""
    index = {c.name: (c, {f: i for i, f in enumerate(c.files)}) for c in cams}
    out: List[str] = []
    for key in sorted(groups):
        members = groups[key]
        for j in (j for j, s in enumerate(shared) if s and j != k):
            vals = []
            for cn, f in members:
                c, at = index[cn]
                vals.append(c.tokens[at[f]][c.varying[j]])
            for (ca, fa), va, (cb, fb), vb in zip(members, vals, members[1:], vals[1:]):
                if _norm(va) != _norm(vb) and len(out) < 3:
                    out.append(f"'{ca}' photo '{fa}' and '{cb}' photo '{fb}' have the same "
                               f"{_label(k)[4:]} but differ in {_label(j)} ('{va}' vs '{vb}')")
    return out


def _describe(k: int, cams: List[_Cam]) -> str:
    c = cams[0]
    pos = c.varying if k == _ALL else [c.varying[k]]
    eg = ", ".join(f"'{c.tokens[0][p]}'" for p in pos)
    return f"{_label(k)} of the name (e.g. {eg})"


def _public(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{k: v for k, v in c.items() if not k.startswith("_")} for c in cands]


def match_frames(files_by_camera: Mapping[str, Sequence[str]]) -> FrameMatch:
    """Give every photo a frame id so that photos taken at the same moment share it.

    ``files_by_camera`` maps a camera name to its file names (basenames or paths). On success
    ``frame_of[camera][file]`` numbers the distinct key values 0..N-1 in sorted order; photos no
    other camera matches still get an id and are listed in ``unmatched``. ``regex``, when not
    None, is a ``frame_pattern`` giving the raw key integer (not the 0..N-1 id) for every file.
    """
    names = sorted(files_by_camera)
    problems = []
    for n in names:
        files = sorted(files_by_camera[n])
        problem = _structure_problem(n, files, [len(_words(_stem(f))[0]) for f in files])
        if problem:
            problems.append(problem)
    if problems:
        return FrameMatch(False, _cap("; ".join(problems)) + ". Choose the files of one "
                          "kind by type or glob (e.g. '*.png') so every name has the same parts.")
    few = {n: sorted(files_by_camera[n]) for n in names if len(files_by_camera[n]) < 2}
    cams = [_tokenize(n, sorted(files_by_camera[n])) for n in names if n not in few]
    few_note = (f" Camera(s) {', '.join(repr(n) for n in few)} have fewer than 2 photos, so "
                "their names cannot show which part changes; they are left out." if few else "")
    if len(cams) < 2:
        return FrameMatch(False, "Fewer than 2 cameras have 2 or more photos, so there is "
                          "nothing to match across cameras." + few_note, unmatched=few)
    n_var = max(len(c.varying) for c in cams)
    ks = list(range(n_var)) + ([_ALL] if n_var > 1 else [])
    cands = [_evaluate(k, cams) for k in ks]
    valid = [c for c in cands if c["valid"]]
    if not valid:
        why = "; ".join(f"{c['label']}: {c['why_invalid']}" for c in cands[:2]) or \
            "no part of the names changes from photo to photo"
        return FrameMatch(False, f"No part of the names can serve as a frame number ({why})."
                          + few_note, unmatched=few, candidates=_public(cands))
    best = max(valid, key=lambda c: (c["matched"], c["name"] != "all-varying",
                                     -ks[cands.index(c)]))
    if best["matched"] == 0:
        return FrameMatch(False, "No part of the names is shared between cameras, so the names "
                          "cannot tell which photos were taken at the same moment. Rename them "
                          "so each moment has the same number in every camera." + few_note,
                          unmatched=few, candidates=_public(cands))
    bad = [c for c in valid if c is not best and c["matched"] and not c["_pairs"] <= best["_pairs"]]
    for c in bad:
        c["conflicts"] = _conflicts(c, best)
    if bad:
        c = bad[0]
        pair = _both(ks[cands.index(best)], ks[cands.index(c)])
        return FrameMatch(False, f"{_cap(pair)} of the names pair different photos: "
                          f"{'; '.join(c['conflicts'])}. Rename the files "
                          "so only one part identifies the moment.", unmatched=few,
                          candidates=_public(cands))
    k = ks[cands.index(best)]
    shared = _shared_parts(cams, n_var)
    if k != _ALL:
        allv = cands[-1] if ks[-1] == _ALL else None
        if allv is not None and allv["valid"] and allv["_pairs"] == best["_pairs"] and any(
                shared[j] and not cands[j]["valid"] for j in range(n_var) if j != k):
            best, k = allv, _ALL
    if k != _ALL:
        clash = _disagreements(cams, k, shared, best["_groups"])
        if clash:
            return FrameMatch(False, f"Photos paired by {_label(k)} of the names differ in "
                              f"another part the cameras share: {'; '.join(clash)}. Rename the "
                              "files so only one part identifies the moment.", unmatched=few,
                              candidates=_public(cands))
    keys: Dict[str, Dict[str, Key]] = best["_keys"]
    ids = {key: i for i, key in enumerate(sorted({v for m in keys.values() for v in m.values()}))}
    frame_of = {cn: {f: ids[key] for f, key in sorted(m.items())} for cn, m in keys.items()}
    groups: Dict[Key, List[Tuple[str, str]]] = best["_groups"]
    unmatched = {cn: sorted(f for f, key in m.items() if len(groups[key]) < 2)
                 for cn, m in keys.items()}
    unmatched = {cn: v for cn, v in {**unmatched, **few}.items() if v}
    counts = [len(g) for g in groups.values()]
    n_all, n_2 = sum(n == len(cams) for n in counts), sum(n >= 2 for n in counts)
    key_desc = _describe(k, cams)
    n_un = sum(len(v) for cn, v in unmatched.items() if cn not in few)
    reason = (f"Photos are matched by {key_desc}: {len(ids)} frames, {n_all} seen by every one "
              f"of the {len(cams)} cameras and {n_2} by at least 2."
              + (f" {n_un} photo(s) have no partner in another camera but keep a frame id."
                 if n_un else "") + few_note)
    label: Dict[int, str] = {}
    for cam in sorted(cams, key=lambda c: c.name):
        if cam.name not in frame_of:
            continue
        pos = cam.varying if k == _ALL else [cam.varying[k]]
        for i, fname in enumerate(cam.files):
            fid = frame_of[cam.name].get(fname)
            if fid is not None and fid not in label:
                label[fid] = "_".join(cam.tokens[i][p] for p in pos)
    return FrameMatch(True, reason, key_desc, frame_of, len(ids), n_all, n_2,
                      dict(sorted(unmatched.items())), _build_regex(k, cams, keys), _public(cands),
                      dict(sorted(label.items())))


# ---------------------------------------------------------------------------------------------
# Choosing the photos in a mixed folder, before matching

PHOTO_TYPES = (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff")
_LETTERS = re.compile(r"^[A-Za-z]*$")


@dataclass
class PhotoPlan:
    """Result of :func:`plan_photos`. ``ok`` is False only when a choice is left to the user."""

    ok: bool
    reason: str
    chosen: Dict[str, List[str]] = field(default_factory=dict)
    set_aside: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    question: Optional[Dict[str, Any]] = None
    match: Optional[FrameMatch] = None

    def to_dict(self) -> Dict[str, Any]:
        """A compact JSON-ready summary: photo counts per camera, not the full lists."""
        return {"ok": self.ok, "reason": self.reason,
                "chosen": {c: len(f) for c, f in self.chosen.items()},
                "set_aside": self.set_aside, "question": self.question,
                "match": self.match.to_dict() if self.match is not None else None}


def photo_problem(path: str) -> Optional[str]:
    """Why ``path`` is not a camera photo the calibration can use, or None when it is.

    PNG, JPEG and BMP files only hold 8- or 16-bit integer pixels, so for them the first bytes
    are checked, not the whole picture (decoding one 11 MB PNG takes about 2 s). Other files,
    TIFF above all, are read with OpenCV (imported here, so this module works without it;
    without OpenCV nothing is flagged). Depth maps and raw data show up as float or 32-bit.
    """
    magic = {".png": b"\x89PNG\r\n\x1a\n", ".jpg": b"\xff\xd8\xff", ".jpeg": b"\xff\xd8\xff",
             ".bmp": b"BM"}.get(os.path.splitext(path)[1].lower())
    if magic is not None:
        try:
            with open(path, "rb") as fh:
                head = fh.read(len(magic))
        except OSError as exc:
            return f"could not be read ({exc.strerror})"
        return None if head == magic else "could not be read as an image (wrong file header)"
    try:
        import cv2
    except ImportError:
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return "could not be read as an image"
    if img.dtype.name not in ("uint8", "uint16"):
        kind = "float" if img.dtype.kind == "f" else "int"
        return f"{img.dtype.itemsize * 8}-bit {kind} image (depth or raw data), not a camera photo"
    channels = 1 if img.ndim == 2 else int(img.shape[2])
    if channels not in (1, 3, 4):
        return f"{channels}-channel image, not a camera photo"
    return None


@dataclass
class _Kind:
    pattern: str        # e.g. "shot_*_*_rgb.png"
    files: List[str]    # sorted, as given

    def entry(self, why: str) -> Dict[str, Any]:
        return {"kind": self.pattern, "count": len(self.files), "why": why,
                "examples": [os.path.basename(f) for f in self.files[:3]]}


def _kinds(files: List[str]) -> List[_Kind]:
    """Split one camera's files into kinds of names: same word count, extension and labels.

    A label is a letters-only word whose every value occurs in 2 or more files (``color``,
    ``color``, ``ir``); a per-photo word (a frame number, a hash) is never a label.
    """
    by_shape: Dict[Tuple[int, str], List[str]] = {}
    for f in files:
        by_shape.setdefault((len(_words(_stem(f))[0]), os.path.splitext(f)[1].lower()),
                            []).append(f)
    kinds = []
    for (n, _), group in sorted(by_shape.items()):
        words = [_words(_stem(f))[0] for f in group]
        labels = []
        for w in range(n):
            vals = [ws[w].lower() for ws in words]
            if all(_LETTERS.match(v) for v in vals) and min(vals.count(v) for v in vals) >= 2:
                labels.append(w)
        sub: Dict[Tuple[str, ...], List[str]] = {}
        for f, ws in zip(group, words):
            sub.setdefault(tuple(ws[w].lower() for w in labels), []).append(f)
        for members in sub.values():
            cam = _tokenize("", members)
            parts = [g + ("*" if p in cam.varying else t)
                     for p, (g, t) in enumerate(zip(cam.glues[0], cam.tokens[0]))]
            kinds.append(_Kind("".join(parts) + os.path.splitext(members[0])[1], members))
    return sorted(kinds, key=lambda k: (-len(k.files), k.pattern))


def _pairs_with(cam: str, files: List[str], others: Dict[str, List[str]]) -> int:
    """How many frames of ``files`` the matcher pairs exactly with the other cameras."""
    if not others:
        return 0
    res = match_frames({cam: files, **others})
    if not res.ok or cam not in res.frame_of:
        return 0
    mine = set(res.frame_of[cam].values())
    theirs = {i for c, m in res.frame_of.items() if c != cam for i in m.values()}
    return len(mine & theirs)


def plan_photos(files_by_camera: Mapping[str, Sequence[str]], *,
                readable: Optional[Callable[[str], Optional[str]]] = None,
                choose: Optional[Mapping[str, str]] = None) -> PhotoPlan:
    """Pick, per camera, the files to calibrate with, then match frames across cameras.

    In order: keep the photo types the detector reads; split each camera's files into kinds of
    names; set aside kinds whose first file ``readable`` (e.g. :func:`photo_problem`) rejects;
    if a camera still has several kinds, keep the one kind that pairs frames with the other
    cameras. Cameras are decided against the cameras already settled, all at once per round,
    until nothing changes. When two kinds of one camera both pair, or none does, the user
    picks with ``choose={camera: pattern or file name}``. Nothing is moved or deleted.
    """
    names = sorted(files_by_camera)
    choose = dict(choose or {})
    unknown = sorted(set(choose) - set(names))
    if unknown:
        raise ValueError(f"choose names unknown camera(s) {unknown}; cameras are {names}")
    aside: Dict[str, List[Dict[str, Any]]] = {n: [] for n in names}
    kinds: Dict[str, List[_Kind]] = {}
    for n in names:
        files = sorted(files_by_camera[n])
        by_ext: Dict[str, List[str]] = {}
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in PHOTO_TYPES:
                by_ext.setdefault(ext, []).append(f)
        for ext, bad in sorted(by_ext.items()):
            aside[n].append(_Kind(f"*{ext}" if ext else "(no extension)", bad).entry(
                f"not a photo type the calibration reads ({ext or 'no extension'})"))
        kinds[n] = []
        for kind in _kinds([f for f in files if os.path.splitext(f)[1].lower() in PHOTO_TYPES]):
            problem = readable(kind.files[0]) if readable is not None else None
            if problem:
                aside[n].append(kind.entry(problem))
            else:
                kinds[n].append(kind)
    settled: Dict[str, Optional[_Kind]] = {}
    for n in names:
        if n in choose:
            hit = [k for k in kinds[n] if choose[n] == k.pattern or choose[n] in k.files
                   or choose[n] in {os.path.basename(f) for f in k.files}]
            if not hit:                    # "png" or ".png": the one kind with that extension
                ext = "." + choose[n].strip().lstrip("*").lstrip(".").lower()
                by_ext = [k for k in kinds[n]
                          if {os.path.splitext(f)[1].lower() for f in k.files} == {ext}]
                hit = by_ext if len(by_ext) == 1 else []
            if not hit:
                raise ValueError(f"choice {choose[n]!r} for camera {n!r} matches none of its "
                                 f"kinds: {[k.pattern for k in kinds[n]]}")
            settled[n] = hit[0]
            aside[n] += [k.entry(f"not chosen (you chose '{hit[0].pattern}')")
                         for k in kinds[n] if k is not hit[0]]
        elif len(kinds[n]) <= 1:
            settled[n] = kinds[n][0] if kinds[n] else None
    while True:
        others = {c: k.files for c, k in sorted(settled.items()) if k is not None}
        decided: Dict[str, Tuple[_Kind, int]] = {}
        for n in (n for n in names if n not in settled):
            counts = [_pairs_with(n, k.files, others) for k in kinds[n]]
            pairing = [i for i, c in enumerate(counts) if c > 0]
            if len(pairing) == 1:
                decided[n] = (kinds[n][pairing[0]], counts[pairing[0]])
        if not decided:
            break
        for n, (kind, count) in decided.items():
            settled[n] = kind
            aside[n] += [k.entry(f"shares no frame with the other cameras, while "
                                 f"'{kind.pattern}' shares {count}")
                         for k in kinds[n] if k is not kind]
    aside = {n: v for n, v in aside.items() if v}
    chosen = {n: (k.files if k is not None else []) for n, k in sorted(settled.items())}
    open_cams = [n for n in names if n not in settled]
    if open_cams:
        others = {c: f for c, f in chosen.items() if f}
        ask: List[Dict[str, Any]] = [{"camera": n, "options": [
            {"kind": k.pattern, "count": len(k.files), "example": os.path.basename(k.files[0]),
             "pairs_with": _pairs_with(n, k.files, others)} for k in kinds[n]]}
            for n in open_cams]
        text = (f"{len(open_cams)} camera(s) hold more than one kind of photo and the names "
                "cannot tell which to use: " + "; ".join(
                    f"'{q['camera']}' has " + " and ".join(
                        f"{o['count']} '{o['kind']}' (pairs {o['pairs_with']} frames)"
                        for o in q["options"]) for q in ask)
                + ". Choose one kind per camera with choose={camera: kind}.")
        return PhotoPlan(False, text, chosen, aside, {"cameras": ask}, None)
    notes = []
    for n in names:
        used = settled[n]
        why = ", ".join(f"{e['count']} '{e['kind']}' ({e['why']})" for e in aside.get(n, []))
        if used is None:
            notes.append(f"{n}: no usable photos, so it is left out" + (f"; set aside {why}."
                                                                         if why else "."))
        elif why:
            notes.append(f"{n}: using {len(used.files)} '{used.pattern}' photos; set aside {why}.")
    reason = " ".join(notes) or "Every camera uses all its files."
    match = match_frames({c: f for c, f in chosen.items() if f})
    if not match.ok:
        reason += " " + match.reason
    return PhotoPlan(True, reason, chosen, aside, None, match)
