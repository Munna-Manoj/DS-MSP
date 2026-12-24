"""Looking at a folder of calibration photos before a run: which cameras it holds, whether
their frames line up, and whether the configured board is found in a few sample photos.

These are the checks that catch a wrong folder layout or a wrong board description in
seconds, before a calibration is started. They use the detector of the calibration itself
(:mod:`ds_msp.detect.charuco`) and its choice and matching of photos
(:mod:`ds_msp.detect.photo_set`), so what passes here is read the same way there.
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ..detect.charuco import BoardSpec, _make_board, make_detectors
from ..markers import DICTIONARIES, MARKER_KINDS, aruco_dictionary, dictionary_name
from ..detect.photo_set import left_out_note, read_capture, split_folder
from ..detect.photo_set import sample as sample_photos

#: Widest picture :func:`thumbnail` returns, in pixels.
THUMB_WIDTH = 640
#: Most photos of one camera the board check opens while looking for the board. In a rig each
#: camera sees the board only at some moments, so a few evenly spaced photos can all miss it.
BOARD_CHECK_MAX_PHOTOS = 60
#: cosine of 20 degrees: how well a marker's diagonal must line up with a neighbour to be a
#: corner-to-corner neighbour
_FILL_COS = 0.94
#: pairs of touching markers needed before the marker width is stated
_FILL_PAIRS = 20
#: widest middle half of the readings that still counts as one answer
_FILL_SPREAD = 0.05

_CAM_FOLDER = re.compile(r"^(?P<prefix>.*?)(?P<number>\d{3})$")


def _images(folder: Path) -> List[Path]:
    """The files of a folder that can be read as photos, in name order."""
    return [Path(p) for p in split_folder(os.fspath(folder))[0]]


def run_photos(root: Path, prefix: str, values: Dict[str, Any]) -> Dict[int, List[str]]:
    """The photos of each camera that a calibration would use, for sampling. While the cameras
    cannot be matched yet, every photo: the board and the lens can be looked at before that."""
    folders = {k: os.fspath(d) for k, d in enumerate(camera_folders(root, prefix))}
    got = read_capture(folders, values.get("frame_pattern") or None)
    if got.problem:
        return {k: split_folder(d)[0] for k, d in folders.items()}
    return got.files


def camera_folders(root: Path, prefix: str) -> List[Path]:
    """``<prefix>001``, ``002``, ... under ``root``, up to the first gap."""
    out: List[Path] = []
    while (folder := root / f"{prefix}{len(out) + 1:03d}").is_dir():
        out.append(folder)
    return out


def spread_order(n: int, first: int) -> List[int]:
    """Every index ``0..n-1`` once, coarse to fine over the capture: ``first`` evenly spaced
    indices, then the ones between them, and so on. Stopping early still covers the capture."""
    if n <= 0:
        return []
    order: List[int] = []
    seen: Set[int] = set()
    parts = max(1, min(int(first), n))
    while len(order) < n:
        for j in range(parts):
            i = min(n - 1, int((j + 0.5) * n / parts))
            if i not in seen:
                seen.add(i)
                order.append(i)
        if parts >= n:
            order.extend(i for i in range(n) if i not in seen)
            break
        parts *= 2
    return order


def guess_prefix(root: Path) -> Optional[str]:
    """The camera-folder prefix used under ``root`` (``Cam_`` for ``Cam_001``), or ``None``
    when no subfolder ends in a three-digit number. The most common prefix wins."""
    counts: Dict[str, int] = {}
    try:
        children = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return None
    for child in children:
        m = _CAM_FOLDER.match(child.name)
        if m:
            counts[m.group("prefix")] = counts.get(m.group("prefix"), 0) + 1
    return max(counts, key=lambda k: (counts[k], k == "Cam_")) if counts else None


def _subfolders(root: Path, prefix: Optional[str], used: Set[str]) -> List[Dict[str, Any]]:
    """Every visible subfolder of ``root``, in natural order: how many photos it holds and
    whether it is proposed as a camera. With at least two cameras already named alike, a folder
    named differently is proposed as not being one; otherwise any folder with photos is."""
    from .lineup import natural_key

    try:
        names = sorted((p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
                       key=natural_key)
    except OSError:
        return []
    out: List[Dict[str, Any]] = []
    for name in names:
        photos, left_out = split_folder(os.fspath(root / name))
        n_images = len(photos)
        m = _CAM_FOLDER.match(name)
        alike = len(used) < 2 or (m is not None and m.group("prefix") == prefix)
        reason = "" if n_images and alike else (
            ("holds no file that can be read as a photo" if left_out else "holds no photos")
            if not n_images else "is named differently from the other cameras")
        out.append({"name": name, "images": n_images, "proposed": not reason, "reason": reason,
                    "width": None, "height": None})
    return out


def scan_photos(root_path: str, cam_prefix: Optional[str] = None,
                frame_pattern: Optional[str] = None) -> Dict[str, Any]:
    """:func:`_scan_named`, plus what the names left out. ``folders`` lists every subfolder.
    ``needs_lineup`` says a folder with photos would not be used, so a person must say which
    folder is which camera; a prefix given explicitly is taken as that choice, and what it
    leaves out is only stated in ``notes``. ``lineup`` is what a folder of links stands for."""
    import cv2

    from .lineup import origin

    doc = _scan_named(root_path, cam_prefix, frame_pattern)
    doc.update(folders=[], needs_lineup=False, lineup=None)
    root = Path(root_path)
    if not root.is_dir():
        return doc
    doc["lineup"] = origin(root)
    doc["direct_images"] = len(_images(root))     # photos kept in the folder itself
    used = {c["folder"] for c in doc["cameras"]}
    doc["folders"] = _subfolders(root, doc["cam_prefix"], used)
    spare = [f for f in doc["folders"] if f["images"] and f["name"] not in used]
    if not spare:
        return doc
    names = ", ".join(f["name"] for f in spare[:4]) + (" and more" if len(spare) > 4 else "")
    if cam_prefix and used:
        doc["notes"].append(f"Not used, because the camera folders here start with {cam_prefix}: {names}.")
        return doc
    doc["needs_lineup"] = True
    if used:
        doc["problems"].append(f"{names} hold{'s' if len(spare) == 1 else ''} photos that would not be "
                               f"used: say which folder is which camera.")
    for f in doc["folders"]:
        if f["name"] not in used and f["images"]:
            doc["notes"] += left_out_note(f["name"], split_folder(os.fspath(root / f["name"]))[1])
        if f["images"]:
            img = cv2.imread(str(_images(root / f["name"])[0]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                f["height"], f["width"] = int(img.shape[0]), int(img.shape[1])
    return doc


def _scan_named(root_path: str, cam_prefix: Optional[str] = None,
                frame_pattern: Optional[str] = None) -> Dict[str, Any]:
    """Cameras found under ``root_path`` in the layout the calibration reads
    (``<root>/<cam_prefix>001``, ``002``, ...).

    Returns ``{"cam_prefix", "number_camera", "cameras", "shared_frames", "problems", "notes"}``.
    Each camera has ``index`` (0-based), ``folder``, ``images`` (the photos a calibration would
    use), ``width``, ``height`` (of its first photo; ``None`` if unreadable) and ``frames``.
    ``problems`` are sentences a person can act on; an empty list means the folder is ready to
    calibrate. ``notes`` say which files are left out."""
    import cv2

    root = Path(root_path)
    problems: List[str] = []
    if not root.is_dir():
        return {"cam_prefix": cam_prefix, "number_camera": 0, "cameras": [],
                "shared_frames": 0, "problems": ["This folder does not exist."], "notes": []}
    prefix = cam_prefix if cam_prefix else guess_prefix(root)
    if prefix is None:
        direct = len(_images(root))
        hint = (f"It holds {direct} images directly: put each camera's images in its own "
                f"subfolder, Cam_001, Cam_002 and so on." if direct else
                "Expected one subfolder per camera, named Cam_001, Cam_002 and so on.")
        return {"cam_prefix": None, "number_camera": 0, "cameras": [], "shared_frames": 0,
                "problems": ["No camera folders found here. " + hint], "notes": []}

    cameras: List[Dict[str, Any]] = []
    folders = camera_folders(root, prefix)
    capture = read_capture({k: os.fspath(d) for k, d in enumerate(folders)}, frame_pattern)
    for index, folder in enumerate(folders):
        files = capture.files.get(index, [])
        width = height = None
        if files:
            img = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                height, width = int(img.shape[0]), int(img.shape[1])
            else:
                problems.append(f"{folder.name}: {os.path.basename(files[0])} could not be read as an image.")
        elif not split_folder(os.fspath(folder))[1]:
            problems.append(f"{folder.name} holds no images.")
        cameras.append({"index": index, "folder": folder.name, "images": len(files),
                        "width": width, "height": height, "frames": len(capture.frames(index))})
    if capture.problem:
        problems.append(capture.problem[0].upper() + capture.problem[1:] + ".")
    if not cameras:
        problems.append(f"No folder named {prefix}001 here. Camera folders are numbered from "
                        f"001 with no gaps.")
    extra = sorted(p.name for p in root.iterdir() if p.is_dir()
                   and p.name.startswith(prefix) and _CAM_FOLDER.match(p.name)
                   and int(_CAM_FOLDER.match(p.name).group("number")) > len(cameras))
    if cameras and extra:
        problems.append(f"{', '.join(extra[:4])} {'is' if len(extra) == 1 else 'are'} not "
                        f"used: the numbering stops at {cameras[-1]['folder']}.")
    seen: Dict[int, int] = {}
    for index in range(len(cameras)):
        for f in capture.frames(index):
            seen[f] = seen.get(f, 0) + 1
    shared = sum(1 for n in seen.values() if n >= 2)
    return {"cam_prefix": prefix, "number_camera": len(cameras), "cameras": cameras,
            "shared_frames": shared, "problems": problems, "notes": capture.notes}


def board_specs(values: Dict[str, Any]) -> List[BoardSpec]:
    """The boards a config describes, from its form values (defaults as in the loader)."""
    n = int(values.get("number_board") or 1)
    nx, ny = int(values.get("number_x_square") or 5), int(values.get("number_y_square") or 5)
    ls, lm = float(values.get("length_square") or 0.04), float(values.get("length_marker") or 0.03)
    sq = float(values.get("square_size") or 1.0)
    nx_pb = list(values.get("number_x_square_per_board") or [])
    ny_pb = list(values.get("number_y_square_per_board") or [])
    dictionary = dictionary_name(values.get("charuco_dictionary") or None)
    dict_pb = [dictionary_name(d) for d in values.get("charuco_dictionary_per_board") or []]
    specs = [BoardSpec(n_x=int(nx_pb[b]) if b < len(nx_pb) else nx,
                       n_y=int(ny_pb[b]) if b < len(ny_pb) else ny,
                       length_square=ls, length_marker=lm, square_size=sq,
                       dictionary=dict_pb[b] if b < len(dict_pb) else dictionary)
             for b in range(n)]
    index = list(values.get("boards_index") or [])
    if len(index) == n:
        per_board = (nx * ny) // 2
        for spec, phys in zip(specs, index):
            spec.id_offset = int(phys) * per_board
    return specs


def board_detectors(values: Dict[str, Any], specs):
    """The ChArUco detectors the calibration itself will use for these settings: the configured
    ``charuco_detector`` level (default :data:`~ds_msp.detect.charuco.DEFAULT_DETECTOR`) and
    ``charuco_legacy`` pattern, so a board check finds what the run will find."""
    from ..detect.charuco import DEFAULT_DETECTOR

    level = values.get("charuco_detector")
    level = str(level).strip().lower() if level not in (None, "") else DEFAULT_DETECTOR
    legacy = values.get("charuco_legacy")
    legacy = True if legacy in (None, "") else str(legacy).strip().lower() not in ("false", "0", "no")
    return make_detectors(specs, detector=level, legacy=legacy)


_WARMING: set = set()
_WARMING_LOCK = threading.Lock()


def warm_detections(root_path: str, values: Dict[str, Any], *, background: bool = True
                    ) -> Optional[threading.Thread]:
    """Detect the board in every photo of every camera into the detection store
    (:mod:`ds_msp.detect.store`), in a background thread by default, so the calibration that
    follows starts with its detection done. Started once per photo folder and board setting
    at a time; does nothing when the store is off. Changes no result."""
    from ..detect.store import cache_dir, prefetch

    if cache_dir() is None:
        return None
    root = Path(root_path)
    prefix = values.get("cam_prefix") or guess_prefix(root) or "Cam_"
    specs = board_specs(values)
    key = board_store_key(values, specs)
    n_cam = int(values.get("number_camera") or 0)
    if n_cam <= 0:
        n_cam = sum(1 for _ in root.glob(f"{prefix}[0-9][0-9][0-9]"))
    photos = run_photos(root, prefix, values)
    # the photos themselves, not links to them: a caller may remove its link folder (the
    # assistant's inspect_photos does) while this runs, and the store is keyed by content
    paths = [os.path.realpath(p) for c in range(n_cam) for p in photos.get(c, [])]
    tag = (str(root.resolve()), key)
    with _WARMING_LOCK:
        if tag in _WARMING:
            return None
        _WARMING.add(tag)

    def work() -> None:
        try:
            prefetch(paths, lambda: board_detectors(values, specs), key,
                     workers=max(1, (os.cpu_count() or 2) - 1))
        finally:
            with _WARMING_LOCK:
                _WARMING.discard(tag)

    if not background:
        work()
        return None
    thread = threading.Thread(target=work, name="ds-msp-warm-detections", daemon=True)
    thread.start()
    return thread


def board_store_key(values: Dict[str, Any], specs) -> str:
    """The detection store key (:mod:`ds_msp.detect.store`) of :func:`board_detectors`, so a
    board check and the calibration share each photo's detection."""
    from ..detect.charuco import DEFAULT_DETECTOR
    from ..detect.store import settings_key

    level = values.get("charuco_detector")
    level = str(level).strip().lower() if level not in (None, "") else DEFAULT_DETECTOR
    legacy = values.get("charuco_legacy")
    legacy = True if legacy in (None, "") else str(legacy).strip().lower() not in ("false", "0", "no")
    return settings_key(specs, legacy=legacy, detector=level)


def check_board(root_path: str, values: Dict[str, Any], *, per_camera: int = 4,
                max_cameras: int = 12, max_photos: int = BOARD_CHECK_MAX_PHOTOS) -> Dict[str, Any]:
    """Detect the configured board in a few photos of each camera, spread over the capture:
    photos are opened coarse to fine (:func:`spread_order`) until the board was found in
    ``per_camera`` of them or ``max_photos`` were tried.

    Returns ``{"cameras": [{"index", "folder", "tried", "found", "corners_max", "corners_of",
    "sample"}], "found", "tried", "message"}``. ``found`` counts photos where at least one
    board was detected; a board description that does not match the printed target finds none.
    ``sample`` is the tried photo with the most corners: its place in the folder listing
    (``photo``), its size, the pixel of every corner found, for drawing them on it, and the
    index of the board each corner belongs to (``boards``). ``shown`` is the place of a photo
    that was tried, the sample's when there is one, so a thumbnail never shows an unchecked
    photo."""

    from ..detect.store import detect_photo, prefetch

    root = Path(root_path)
    prefix = values.get("cam_prefix") or guess_prefix(root) or "Cam_"
    specs = board_specs(values)
    detectors = board_detectors(values, specs)
    key = board_store_key(values, specs)
    most = max(s.n_corners for s in specs)
    n_try = int(values.get("number_camera") or 0) or max_cameras
    photos = run_photos(root, prefix, values)
    ahead: List[str] = []                 # the photos the loop below opens first, in parallel
    for index in range(min(n_try, max_cameras)):
        cands = photos.get(index, [])
        ahead += [cands[i] for i in spread_order(len(cands), per_camera)[:2 * per_camera]]
    prefetch(ahead, lambda: board_detectors(values, specs), key)
    rows: List[Dict[str, Any]] = []
    total_found = total_tried = 0
    n_cam = int(values.get("number_camera") or 0) or max_cameras
    for index in range(min(n_cam, max_cameras)):
        folder = root / f"{prefix}{index + 1:03d}"
        files = _images(folder)
        if not files:
            if folder.is_dir() or index < int(values.get("number_camera") or 0):
                rows.append({"index": index, "folder": folder.name, "tried": 0, "found": 0,
                             "corners_max": 0, "corners_of": most, "sample": None,
                             "shown": None, "boards_seen": [], "boards_of": len(specs)})
            continue
        found = best = tried = 0
        seen: Set[int] = set()
        first: Optional[int] = None
        sample: Optional[Dict[str, Any]] = None
        place = {os.fspath(f): k for k, f in enumerate(files)}     # as the thumbnails count
        candidates = photos.get(index, [])
        for i in spread_order(len(candidates), per_camera):
            if found >= per_camera or tried >= max_photos:
                break
            size, hits, _ = detect_photo(candidates[i], detectors, key)
            if size is None:                              # damaged: the next photo takes its place
                continue
            f, k = Path(candidates[i]), place[candidates[i]]
            tried += 1
            first = k if first is None else first
            if hits:
                found += 1
                seen.update(int(b) for b, _ids, _p in hits)
                n = sum(len(ids) for _b, ids, _p in hits)
                if sample is None or n > len(sample["corners"]):
                    # the photo that shows the most corners, with where they were found
                    sample = {"photo": k, "file": f.name,
                              "width": size[0], "height": size[1],
                              "corners": [[round(float(u), 1), round(float(v), 1)]
                                          for _b, _ids, pts in hits for u, v in pts],
                              "boards": [int(b) for b, ids, _pts in hits for _ in ids]}
                best = max(best, max(len(ids) for _b, ids, _p in hits))
        rows.append({"index": index, "folder": folder.name, "tried": tried, "found": found,
                     "corners_max": best, "corners_of": most, "sample": sample,
                     "shown": sample["photo"] if sample else first,
                     "boards_seen": sorted(seen), "boards_of": len(specs)})
        total_found += found
        total_tried += tried
    hint: Optional[str] = None
    if total_tried == 0:
        message = "No photos to try."
    elif total_found == 0 or _only_scraps(rows, most):
        names = sorted({s.dictionary for s in specs})
        if total_found == 0:
            lead = "The board was not found in any sample photo."
        else:
            lead = (f"The board was found in only {total_found} of {total_tried} sample photos, "
                    f"with at most {max(r['corners_max'] for r in rows)} of its {most} corners.")
        message = (lead + " Check the number of squares across and down, and that the target "
                   f"is a ChArUco board with {' or '.join(names)} markers.")
        tried_paths = [p for index in range(min(n_cam, max_cameras))
                       for p in [photos.get(index, [])[i] for i in
                                 spread_order(len(photos.get(index, [])), 2)[:2]]]
        hint = board_hint(tried_paths[:BOARD_HINT_PHOTOS], values, specs)
        if hint:
            message = lead + " " + hint
    elif total_found < total_tried:
        message = (f"The board was found in {total_found} of {total_tried} sample photos. Some "
                   f"photos without the board are normal.")
    else:
        message = f"The board was found in all {total_tried} sample photos."
    result = {"cameras": rows, "found": total_found, "tried": total_tried, "message": message}
    if hint:
        result["hint"] = hint
    return result


#: Photos a failed board check reads again to say why: enough to see one board, few enough
#: to answer in about a second.
BOARD_HINT_PHOTOS = 6

#: A check that finds the board in at most this share of the photos, and never with more than
#: :data:`SCRAP_CORNERS` of its corners, has found scraps: a few corners that another board's
#: markers happen to give. It is reported, and explained like a check that found nothing.
SCRAP_PHOTOS = 0.25
SCRAP_CORNERS = 0.3


def _only_scraps(rows: List[Dict[str, Any]], most: int) -> bool:
    found = sum(r["found"] for r in rows)
    tried = sum(r["tried"] for r in rows)
    best = max((r["corners_max"] for r in rows), default=0)
    return 0 < found <= SCRAP_PHOTOS * tried and best <= SCRAP_CORNERS * most


def _read_markers(grays, dictionary) -> List[int]:
    import cv2

    aruco = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    ids: List[int] = []
    for gray in grays:
        _c, found, _r = aruco.detectMarkers(gray)
        if found is not None:
            ids += [int(i) for i in found.ravel()]
    return ids


def seen_dictionary(grays, *, skip=()) -> Optional[tuple]:
    """The dictionary whose markers these photos show, as ``(name, ids)``: of each kind of
    marker the largest dictionary is read, and the one that reads the most markers, at least 4
    and twice as many as any other, wins; then the smallest dictionary of that kind that holds
    every number seen is named. ``None`` when no dictionary stands out."""
    counts = []
    for name in MARKER_KINDS:
        if name in skip:
            continue
        ids = _read_markers(grays, aruco_dictionary(name))
        counts.append((len(ids), name, ids))
    counts.sort(reverse=True)
    if not counts or counts[0][0] < 4 or (len(counts) > 1 and counts[0][0] < 2 * counts[1][0]):
        return None
    _n, name, ids = counts[0]
    if name.endswith("_1000"):
        kind = name[:-len("1000")]
        for size in (50, 100, 250, 1000):
            if max(ids) < size and f"{kind}{size}" in DICTIONARIES:
                return f"{kind}{size}", ids
    return name, ids


def _legacy(values: Dict[str, Any]) -> bool:
    legacy = values.get("charuco_legacy")
    return True if legacy in (None, "") else str(legacy).strip().lower() not in ("false", "0", "no")


def board_hint(paths: List[str], values: Dict[str, Any], specs) -> Optional[str]:
    """Why these ChArUco settings find no board, when the photos say so: the markers come from
    another dictionary, they carry other numbers than the settings expect (a board from later
    in a printed set), the board was drawn with the other ChArUco layout, or it has fewer
    markers than the settings describe (fewer squares). ``None`` when the photos show no
    markers, or no single change explains it."""
    import cv2

    from ..detect.store import detect_photo

    grays = [g for g in (cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths) if g is not None]
    if not grays:
        return None
    names = sorted({s.dictionary for s in specs})
    ids: List[int] = []
    for name in names:
        ids += _read_markers(grays, aruco_dictionary(name))
    if len(ids) < 4:
        other = seen_dictionary(grays, skip=names)
        if other is None:
            return None
        name, seen = other
        return (f"The photos show {name} markers (numbered {min(seen)} to {max(seen)}), not "
                f"{' or '.join(names)}. Set the marker dictionary to {name}.")
    expect: List[int] = []
    for spec in specs:          # a board without a first ID follows the one before it
        start = spec.id_offset if spec.id_offset is not None else len(expect) and expect[-1] + 1
        expect += range(start, start + spec.n_markers)
    expect.sort()
    lo, hi = min(ids), max(ids)
    inside = sum(1 for i in ids if expect[0] <= i <= expect[-1])
    if inside < len(ids) / 2:
        per_board = specs[0].n_markers
        text = (f"The photos show markers numbered {lo} to {hi}; these settings expect "
                f"{expect[0]} to {expect[-1]}.")
        if per_board and lo // per_board == hi // per_board:
            text += (f" If that is the board numbered {lo // per_board} of its printed set, "
                     f"turn on \"My board was not printed with the usual settings\" and set "
                     f"its number to {lo // per_board}.")
        return text
    flipped = not _legacy(values)
    other = dict(values, charuco_legacy=flipped)
    detectors = board_detectors(other, specs)
    key = board_store_key(other, specs)
    for path in paths:
        _size, hits, _ = detect_photo(path, detectors, key)
        if hits:
            name = "the legacy layout" if flipped else "the OpenCV 4.6+ layout"
            return (f"The markers are there, but the board was drawn with {name}. "
                    f"{'Turn on' if flipped else 'Turn off'} \"Board made with OpenCV before "
                    "4.7\" under Corner detection.")
    first = specs[0]
    start = expect[0]
    if hi - start + 1 < first.n_markers:
        return (f"The photos show markers numbered {lo} to {hi} only, but a board of "
                f"{first.n_x} × {first.n_y} squares has {first.n_markers} markers ({start} to "
                f"{start + first.n_markers - 1}). Check the number of squares across and down: "
                "the board in the photos may be smaller.")
    return None


def thumbnail(root_path: str, cam: int, photo: int = 0, cam_prefix: Optional[str] = None,
              max_width: int = THUMB_WIDTH) -> Optional[bytes]:
    """Photo number ``photo`` (in file-name order) of camera ``cam`` as a JPEG at most
    ``max_width`` wide, or ``None`` when there is no such readable photo."""
    root = Path(root_path)
    prefix = cam_prefix or guess_prefix(root) or "Cam_"
    return folder_thumbnail(root / f"{prefix}{cam + 1:03d}", photo, max_width)


def folder_thumbnail(folder: Path, photo: int = 0, max_width: int = THUMB_WIDTH) -> Optional[bytes]:
    """Photo number ``photo`` of a folder as a JPEG at most ``max_width`` wide, or ``None``."""
    import cv2

    files = _images(folder)
    if not 0 <= photo < len(files):
        return None
    img = cv2.imread(os.fspath(files[photo]), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, max(1, round(h * max_width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else None


def _marker_cells(n_x: int, n_y: int) -> Dict[int, tuple]:
    """Board cell ``(column, row)`` of each marker of an ``n_x`` by ``n_y`` board, as the
    detector lays it out."""
    import numpy as np

    # the cells are the same in every dictionary; the largest one holds the most markers
    board = _make_board(BoardSpec(n_x, n_y, 1.0, 0.75, 1.0), aruco_dictionary("DICT_4X4_1000"),
                        0, True)
    ids = np.asarray(board.getIds()).ravel()
    return {int(i): (int(np.floor(np.mean(c[:, 0]))), int(np.floor(np.mean(c[:, 1]))))
            for i, c in zip(ids, board.getObjPoints())}


def _neighbours(centres) -> List[tuple]:
    """Pairs ``(a, b)`` of markers that sit next to each other in a photo: up to four nearest,
    no further than 1.9 times the nearest one."""
    import numpy as np

    d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return [(a, int(b)) for a in range(len(centres)) for b in np.argsort(d[a])[:4]
            if d[a, b] <= 1.9 * d[a].min()]


def _groups(n: int, pairs: List[tuple]) -> List[List[int]]:
    """Markers joined by neighbour pairs: each group is one board in one photo."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[find(a)] = find(b)
    out: Dict[int, List[int]] = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def _marker_fill(quads, centres) -> List[float]:
    """Marker width over square width, once per pair of markers that touch at a corner.

    Two such markers lie on one diagonal of the board: along it come the diagonal of one
    marker, a gap, and the diagonal of the other. The three lengths sit next to each other on
    one line, so the lens and the tilt of the board stretch them alike, and
    ``diagonal / (diagonal + gap)`` is the ratio the board was printed with."""
    import numpy as np

    out: List[float] = []
    d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    for a in range(len(centres)):
        for b in np.argsort(d[a])[:4]:
            b = int(b)
            if b < a or d[a, b] > 1.3 * d[a].min() or d[a, b] > 1.3 * d[b].min():
                continue
            ka = int(np.argmin(np.linalg.norm(quads[a] - centres[b], axis=1)))
            kb = int(np.argmin(np.linalg.norm(quads[b] - centres[a], axis=1)))
            pa, pb = quads[a, ka], quads[b, kb]
            along = (centres[b] - centres[a]) / d[a, b]
            da, db = quads[a, ka] - quads[a, (ka + 2) % 4], quads[b, (kb + 2) % 4] - quads[b, kb]
            la, lb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
            # markers in one row or column are neighbours too; their diagonals point 45 degrees
            # away from the line that joins them
            if min(float(da @ along) / la, float(db @ along) / lb) < _FILL_COS:
                continue
            diagonal = 0.5 * (la + lb)
            out.append(diagonal / (diagonal + float((pb - pa) @ along)))
    return out


def _layout_score(n_x: int, n_y: int, views: List[tuple]) -> float:
    """Share of marker pairs that are neighbours in a photo and also neighbours on an ``n_x`` by
    ``n_y`` board. Uses only which markers are next to which, so lens distortion does not
    matter. Pairs of consecutive markers are left out (they are neighbours on a board of any
    width), and so are pairs from two different boards."""
    cells = _marker_cells(n_x, n_y)
    per_board = (n_x * n_y) // 2
    good = total = 0
    for ids, centres, _clear in views:
        for a, b in _neighbours(centres):
            if abs(int(ids[a]) - int(ids[b])) == 1 or ids[a] // per_board != ids[b] // per_board:
                continue
            total += 1
            ca, cb = cells[int(ids[a]) % per_board], cells[int(ids[b]) % per_board]
            good += abs(ca[0] - cb[0]) + abs(ca[1] - cb[1]) == 2
    return good / total if total >= 6 else 0.0


def find_board(root_path: str, values: Dict[str, Any], *, photos: int = 48,
               max_cameras: int = 8) -> Dict[str, Any]:
    """Work out the number of squares across and down from the markers in a few photos.

    A ChArUco board numbers its markers row by row. The markers that sit together in a photo
    are one board; when a photo shows a whole board, the run of numbers in that group is the
    marker count of a board. Which numbers sit next to each other then fixes how many squares
    a row has, and the marker count fixes the number of rows. Only which markers are neighbours
    is used, so the lens does not matter. Boards of one target are taken to be alike. About
    ``photos`` photos are read, spread over the first ``max_cameras`` cameras.

    Returns ``{"ok", "number_x_square", "number_y_square", "boards_seen", "markers", "photos",
    "marker_fill", "marker_fill_pairs", "message"}``; ``ok`` is false, with the reason in
    ``message``, when the photos do not settle it: the size is not guessed. ``marker_fill`` is
    the marker width over the square width measured in the same photos, whether or not the size
    was settled; it is ``None`` when too few markers touch or the readings disagree. When the
    configured dictionary reads no board but another one does (:func:`seen_dictionary`), the
    board is found with that one and ``charuco_dictionary`` names it."""
    import cv2
    import numpy as np

    root = Path(root_path)
    prefix = values.get("cam_prefix") or guess_prefix(root) or "Cam_"
    params = cv2.aruco.DetectorParameters()
    # marker corners to a fraction of a pixel: the marker width is measured from them
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = dictionary_name(values.get("charuco_dictionary") or None)
    detector = cv2.aruco.ArucoDetector(aruco_dictionary(dictionary), params)
    views: List[tuple] = []          # one per board per photo: ids, centres, clear of the border
    kept: List[Any] = []             # the first few photos, to look for another dictionary
    fills: List[float] = []
    seen: set = set()
    tried = 0
    n_cam = min(max_cameras, max(1, int(values.get("number_camera") or 1)))
    per_camera = max(6, photos // n_cam)
    by_camera = run_photos(root, prefix, values)
    for index in range(n_cam):
        for _path, gray in sample_photos(by_camera.get(index, []), per_camera):
            tried += 1
            if len(kept) < BOARD_HINT_PHOTOS:
                kept.append(gray)
            corners, ids, _rejected = detector.detectMarkers(gray)
            if ids is None or len(ids) < 4:
                continue
            ids = np.asarray(ids, int).ravel()
            quads = np.array([np.asarray(c, float).reshape(4, 2) for c in corners])
            centres = quads.mean(axis=1)
            side = np.linalg.norm(quads[:, 0] - quads[:, 1], axis=1)
            h, w = gray.shape[:2]
            fills.extend(_marker_fill(quads, centres))
            for group in _groups(len(ids), _neighbours(centres)):
                if len(group) < 4:
                    continue                      # a stray reading, or too little of a board
                g = np.array(group)
                margin = 1.5 * float(np.median(side[g]))
                clear = bool((quads[g, :, 0].min() > margin) and (quads[g, :, 1].min() > margin)
                             and (quads[g, :, 0].max() < w - margin) and (quads[g, :, 1].max() < h - margin))
                views.append((ids[g], centres[g], clear))
                seen.update(int(i) for i in ids[g])
    out: Dict[str, Any] = {"ok": False, "number_x_square": None, "number_y_square": None,
                           "boards_seen": 0, "markers": len(seen), "photos": tried,
                           "marker_fill": None, "marker_fill_pairs": len(fills)}
    if len(fills) >= _FILL_PAIRS:
        low, mid, high = np.percentile(fills, [25, 50, 75])
        if high - low <= _FILL_SPREAD and 0.2 < mid < 0.98:
            out["marker_fill"] = round(float(mid), 3)
    if not views:
        other = None if "charuco_dictionary_found" in values else seen_dictionary(kept, skip=[dictionary])
        if other is not None:
            found = find_board(root_path, {**values, "charuco_dictionary": other[0],
                                           "charuco_dictionary_found": True},
                               photos=photos, max_cameras=max_cameras)
            found["charuco_dictionary"] = other[0]
            found["message"] = (f"The photos show {other[0]} markers, not {dictionary}. "
                                + found["message"])
            return found
        out["message"] = ("No board markers were found in the sample photos. The target must be a "
                          f"ChArUco board with {dictionary} markers, or with markers of another "
                          "dictionary that the photos show clearly.")
        return out
    unsettled = ("The photos do not settle the board size: none of the sample photos shows a "
                 "whole board clear of the picture's edge. Count the squares across and down "
                 "and enter them.")
    # A group that holds every number in its range is a whole board, or a whole part of one.
    # The marker count of a board is the range seen that way at least twice, clear of the edge.
    runs: Dict[int, List[bool]] = {}
    for ids, _c, clear in views:
        span = int(ids.max() - ids.min() + 1)
        if span == len(ids):
            runs.setdefault(span, []).append(clear)
    supported = {span: len(flags) for span, flags in runs.items() if len(flags) >= 2 and any(flags)}
    if not supported:
        out["message"] = unsettled
        return out
    per_board = max(supported)
    if len({i // per_board for i in seen}) > 1:
        # several boards: the count seen most often is one board; larger runs are boards that
        # sit side by side, and must then be whole multiples of it
        per_board = max(supported, key=lambda span: (supported[span], span))
        if any(span > per_board and span % per_board for span in supported):
            out["message"] = unsettled
            return out
    best = sorted(((_layout_score(nx, ny, views), nx, ny) for nx in range(3, 25) for ny in range(2, 41)
                   if (nx * ny) // 2 == per_board), reverse=True)
    if not best or best[0][0] < 0.85 or (len(best) > 1 and best[1][0] > best[0][0] - 0.15):
        out["message"] = unsettled
        return out
    _score, nx, ny = best[0]
    numbers = sorted({int(i) // per_board for i in seen})
    boards = len(numbers)
    out.update(ok=True, number_x_square=nx, number_y_square=ny, boards_seen=boards,
               boards_index=numbers,              # printed board numbers (first marker / count)
               message=f"The board has {nx} squares across and {ny} down ({per_board} markers)."
               if boards == 1 else
               f"Each board has {nx} squares across and {ny} down ({per_board} markers). "
               f"{boards} different boards appear in the sample photos.")
    return out
