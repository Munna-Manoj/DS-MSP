"""ChArUco detection from a raw image folder — MC-Calib's detection front-end in NumPy.

MC-Calib's ``apps/calibrate`` reads a folder of images and detects ChArUco corners with
``DICT_6X6_1000`` boards created by ``cv::aruco::CharucoBoard::create(n_x, n_y,
length_square, length_marker, dict)`` (``utilities.cpp:createCharucoBoards``), offsetting
each subsequent board's marker ids by the cumulative marker count. This module reproduces
that exactly with OpenCV's modern ``cv2.aruco.CharucoDetector`` API (OpenCV >= 4.7;
``interpolateCornersCharuco`` was removed at 4.13) so DS-MSP can ingest the *same raw
images* and produce the same per-(camera, frame, board) corner observations.

The 3-D object model is built directly at the metric ``square_size`` spacing (row-major
interior corners, matching MC-Calib's ``calibrated_objects_data.yml`` for a single board:
corner ``k`` at ``((k % ncx)·square_size, (k // ncx)·square_size, 0)``). Multi-board *fused*
object geometry (inter-board poses) is MC-Calib's board-group reconstruction and is out of
scope here — pass an existing `Object3D` for multi-board rigs; this module builds the
single-board object and detects corners for any board count.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..data.observations import Object3D, ObjectObs
from ..heap import release_free_heap
from .photo_set import number_frames, read_capture, split_folder

_DICT = cv2.aruco.DICT_6X6_1000


@dataclass
class BoardSpec:
    """The ChArUco geometry from MC-Calib's config (one entry per board)."""
    n_x: int
    n_y: int
    length_square: float          # marker-generation square length (e.g. 0.04)
    length_marker: float          # marker-generation marker length (e.g. 0.03)
    square_size: float            # metric spacing used for the 3-D points (e.g. 0.192)
    id_offset: Optional[int] = None  # first marker id; None = cumulative over earlier specs

    @property
    def n_corners(self) -> int:
        """Interior chessboard corner count, ``(n_x - 1) * (n_y - 1)``."""
        return (self.n_x - 1) * (self.n_y - 1)

    @property
    def n_markers(self) -> int:
        """ArUco marker count on this board, ``floor(n_x * n_y / 2)`` (markers fill the
        non-chessboard cells of the checker pattern)."""
        # DICT markers fill the non-chessboard cells: floor(n_x*n_y / 2).
        return (self.n_x * self.n_y) // 2


def _make_board(spec: BoardSpec, dictionary, id_offset: int, legacy: bool):
    ids = np.arange(spec.n_markers, dtype=np.int32) + id_offset
    board = cv2.aruco.CharucoBoard(
        (spec.n_x, spec.n_y), spec.length_square, spec.length_marker, dictionary, ids)
    # Blender benchmark images were rendered with the pre-4.7 ("legacy") corner pattern;
    # the modern constructor flips it. setLegacyPattern realigns marker/corner ids so the
    # detected charuco ids match MC-Calib's (and the legacy renderer's).
    if legacy and hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(True)
    return board


_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)


def _canonical_charuco_corners(
    corners: np.ndarray, *, opencv_version: str = cv2.__version__
) -> np.ndarray:
    """Convert raw ``CharucoDetector`` output to DS-MSP's pixel-centre convention.

    Integer pixel coordinates are pixel centres -- the convention of every camera model,
    ``findChessboardCornersSB`` and ``cornerSubPix``. Measured against rendered truth
    (5,699 corners, perspective + radial distortion + noise), OpenCV 4.x ChArUco corners sit
    (+0.491, +0.490) px off it; OpenCV 5.0.x reports them half a pixel lower, i.e. centred.
    So 4.x output is shifted by -0.5 and 5.0.x is kept. Later 5.x releases are excluded by
    the dependency ceiling until their convention is measured; unknown versions raise.
    """
    try:
        major, minor = (int(part) for part in opencv_version.split(".", 2)[:2])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot parse OpenCV version {opencv_version!r}") from exc
    out = np.asarray(corners)
    if major == 4:
        return out - np.asarray(0.5, dtype=out.dtype)
    if (major, minor) == (5, 0):
        return out
    raise ValueError(f"ChArUco pixel convention not measured for OpenCV {opencv_version}")


#: ChArUco detector settings, from fewest to most recovered corners (FR-CALIB-012):
#:
#: * ``standard`` -- OpenCV's defaults.
#: * ``refined`` -- also re-finds markers missed on the first pass from the board layout
#:   (``tryRefineMarkers``) and refines marker corners to sub-pixel (``CORNER_REFINE_SUBPIX``).
#: * ``edge`` -- ``refined`` plus ``minMarkers=1``: a ChArUco corner next to a single decoded
#:   marker is accepted, which recovers corners at the image border. It can also accept
#:   mis-detected corners; meant for a single wide lens with a robust fit.
DETECTOR_LEVELS = ("standard", "refined", "edge")
#: The workflow default for single-camera and rig calibration.
DEFAULT_DETECTOR = "refined"


def detector_level(detector: Optional[str] = None, *, tuned: Optional[bool] = None) -> str:
    """Resolve a detector setting. ``detector`` wins; otherwise the older boolean ``tuned``
    maps ``True`` to ``edge`` and ``False`` to ``standard``; with neither, ``standard``."""
    if detector is None:
        if tuned is None:
            return "standard"
        return "edge" if tuned else "standard"
    level = str(detector).strip().lower()
    if level not in DETECTOR_LEVELS:
        raise ValueError(f"ChArUco detector must be one of {', '.join(DETECTOR_LEVELS)}, "
                         f"got {detector!r}")
    return level


def make_detectors(specs: List[BoardSpec], *, legacy: bool = True,
                   detector: Optional[str] = None, tuned: Optional[bool] = None):
    """One `cv2.aruco.CharucoDetector` per board, with MC-Calib's id offsets.

    ``detector`` is one of `DETECTOR_LEVELS` (default ``standard`` here; the calibration
    workflows pass `DEFAULT_DETECTOR`). ``tuned`` is the older boolean and maps to
    ``edge`` (``True``) or ``standard`` (``False``) when ``detector`` is not given.

    Measured 2026-11-25/26 on the MC-Calib sample dataset and MC-Calib Seq03, reprojection RMS
    and corners above 5 px after calibration:

    * ``edge`` (``minMarkers=1``) on the 8-camera rig of the MC-Calib sample: RMS 0.661→0.931
      px, corners above 5 px 3→47 (up to 16 px); on Seq03 0.113→0.402 px, 0→64. ``minMarkers=1``
      alone causes it (0.885 px / 33; 0.277 px / 22). On the MC-Calib fisheye cameras it
      raised the recall of corners beyond 0.8 of the image radius from 0.24 to 0.86.
    * ``refined`` (``tryRefineMarkers`` + sub-pixel marker corners): +19 % corners on the
      8-camera rig and +12 % on Seq03, with the same fit on the corners both settings find
      (0.656/0.657 px; 0.113/0.114 px); RMS 0.684 px with 4 corners above 5 px, and
      0.147 px with 4. Sub-pixel marker corners alone: 0.650 px / 1, 0.109 px / 0.

    Historical note, not re-measured: an earlier 8-camera run saw RMS rise 0.61→0.89 px with
    the old boolean ``tuned`` (now ``edge``)."""
    level = detector_level(detector, tuned=tuned)
    dictionary = cv2.aruco.getPredefinedDictionary(_DICT)
    detectors, offset = [], 0
    for spec in specs:
        if spec.id_offset is not None:          # MC-Calib boards_index: physical board ids
            offset = spec.id_offset
        board = _make_board(spec, dictionary, offset, legacy)
        if level == "standard":
            detectors.append(cv2.aruco.CharucoDetector(board))
        else:
            cp = cv2.aruco.CharucoParameters()
            cp.tryRefineMarkers = True
            if level == "edge":
                cp.minMarkers = 1
            dp = cv2.aruco.DetectorParameters()
            dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            detectors.append(cv2.aruco.CharucoDetector(board, cp, dp))
        offset += spec.n_markers
    return detectors


def board_object_points(spec: BoardSpec) -> np.ndarray:
    """``(n_corners, 3)`` interior-corner positions at ``square_size`` spacing, row-major
    — identical to MC-Calib's single-board ``calibrated_objects_data.yml``."""
    ncx, ncy = spec.n_x - 1, spec.n_y - 1
    k = np.arange(ncx * ncy)
    return np.c_[(k % ncx) * spec.square_size,
                 (k // ncx) * spec.square_size,
                 np.zeros(ncx * ncy)].astype(float)


def single_board_object(spec: BoardSpec, object_id: int = 0) -> Object3D:
    """Build an `Object3D` for a single ChArUco board straight from the config."""
    xyz = board_object_points(spec)
    n = xyz.shape[0]
    board_ids = np.zeros(n, int)
    corner_ids = np.arange(n)
    b2o = {(0, int(c)): i for i, c in enumerate(corner_ids)}
    return Object3D(
        object_id=object_id, board_ids=[0], ref_board_id=0, T_co_b={0: np.eye(4)},
        pts_3d=xyz, pts_obj_2_board=np.c_[board_ids, corner_ids], pts_board_2_obj=b2o)


_TIMESTAMP_STEM = re.compile(r"\d{9,}[._]\d+$")          # e.g. ROS sec.nsec / sec_nsec
_CAMERA_SUFFIX = re.compile(r"(?i)(?:cam|camera)[_-]?\d+$")


def _frame_id_from_name(path: str, pattern: Optional[str] = None) -> int:
    """Read an image's frame number from its filename.

    ``pattern`` (config ``frame_pattern``) is a regex searched in the file stem; its named
    group ``frame`` (else its first group) must capture an integer. Without one, the trailing
    number is used, and names where that is ambiguous are rejected rather than guessed: no
    number, a ``sec.nsec`` timestamp (only the fraction would be read, so frames collide or
    mis-associate), or a trailing camera token (``img_7_cam1`` would read the camera id).
    Timestamp/trigger association beyond exact frame numbers must be resolved beforehand.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    if pattern:
        match = re.search(pattern, stem)
        if match is None:
            raise ValueError(f"image filename {path!r} does not match frame_pattern {pattern!r}")
        token = match.group("frame") if "frame" in match.re.groupindex else match.group(1)
        if token is None or not token.isdigit():
            raise ValueError(f"frame_pattern {pattern!r} must capture an integer frame number; "
                             f"got {token!r} from {path!r}")
        return int(token)
    if _TIMESTAMP_STEM.search(stem):
        raise ValueError(f"image filename {path!r} looks like a timestamp; set frame_pattern "
                         f"(or rename to frame numbers) so frames associate across cameras")
    if _CAMERA_SUFFIX.search(stem):
        raise ValueError(f"image filename {path!r} ends in a camera id, not a frame number; "
                         f"set frame_pattern, e.g. '(?P<frame>\\d+)_cam'")
    match = re.search(r"(\d+)$", stem)
    if match is None:
        raise ValueError(f"image filename must end in a frame number: {path!r}")
    return int(match.group(1))


def _validate_frame_names(paths, pattern: Optional[str] = None):
    """Fail before detection when two files in one camera map to the same frame. Returns the
    set of frame ids."""
    seen = {}
    for path in paths:
        frame = _frame_id_from_name(path, pattern)
        if frame in seen:
            raise ValueError(f"duplicate frame {frame}: {seen[frame]!r} and {path!r}")
        seen[frame] = path
    return set(seen)


def _validate_frame_association(frames_by_cam: Dict[int, set]) -> None:
    """A multi-camera capture must share frame ids between cameras -- rig extrinsics (and
    hand-eye linking) only come from simultaneous views. None shared means the names do not
    encode a common frame index; fail instead of calibrating cameras that never co-occur."""
    cams = [c for c, f in frames_by_cam.items() if f]
    if len(cams) < 2:
        return
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            if frames_by_cam[a] & frames_by_cam[b]:
                return
    raise ValueError("no frame index is shared between any two cameras; check the image "
                     "naming or set frame_pattern so simultaneous images get the same frame id")


def capture_photos(cam_dirs: Dict[int, str], frame_pattern: Optional[str] = None
                   ) -> Tuple[Dict[int, List[str]], Dict[str, int]]:
    """``(photos per camera, frame number per photo)`` of the camera folders, for a detection run:
    what is left out is stated on stderr, and photos that cannot be matched raise ``ValueError``
    before anything is detected."""
    photos = read_capture(cam_dirs, frame_pattern)
    for note in photos.notes:
        print(f"[ds-msp] {note}", file=sys.stderr)
    if photos.problem:
        raise ValueError(photos.problem)
    return photos.files, photos.frame_of


def report_undecoded(tasks, results) -> None:
    """State on stderr which photos had a sound header but did not decode. ``results`` are the
    per-image ``(camera, image size or None, ...)`` of ``tasks``."""
    bad = [path for (_c, path), r in zip(tasks, results) if r[1] is None]
    if bad:
        print(f"[ds-msp] {len(bad)} damaged photo{'' if len(bad) == 1 else 's'} left out, could not "
              f"be decoded: {', '.join(bad[:5])}{' and more' if len(bad) > 5 else ''}", file=sys.stderr)


def detect_image(detectors, gray: np.ndarray, *, min_corners: int = 4, subpix: bool = False
                 ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Detect every board in one image. Returns ``[(board_id, corner_ids, pts_2d), ...]``
    with ``corner_ids`` shape ``(m,)`` and ``pts_2d`` shape ``(m, 2)``.

    ``subpix=True`` runs ``cv2.cornerSubPix`` on the interpolated ChArUco corners. OFF by
    default: ``CharucoDetector`` already sub-pixel-interpolates, and a second pass measurably
    *wandered* on this wide-fisheye rig (RMS 0.89→0.93 px) — the 5px window straddles
    neighbouring corners under heavy distortion. Useful on mild-distortion images."""
    out = []
    for b, det in enumerate(detectors):
        ch_corners, ch_ids, _, _ = det.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < min_corners:
            continue
        c = ch_corners.reshape(-1, 2).astype(np.float32)
        ids = ch_ids.ravel().astype(int)
        if (len(c) != len(ids) or not np.isfinite(c).all() or len(np.unique(ids)) != len(ids)
                or np.any(ids < 0) or np.linalg.matrix_rank(c - c.mean(axis=0)) < 2):
            continue
        if hasattr(det, "getBoard"):
            board = det.getBoard()
            if (np.any(ids >= len(board.getChessboardCorners()))
                    or board.checkCharucoCornersCollinear(ids)):
                continue
        c = _canonical_charuco_corners(c)
        if subpix and len(c):                  # refines from the pixel-centre estimate
            c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), _SUBPIX_CRITERIA)
        h, w = gray.shape[:2]
        if (not np.isfinite(c).all() or np.any(c < 0)
                or np.any(c[:, 0] >= w) or np.any(c[:, 1] >= h)
                or np.linalg.matrix_rank(c - c.mean(axis=0)) < 2):
            continue
        out.append((b, ch_ids.ravel().astype(int), c.astype(float)))
    return out


_TLS = threading.local()


def detectors_key(specs: List[BoardSpec], legacy: bool, detector: str) -> tuple:
    """What the detectors a thread keeps were made from, by value: a new board list can have
    the ``id()`` of a freed one, and another board's detections must never be stored."""
    return (tuple((s.n_x, s.n_y, s.length_square, s.length_marker, s.id_offset) for s in specs),
            bool(legacy), detector)


def _thread_detectors(specs: List[BoardSpec], legacy: bool, detector: str = "standard"):
    """One detector set per worker thread, built once and reused across that thread's images
    (``CharucoDetector`` construction is non-trivial; per-image rebuilds would dominate) —
    same idea as ``rig/reconstruct.py::_thread_detectors``, mirrored here rather than shared
    because that module builds board-level (object-free) detectors while this one detects
    straight onto a known fused `Object3D`."""
    d = getattr(_TLS, "dets", None)
    key = detectors_key(specs, legacy, detector)
    if d is None or _TLS.key != key:
        d = make_detectors(specs, legacy=legacy, detector=detector)
        _TLS.dets, _TLS.key = d, key
    return d


def _detect_one_image(cam_id: int, path: str, obj: Object3D, min_corners: int, detectors,
                      frame_id: int, store_key: Optional[str] = None
                      ) -> Tuple[Optional[Tuple[int, int]], List[ObjectObs]]:
    """Detect every board in one image and map corners onto ``obj`` — the unit of work for
    both `detect_folder` (sequential) and `detect_rig` (thread-pooled, image-level
    load balancing across cameras of very different sizes). With ``store_key``
    (:func:`ds_msp.detect.store.settings_key`) an identical earlier detection is reused."""
    from .store import detect_photo

    size, hits, _ = detect_photo(path, detectors, store_key, min_corners=min_corners)
    if size is None:
        return None, []
    out: List[ObjectObs] = []
    for board_id, corner_ids, pts in hits:
        rows, uvs = [], []
        for cid, uv in zip(corner_ids, pts):
            key = (board_id, int(cid))
            if key in obj.pts_board_2_obj:
                rows.append(obj.pts_board_2_obj[key])
                uvs.append(uv)
        if len(rows) >= min_corners:
            out.append(ObjectObs(object_id=obj.object_id, cam_id=cam_id, frame_id=frame_id,
                                 point_rows=np.array(rows, int), pts_2d=np.array(uvs, float),
                                 T_c_o=None, image_path=path))
    return size, out


def detect_folder(image_dir: str, specs: List[BoardSpec], obj: Object3D, cam_id: int, *,
                  legacy: bool = True, min_corners: int = 4, pattern: str = "*",
                  progress_cb: Optional[Callable[[int, int, int, str], None]] = None,
                  frame_pattern: Optional[str] = None, detector: Optional[str] = None,
                  tuned: Optional[bool] = None) -> List[ObjectObs]:
    """Detect ChArUco corners over every image in ``image_dir`` for one camera, sequentially.

    Returns one `ObjectObs` per (frame, board), with ``point_rows`` indexing
    ``obj.pts_3d`` via ``(board_id, corner_id)`` — the same observation objects the
    keypoint reader produces, so the rest of the pipeline is untouched. ``frame_id`` is the
    raw filename index; `detect_rig` rebases it to MC-Calib's 0-indexed convention.
    ``progress_cb(cam_id, i, n, path)``, if given, fires before each image is detected — the
    per-image OpenCV detection pass is the part of a real calibration run that otherwise
    stays silent for minutes on a large image set. This is the single-camera building block;
    `detect_rig` parallelizes across every camera's images at once rather than calling
    this once per camera. ``detector`` (or the older ``tuned``) is the ChArUco detector
    setting (`make_detectors`).
    """
    from .store import settings_key

    detectors = make_detectors(specs, legacy=legacy, detector=detector, tuned=tuned)
    key = settings_key(specs, legacy=legacy, detector=detector_level(detector, tuned=tuned))
    files, _left_out = split_folder(image_dir, pattern)
    n = len(files)
    _, frame_of, _ = number_frames({cam_id: files}, frame_pattern)
    obs: List[ObjectObs] = []
    for i, path in enumerate(files, 1):
        if progress_cb is not None:
            progress_cb(cam_id, i, n, path)
        _, o = _detect_one_image(cam_id, path, obj, min_corners, detectors, frame_of[path], key)
        obs.extend(o)
    return obs


def detect_rig(root_path: str, cam_ids: List[int], specs: List[BoardSpec], obj: Object3D, *,
               cam_prefix: str = "Cam_", legacy: bool = True, min_corners: int = 4,
               progress_cb: Optional[Callable[[int, int, int, str], None]] = None,
               workers: Optional[int] = None, frame_pattern: Optional[str] = None,
               detector: Optional[str] = None, tuned: Optional[bool] = None
               ) -> Tuple[List[ObjectObs], Dict[int, Tuple[int, int]]]:
    """Detect boards across an MC-Calib camera-directory layout.

    Camera directories use ``<root_path>/<cam_prefix><cam+1:03d>/``. The result is
    ``(object_obs, img_size_per_cam)``, containing board observations and camera resolutions.

    Detection tasks span all cameras and images in a thread pool. ``workers=None``
    uses ``os.cpu_count()``; ``workers=1`` selects serial processing. Runtime depends
    on image size, detector settings, hardware, and the number of available tasks.

    ``progress_cb(cam_id, i, n, path)`` is called once per processed image from a
    worker thread. Calls are serialized by an internal lock; ``i`` counts processed
    images for that camera. Tasks are interleaved across cameras.

    ``detector`` selects the ChArUco detector settings for every camera; see
    ``make_detectors``. ``tuned`` is the older compatibility option.
    """
    from .store import settings_key

    level = detector_level(detector, tuned=tuned)
    key = settings_key(specs, legacy=legacy, detector=level)
    cam_dirs: Dict[int, str] = {}
    for c in cam_ids:
        d = os.path.join(root_path, f"{cam_prefix}{c + 1:03d}")
        if os.path.isdir(d):
            cam_dirs[c] = d

    files_by_cam, frame_of = capture_photos(cam_dirs, frame_pattern)
    tasks: List[Tuple[int, str]] = []          # round-robin (cam_id, path) list, not camera-grouped
    i = 0
    while True:
        row = [(c, files[i]) for c, files in files_by_cam.items() if i < len(files)]
        if not row:
            break
        tasks.extend(row)
        i += 1
    counts = Counter(c for c, _ in tasks)
    seen: Dict[int, int] = Counter()
    lock = threading.Lock()

    def _do(task: Tuple[int, str]):
        c, path = task
        if progress_cb is not None:
            with lock:                          # serialize both the counter and the write
                seen[c] += 1
                progress_cb(c, seen[c], counts[c], path)
        detectors = _thread_detectors(specs, legacy, level)
        return (c, *_detect_one_image(c, path, obj, min_corners, detectors, frame_of[path], key))

    n_workers = (os.cpu_count() or 4) if workers is None else workers
    if n_workers and n_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_do, tasks))
    else:
        results = [_do(t) for t in tasks]
    report_undecoded(tasks, results)

    all_obs: List[ObjectObs] = []
    img_size: Dict[int, Tuple[int, int]] = {}
    for c, wh, obs in results:
        if wh is not None and c in img_size and img_size[c] != wh:
            raise ValueError(f"camera {c} has mixed image sizes: {img_size[c]} and {wh}")
        if wh is not None and c not in img_size:
            img_size[c] = wh
        all_obs.extend(obs)
    if all_obs:                       # rebase to MC-Calib's 0-indexed frames
        base = min(o.frame_id for o in all_obs)
        for o in all_obs:
            o.frame_id -= base
    # The worker threads' image and detector buffers are freed but kept by malloc (about
    # 22 MB per thread on 5-megapixel images); hand them back before calibration starts.
    release_free_heap()
    return all_obs, img_size
