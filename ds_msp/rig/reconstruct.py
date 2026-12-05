"""Multi-board fused-object reconstruction from raw detections — MC-Calib's
``calibrate3DObjects`` stage (McCalib.cpp:765-956) in NumPy.

MC-Calib does not need the fused 3-D object up front: it *reconstructs* it. After the
per-camera intrinsics are bootstrapped, every board is resected by PnP (``T_c_b``), the
inter-board relative poses are averaged over all images that see a board pair
(``computeBoardsPairPose`` -> ``initInterTransform``), and the boards are fused into one
rigid point cloud per covisibility component (``init3DObjects`` -> :func:`object3d.build_objects`).

This module reproduces that for ``number_board > 1`` so a multi-board rig calibrates
straight from a raw image folder (or pre-detected keypoints) — no pre-built
``calibrated_objects_data.yml`` required. The bootstrap intrinsics are only used to recover
the object geometry; the per-camera native models + extrinsics are re-optimized by the
joint BA downstream, exactly as MC-Calib refines after this stage.

Convention: a single rigid calibration object is assumed (the largest covisibility
component); a board that is never co-observed with the others forms its own component and is
dropped with a warning, matching the "one object per connected component, pick the rig's"
intent of the rig pipeline (which carries ``object_id = 0``).
"""

from __future__ import annotations

import glob
import os
import threading
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..calib.camera_seed import fit_camera_views
from ..heap import release_free_heap
from ..detect.charuco import (BoardSpec, _frame_id_from_name, _validate_frame_association,
                              _validate_frame_names, board_object_points,
                             detect_image, detector_level, make_detectors)
from ..io.mccalib import keypoint_pixel_shift
from .object3d import build_objects
from .pose_init import robust_pose_irls
from .types import BoardObs, Object3D, ObjectObs

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class NoBoardDetected(ValueError):
    """Detection found the configured boards in no image: nothing to reconstruct from."""


def _T_from_rt(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


_TLS = threading.local()


def _thread_detectors(specs, legacy, detector):
    """One detector set per worker thread, built once and reused across that thread's images
    (CharucoDetector construction is non-trivial; per-image rebuilds would dominate)."""
    d = getattr(_TLS, "dets", None)
    if d is None or _TLS.key != (id(specs), legacy, detector):
        d = make_detectors(specs, legacy=legacy, detector=detector)
        _TLS.dets, _TLS.key = d, (id(specs), legacy, detector)
    return d


def _detect_one_image(root_path, c, path, specs, cam_prefix, legacy, min_corners, subpix, detector,
                      frame_pattern=None):
    """Detect every board in one image — the unit of work for image-level load balancing (the
    big 2592px cameras have far more work than the 640px ones, so balancing per image, not per
    camera, keeps every core busy)."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return c, None, []
    dets = _thread_detectors(specs, legacy, detector)
    frame_id = _frame_id_from_name(path, frame_pattern)
    out = []
    for board_id, corner_ids, pts in detect_image(dets, gray, min_corners=min_corners,
                                                   subpix=subpix):
        out.append(BoardObs(cam_id=c, frame_id=frame_id, board_id=board_id,
                            corner_ids=corner_ids, pts_2d=pts, image_path=path))
    return c, (gray.shape[1], gray.shape[0]), out


def detect_board_obs_images(root_path: str, cam_ids: List[int], specs: List[BoardSpec], *,
                            cam_prefix: str = "Cam_", legacy: bool = True,
                            min_corners: int = 6, subpix: bool = False,
                            tuned: Optional[bool] = None, detector: Optional[str] = None,
                            workers: Optional[int] = None, progress_cb=None,
                            frame_pattern: Optional[str] = None
                            ) -> Tuple[List[BoardObs], Dict[int, Tuple[int, int]]]:
    """Detect per-board ChArUco corners over ``<root>/<cam_prefix><cam+1:03d>/`` — the raw,
    *object-free* detections needed to reconstruct the fused object. Returns
    ``(board_obs, img_size)`` with ``board_obs`` carrying ``corner_ids`` / ``pts_2d`` and a
    not-yet-filled ``T_c_b`` (frame ids rebased to MC-Calib's 0-indexed convention).

    Detection is **parallelised across cameras** (one thread per camera; OpenCV's detector
    releases the GIL, so threads scale near-linearly with cores) — the dominant end-to-end
    cost, cut ~3.5x on an 8-camera rig. ``subpix`` adds ``cv2.cornerSubPix`` refinement.

    ``progress_cb(cam_id, i, n, path)``, if given, fires once per completed image (serialized
    under a lock, same contract as ``detect.charuco.detect_rig``) — this path used to run
    completely silently (no progress at all) despite being the one every raw-image multi-board
    config actually hits, which read as "detection went sequential/stuck" even though the
    underlying work was already parallel. Tasks are also **round-robin interleaved across
    cameras** rather than grouped camera-by-camera: a flat per-camera-block task list drains
    camera 0's whole directory before camera 1 is ever touched, so the live progress readout
    showed a strictly sequential "cam 0 done, then cam 1 starts, ..." sweep even though the
    wall-clock work underneath was genuinely parallel — honest progress needs honest ordering."""
    level = detector_level(detector, tuned=tuned)
    if workers is None:
        workers = (os.cpu_count() or 4)
    files_by_cam: Dict[int, List[str]] = {}
    frames_by_cam: Dict[int, set] = {}
    for c in cam_ids:
        cam_dir = os.path.join(root_path, f"{cam_prefix}{c + 1:03d}")
        if not os.path.isdir(cam_dir):
            continue
        files = sorted(f for f in glob.glob(os.path.join(cam_dir, "*"))
                       if f.lower().endswith(_IMG_EXT))
        if files:
            frames_by_cam[c] = _validate_frame_names(files, frame_pattern)
            files_by_cam[c] = files
    _validate_frame_association(frames_by_cam)
    # round-robin (image-index-major, not camera-major) so parallel progress is visibly
    # interleaved across cameras instead of draining one camera's directory before the next.
    tasks = []
    i = 0
    while True:
        row = [(c, files[i]) for c, files in files_by_cam.items() if i < len(files)]
        if not row:
            break
        tasks.extend(row)
        i += 1

    counts = Counter(c for c, _ in tasks)
    seen = Counter()
    lock = threading.Lock()

    def _do(t):
        c, path = t
        if progress_cb is not None:
            with lock:
                seen[c] += 1
                progress_cb(c, seen[c], counts[c], path)
        return _detect_one_image(root_path, c, path, specs, cam_prefix, legacy,
                                 min_corners, subpix, level, frame_pattern)

    if workers and workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_do, tasks))
    else:
        results = [_do(t) for t in tasks]

    all_obs: List[BoardObs] = []
    img_size: Dict[int, Tuple[int, int]] = {}
    for c, wh, obs in results:
        if wh is not None and c in img_size and img_size[c] != wh:
            raise ValueError(f"camera {c} has mixed image sizes: {img_size[c]} and {wh}")
        if wh is not None and c not in img_size:
            img_size[c] = wh
        all_obs.extend(obs)
    if all_obs:
        base = min(o.frame_id for o in all_obs)
        for o in all_obs:
            o.frame_id -= base
    release_free_heap()               # the worker threads' image/detector buffers (see ds_msp.heap)
    return all_obs, img_size


def detect_board_obs_keypoints(keypoints_path: str, pixel_convention: Optional[str] = None
                               ) -> Tuple[List[BoardObs], Dict[int, Tuple[int, int]]]:
    """Read board-level detections from MC-Calib ``detected_keypoints_data.yml`` (one
    :class:`BoardObs` per stored (camera, frame, board) entry). Unlike
    :func:`io.mccalib._load_detections` this keeps the boards *separate* (no object needed),
    which is what reconstruction consumes. Pixels are converted to ``pixel_center`` (see
    :func:`io.mccalib.keypoint_pixel_shift`)."""
    fs = cv2.FileStorage(keypoints_path, cv2.FILE_STORAGE_READ)
    shift = keypoint_pixel_shift(fs, pixel_convention, path=keypoints_path)
    nb = int(fs.getNode("nb_camera").real())
    all_obs: List[BoardObs] = []
    img_size: Dict[int, Tuple[int, int]] = {}
    for ci in range(nb):
        cn = fs.getNode(f"camera_{ci}")
        img_size[ci] = (int(cn.getNode("img_width").real()),
                        int(cn.getNode("img_height").real()))
        fidx = cn.getNode("frame_idxs")
        bidx = cn.getNode("board_idxs")
        pts_node = cn.getNode("pts_2d")
        cid_node = cn.getNode("charuco_idxs")
        cov_node = cn.getNode("pixel_covariances")
        n = fidx.size()
        for k in range(n):
            f = int(fidx.at(k).real())
            b = int(bidx.at(k).real())
            p = pts_node.at(k)
            cset = cid_node.at(k)
            pts = np.array([p.at(i).real() for i in range(p.size())], float).reshape(-1, 2) + shift
            cids = np.array([cset.at(i).real() for i in range(cset.size())], int).ravel()
            cov = None
            if not cov_node.empty():
                node = cov_node.at(k)
                if node.size():
                    cov = np.array([node.at(j).real() for j in range(node.size())]).reshape(-1, 2, 2)
            all_obs.append(BoardObs(cam_id=ci, frame_id=f, board_id=b,
                                    corner_ids=cids, pts_2d=pts, pixel_covariances=cov))
    fs.release()
    return all_obs, img_size


def _bootstrap_K(board_obs: List[BoardObs], board_points: Dict[int, np.ndarray],
                 img_size: Dict[int, Tuple[int, int]]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Per-camera pinhole+RadTan bootstrap (``cv2.calibrateCamera`` over all of that
    camera's board views as planar targets), with a focal-plausibility guard + consensus
    fallback for a camera that only ever sees a near-planar board. Only used to resect the
    boards; final intrinsics come from the joint BA."""
    by_cam: Dict[int, List[BoardObs]] = defaultdict(list)
    for o in board_obs:
        by_cam[o.cam_id].append(o)

    raw: Dict[int, dict] = {}
    for cam, lst in by_cam.items():
        objp = [board_points[o.board_id][o.corner_ids].astype(np.float32) for o in lst]
        imgp = [o.pts_2d.astype(np.float32) for o in lst]
        w, h = img_size[cam]
        K0 = np.array([[float(w), 0, w / 2.0], [0, float(w), h / 2.0], [0, 0, 1.0]])
        try:
            _ret, K, dist, _rv, _tv = cv2.calibrateCamera(
                objp, imgp, (w, h), K0, None, flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        except cv2.error:
            K, dist = K0, np.zeros(5)
        diag = float(np.hypot(w, h))
        ok = 0.2 * diag < K[0, 0] < 4.0 * diag and 0.2 * diag < K[1, 1] < 4.0 * diag
        raw[cam] = dict(K=K, dist=np.asarray(dist, float).ravel(), ok=ok)

    good = [r["K"] for r in raw.values() if r["ok"]]
    consensus = np.median(np.stack(good), axis=0) if good else None
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for cam, r in raw.items():
        if r["ok"] or consensus is None:
            out[cam] = (r["K"], r["dist"])
        else:                                      # degenerate camera -> consensus focal/pp
            w, h = img_size[cam]
            Kc = consensus.copy()
            Kc[0, 2], Kc[1, 2] = w / 2.0, h / 2.0
            out[cam] = (Kc, np.zeros(5))
    return out


def _board_level_models(board_obs: List[BoardObs], board_points: Dict[int, np.ndarray],
                        img_size: Dict[int, Tuple[int, int]], model_spec: Dict[int, object],
                        skip=()) -> Dict[int, object]:
    """Each camera's native lens fitted to its printed-board views, without a pinhole bootstrap.

    The boards' own shape is the only geometry used, so this is valid before any inter-board pose
    exists. The radial seed uses no pinhole bearing, which does not exist past 90 degrees; it is
    checked against the pinhole seed, which replaces it when clearly better
    (:func:`~ds_msp.calib.camera_seed.fit_camera_views`), as the radial constraint assumes square
    pixels. Cameras without a radial fit under the 5 px check are left out and take the
    bootstrap path."""
    from ..models.registry import model_class
    by_cam: Dict[int, List[BoardObs]] = defaultdict(list)
    for o in board_obs:
        if len(o.corner_ids) >= 8:
            by_cam[o.cam_id].append(o)
    out: Dict[int, object] = {}
    for cam, lst in sorted(by_cam.items()):
        if cam in skip or cam not in model_spec or cam not in img_size:
            continue
        spec = model_spec[cam]
        cls = spec if isinstance(spec, type) else model_class(spec)
        w, h = img_size[cam]
        X = [board_points[o.board_id][o.corner_ids].astype(np.float64) for o in lst]
        uv = [o.pts_2d.astype(np.float64) for o in lst]
        try:
            res = fit_camera_views(cls, X, uv, None, X, uv, None, w, h, None, "soft_l1", 1.0, 150,
                                   pinhole_alone=False)
        except (np.linalg.LinAlgError, ValueError):
            res = None
        if res is not None and res["fit"].get("fallback") is None:
            out[cam] = res["model"]
    return out


def _resect_boards(board_obs: List[BoardObs], specs: List[BoardSpec],
                   img_size: Dict[int, Tuple[int, int]],
                   init_models: Optional[Dict[int, object]],
                   model_spec: Optional[Dict[int, object]] = None) -> Dict[int, np.ndarray]:
    """Resect every board in-place (fills each ``BoardObs`` ``.T_c_b`` / ``.valid`` by PnP)
    and return the ``board_id -> (n_corners, 3)`` board-frame corner clouds. Shared by the
    single- and multi-object reconstruction entry points.

    ``init_models`` (``{cam_id: CameraModel}``) resects that camera's boards with its
    **native model** via robust model-aware PnP (correct for wide-FOV fisheye); cameras
    without an init model fall back to the ``cv2.calibrateCamera`` Brown/pinhole bootstrap."""
    board_points = {b: board_object_points(specs[b]) for b in range(len(specs))}
    if model_spec:
        init_models = dict(init_models or {})
        init_models.update(_board_level_models(board_obs, board_points, img_size, model_spec,
                                               skip=set(init_models)))
    boot_cams = [o.cam_id for o in board_obs
                 if not (init_models and o.cam_id in init_models)]
    Kd = (_bootstrap_K([o for o in board_obs if o.cam_id in set(boot_cams)],
                       board_points, img_size) if boot_cams else {})
    for o in board_obs:                            # resect each board by PnP
        objp = board_points[o.board_id][o.corner_ids].astype(np.float64)
        if len(objp) < 4:
            o.valid = False
            continue
        if init_models and o.cam_id in init_models:        # model-aware (correct for fisheye)
            T = robust_pose_irls(init_models[o.cam_id], objp, o.pts_2d.astype(np.float64),
                                 kernel="cauchy", gnc_iters=5, gnc_start=4.0)
            o.T_c_b = T
            o.valid = T is not None
        else:                                              # Brown bootstrap (pinhole rigs)
            K, dist = Kd[o.cam_id]
            ok, rv, tv = cv2.solvePnP(objp, o.pts_2d.astype(np.float64), K, dist,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
            o.T_c_b = _T_from_rt(rv, tv) if ok else None
            o.valid = bool(ok)
    return board_points


def reconstruct_objects(board_obs: List[BoardObs], specs: List[BoardSpec],
                        img_size: Dict[int, Tuple[int, int]], *,
                        init_models: Optional[Dict[int, object]] = None,
                        model_spec: Optional[Dict[int, object]] = None
                        ) -> Tuple[List[Object3D], List[ObjectObs]]:
    """Resect every board (-> ``T_c_b``) and fuse the boards into **all** rigid
    :class:`Object3D` covisibility components — one object per component, none dropped.
    Raw, object-free ``board_obs`` in, ``(objects, object_obs)`` out. This generalizes
    :func:`reconstruct_object` (which keeps only the largest object) to a multi-object rig.

    Objects are sorted so ``objects[0]`` is the largest (most boards; stable tiebreak by
    smallest board id) and ``object_id`` is reassigned to the sorted index. ``init_models``
    resects each board with the camera's native model (see :func:`_resect_boards`).

    Raises :class:`NoBoardDetected` when there is no detection at all, and ``ValueError`` if no
    board resects successfully."""
    if not board_obs:
        raise NoBoardDetected("no board was detected in any image")
    board_points = _resect_boards(board_obs, specs, img_size, init_models, model_spec)
    valid = [o for o in board_obs if o.valid and o.T_c_b is not None]
    objects = build_objects(valid, board_points)
    if not objects:
        raise ValueError("multi-board reconstruction found no valid board observations")
    objects.sort(key=lambda o: (-len(o.board_ids), min(o.board_ids)))
    for idx, o in enumerate(objects):
        o.object_id = idx
    obs = object_obs_from_board_obs_multi(board_obs, objects)
    return objects, obs


def reconstruct_object(board_obs: List[BoardObs], specs: List[BoardSpec],
                       img_size: Dict[int, Tuple[int, int]], *,
                       object_id: int = 0, init_models: Optional[Dict[int, object]] = None
                       ) -> Object3D:
    """Resect every board (-> ``T_c_b``) and fuse the boards into one rigid :class:`Object3D`
    (the largest covisibility component). Raw, object-free ``board_obs`` in, fused object out
    — MC-Calib's ``calibrate3DObjects`` result.

    ``init_models`` (``{cam_id: CameraModel}``, e.g. from ``cam_params_path``) resects each
    board with that camera's **native model** via robust model-aware PnP. This is essential
    for a wide-FOV fisheye: the default ``cv2.calibrateCamera`` bootstrap is a Brown/pinhole
    fit that cannot represent a ~190° lens, so its per-board PnP — and therefore the fused
    inter-board geometry — is corrupted. With the correct model the resection (and the whole
    reconstructed object) is right. Cameras without an init model fall back to the bootstrap.

    Backward-compatible thin wrapper over :func:`reconstruct_objects`: takes the largest
    object and warns (dropping the rest) when boards form more than one component."""
    objects, _obs = reconstruct_objects(board_obs, specs, img_size, init_models=init_models)
    obj = objects[0]                               # sorted so [0] is the largest object
    if len(objects) > 1:
        dropped = [b for o in objects if o is not obj for b in o.board_ids]
        warnings.warn(
            f"reconstruct_object: boards {sorted(dropped)} are never co-observed with the "
            f"main object (boards {sorted(obj.board_ids)}); dropping them. Provide views "
            f"where the boards are seen together, or pass a pre-built object.")
    obj.object_id = object_id
    return obj


def object_obs_from_board_obs(board_obs: List[BoardObs], obj: Object3D, *,
                              min_corners: int = 4) -> List[ObjectObs]:
    """Map raw per-board detections onto the fused object's rows, fusing all boards seen in
    one image into a single :class:`ObjectObs` (one object pose per (camera, frame), all
    boards' corners pooled — the most-constrained PnP). Mirrors what the keypoint reader
    produces, so the rest of the pipeline is untouched."""
    by_image: Dict[Tuple[int, int], Tuple[list, list]] = defaultdict(lambda: ([], []))
    covs = defaultdict(list)
    has_cov = defaultdict(bool)
    paths: Dict[Tuple[int, int], str] = {}
    for o in board_obs:
        rows, uvs = by_image[(o.cam_id, o.frame_id)]
        if getattr(o, "image_path", None):
            paths.setdefault((o.cam_id, o.frame_id), o.image_path)
        for i, (cid, uv) in enumerate(zip(o.corner_ids, o.pts_2d)):
            key = (int(o.board_id), int(cid))
            row = obj.pts_board_2_obj.get(key)
            if row is not None:
                rows.append(row)
                group = (o.cam_id, o.frame_id)
                covs[group].append(np.eye(2) if o.pixel_covariances is None else o.pixel_covariances[i])
                has_cov[group] |= o.pixel_covariances is not None
                uvs.append(uv)
    obs: List[ObjectObs] = []
    for (cam, fr), (rows, uvs) in by_image.items():
        if len(rows) >= min_corners:
            obs.append(ObjectObs(cam_id=cam, frame_id=fr, object_id=obj.object_id,
                                 point_rows=np.array(rows, int),
                                 pts_2d=np.array(uvs, float),
                                 image_path=paths.get((cam, fr)),
                                 pixel_covariances=np.asarray(covs[(cam, fr)]) if has_cov[(cam, fr)] else None))
    return obs


def object_obs_from_board_obs_multi(board_obs: List[BoardObs], objects: List[Object3D], *,
                                    min_corners: int = 4) -> List[ObjectObs]:
    """Multi-object generalization of :func:`object_obs_from_board_obs`. Each board belongs
    to exactly one object (via that object's ``board_ids``); detections are grouped by
    ``(cam_id, frame_id, object_id)`` and each board's corners are mapped onto that object's
    rows via ``pts_board_2_obj``. Emits one :class:`ObjectObs` per (camera, frame, object)
    with ``>= min_corners`` mapped rows — the most-constrained per-object PnP for that image."""
    board_2_obj: Dict[int, Object3D] = {}
    for obj in objects:
        for bid in obj.board_ids:
            board_2_obj[int(bid)] = obj

    by_key: Dict[Tuple[int, int, int], Tuple[list, list]] = defaultdict(lambda: ([], []))
    covs = defaultdict(list)
    has_cov = defaultdict(bool)
    paths: Dict[Tuple[int, int, int], str] = {}
    for o in board_obs:
        obj = board_2_obj.get(int(o.board_id))
        if obj is None:
            continue
        key = (o.cam_id, o.frame_id, obj.object_id)
        rows, uvs = by_key[key]
        if getattr(o, "image_path", None):
            paths.setdefault(key, o.image_path)
        for i, (cid, uv) in enumerate(zip(o.corner_ids, o.pts_2d)):
            row = obj.pts_board_2_obj.get((int(o.board_id), int(cid)))
            if row is not None:
                rows.append(row)
                covs[key].append(np.eye(2) if o.pixel_covariances is None else o.pixel_covariances[i])
                has_cov[key] |= o.pixel_covariances is not None
                uvs.append(uv)
    obs: List[ObjectObs] = []
    for (cam, fr, oid), (rows, uvs) in by_key.items():
        if len(rows) >= min_corners:
            obs.append(ObjectObs(cam_id=cam, frame_id=fr, object_id=oid,
                                 point_rows=np.array(rows, int),
                                 pts_2d=np.array(uvs, float),
                                 image_path=paths.get((cam, fr, oid)),
                                 pixel_covariances=np.asarray(covs[(cam, fr, oid)]) if has_cov[(cam, fr, oid)] else None))
    return obs


def reconstruct_from_images(root_path: str, cam_ids: List[int], specs: List[BoardSpec], *,
                            cam_prefix: str = "Cam_", legacy: bool = True,
                            min_corners: int = 6, init_models: Optional[Dict[int, object]] = None,
                            progress_cb=None, frame_pattern: Optional[str] = None,
                            detector: Optional[str] = None
                            ) -> Tuple[Object3D, List[ObjectObs], Dict[int, Tuple[int, int]]]:
    """Raw image folder -> ``(fused object, object_obs, img_size)`` for a multi-board rig.
    ``init_models`` resects boards with the native per-camera model (see
    :func:`reconstruct_object`) — needed for a wide-FOV fisheye rig. ``progress_cb`` is
    forwarded to :func:`detect_board_obs_images` -- see its docstring, as is ``detector``
    (:func:`ds_msp.detect.charuco.make_detectors`)."""
    board_obs, img_size = detect_board_obs_images(
        root_path, cam_ids, specs, cam_prefix=cam_prefix, legacy=legacy,
        min_corners=min_corners, progress_cb=progress_cb,
        frame_pattern=frame_pattern, detector=detector)
    obj = reconstruct_object(board_obs, specs, img_size, init_models=init_models)
    return obj, object_obs_from_board_obs(board_obs, obj), img_size


def reconstruct_from_keypoints(keypoints_path: str, specs: List[BoardSpec], *,
                               init_models: Optional[Dict[int, object]] = None,
                               pixel_convention: Optional[str] = None
                               ) -> Tuple[Object3D, List[ObjectObs], Dict[int, Tuple[int, int]]]:
    """Pre-detected keypoints -> ``(fused object, object_obs, img_size)`` for a multi-board rig.
    ``init_models`` resects boards with the native per-camera model (see
    :func:`reconstruct_object`)."""
    board_obs, img_size = detect_board_obs_keypoints(keypoints_path, pixel_convention)
    obj = reconstruct_object(board_obs, specs, img_size, init_models=init_models)
    return obj, object_obs_from_board_obs(board_obs, obj), img_size


def reconstruct_objects_from_images(root_path: str, cam_ids: List[int], specs: List[BoardSpec],
                                    *, cam_prefix: str = "Cam_", legacy: bool = True,
                                    min_corners: int = 6,
                                    init_models: Optional[Dict[int, object]] = None,
                                    progress_cb=None, frame_pattern: Optional[str] = None,
                                    model_spec: Optional[Dict[int, object]] = None,
                                    exclude: Optional[set] = None,
                                    detector: Optional[str] = None
                                    ) -> Tuple[List[Object3D], List[ObjectObs],
                                               Dict[int, Tuple[int, int]]]:
    """Raw image folder -> ``(objects, object_obs, img_size)`` for a multi-*object* rig,
    keeping every covisibility component (see :func:`reconstruct_objects`). Multi-object
    analogue of :func:`reconstruct_from_images`. ``init_models`` resects boards with the
    native per-camera model; ``progress_cb`` is forwarded to :func:`detect_board_obs_images`.
    ``exclude`` (:func:`ds_msp.rig.exclude.parse_exclusions`) is a set of views or boards to
    leave out before the target is built; the entries that matched are removed from it.
    ``detector`` is the ChArUco detector setting
    (:func:`ds_msp.detect.charuco.make_detectors`)."""
    board_obs, img_size = detect_board_obs_images(
        root_path, cam_ids, specs, cam_prefix=cam_prefix, legacy=legacy,
        min_corners=min_corners, progress_cb=progress_cb,
        frame_pattern=frame_pattern, detector=detector)
    if exclude:
        from .exclude import drop_board_obs
        board_obs, used = drop_board_obs(board_obs, exclude)
        exclude -= used                                  # what is left matched nothing
    objects, obs = reconstruct_objects(board_obs, specs, img_size, init_models=init_models,
                                       model_spec=model_spec)
    return objects, obs, img_size


def reconstruct_objects_from_keypoints(keypoints_path: str, specs: List[BoardSpec], *,
                                       init_models: Optional[Dict[int, object]] = None,
                                       pixel_convention: Optional[str] = None,
                                       model_spec: Optional[Dict[int, object]] = None,
                                       exclude: Optional[set] = None
                                       ) -> Tuple[List[Object3D], List[ObjectObs],
                                                  Dict[int, Tuple[int, int]]]:
    """Pre-detected keypoints -> ``(objects, object_obs, img_size)`` for a multi-*object* rig,
    keeping every covisibility component. Multi-object analogue of
    :func:`reconstruct_from_keypoints`. ``init_models`` resects boards with the native
    per-camera model (see :func:`reconstruct_objects`)."""
    board_obs, img_size = detect_board_obs_keypoints(keypoints_path, pixel_convention)
    if exclude:
        from .exclude import drop_board_obs
        board_obs, used = drop_board_obs(board_obs, exclude)
        exclude -= used
    objects, obs = reconstruct_objects(board_obs, specs, img_size, init_models=init_models,
                                       model_spec=model_spec)
    return objects, obs, img_size
