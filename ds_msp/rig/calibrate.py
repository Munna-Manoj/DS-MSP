"""Top-level N-camera rig calibration orchestrator — the ``runCalibrationWorkflow``
analogue (apps/calibrate/src/calibrate.cpp:9), trimmed to DS-MSP's scope.

Stages: per-camera intrinsics + object poses (front-end) -> camera-group covisibility
+ extrinsics init -> object-in-group pose averaging -> staged global BA (poses, then
full joint incl. intrinsics). Non-overlapping groups are linked by hand-eye when
present (``rig.handeye``).
"""

from __future__ import annotations

import os
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..calib.camera_seed import (fit_camera_views, model_aware_seed, paraxial_focal,
                                 robust_pinhole)
from ..core.contracts import CameraModel
from ..core.numerics import max_or_nan
from ..models.radtan import RadTanModel
from ..models.registry import seed_from_K as _seed_from_K
from . import bundle
from .extrinsics import init_camera_groups
from .params import FixIntrinsics, is_partial
from .pose_init import (average_object_pose_in_group, robust_pose_irls)
from .pose_recovery import frame_support, recover_frame_poses
from .types import Object3D, ObjectObs, RigState

if TYPE_CHECKING:
    from .engine.context import RunContext


def _robust_pinhole(objpts, imgpts, w, h):
    """Robust pinhole pre-calibration; see `ds_msp.calib.camera_seed.robust_pinhole`."""
    return robust_pinhole(objpts, imgpts, w, h)


def _T_from_rt(rvec, tvec) -> np.ndarray:
    """4x4 object->camera transform from an OpenCV (rvec, tvec) pair."""
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def _set_poses(obs: List[ObjectObs], rvecs, tvecs) -> None:
    for o, rv, tv in zip(obs, rvecs, tvecs):
        o.T_c_o = _T_from_rt(rv, tv)


def _front_end_opencv(obj: Object3D, obs_by_cam: Dict[int, List[ObjectObs]],
                      img_size: Dict[int, Tuple[int, int]]):
    """Per-camera intrinsics + per-frame object poses via ``cv2.calibrateCamera``
    (Brown/RadTan, distortion_type 0). Fills each ObjectObs' ``T_c_o``.

    A camera that only ever sees a single near-planar board (and at low tilt) suffers
    the focal/distance ambiguity, so ``calibrateCamera`` can return an implausible focal.
    Such cameras are detected (focal far outside the image-plausible range) and re-seeded
    from the consensus of the well-constrained cameras; the global BA then refines their
    intrinsics through the rigid-rig constraint. The seed only needs to land the camera's
    pose in the right basin.
    """
    raw: Dict[int, dict] = {}
    for cam_id, obs in obs_by_cam.items():
        objpts = [obj.pts_3d[o.point_rows].astype(np.float32) for o in obs]
        imgpts = [o.pts_2d.astype(np.float32) for o in obs]
        w, h = img_size[cam_id]
        K0 = np.array([[float(w), 0.0, w / 2.0],
                       [0.0, float(w), h / 2.0],
                       [0.0, 0.0, 1.0]])
        ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            objpts, imgpts, img_size[cam_id], K0, None,
            flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        diag = float(np.hypot(w, h))
        plausible = 0.2 * diag < K[0, 0] < 4.0 * diag and 0.2 * diag < K[1, 1] < 4.0 * diag
        raw[cam_id] = dict(K=K, dist=dist.ravel(), rvecs=rvecs, tvecs=tvecs,
                           objpts=objpts, imgpts=imgpts, ok=plausible)

    good = [r["K"] for r in raw.values() if r["ok"]]
    consensus = np.median(np.stack(good), axis=0) if good else None

    cameras: Dict[int, CameraModel] = {}
    for cam_id, obs in obs_by_cam.items():
        r = raw[cam_id]
        if r["ok"] or consensus is None:
            K, d, rvecs, tvecs = r["K"], r["dist"], r["rvecs"], r["tvecs"]
        else:
            # degenerate camera: adopt the consensus intrinsics and re-solve its poses
            K = consensus.copy()
            d = np.zeros(5)
            rvecs, tvecs = [], []
            for op, ip in zip(r["objpts"], r["imgpts"]):
                ok, rv, tv = cv2.solvePnP(op, ip, K, d)
                rvecs.append(rv if ok else np.zeros(3))
                tvecs.append(tv if ok else np.array([0.0, 0.0, 1.0]))
        cameras[cam_id] = RadTanModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                                      d[0], d[1], d[2], d[3], d[4])
        _set_poses(obs, rvecs, tvecs)
    return cameras


def _obs_points(objs, o) -> np.ndarray:
    """Object-frame 3-D points for one observation, resolved against **its own** object.

    ``objs`` is a ``{object_id: Object3D}`` map (a bare `Object3D` is accepted and
    wrapped). With a multi-object rig each `ObjectObs` indexes into the point cloud of
    the object it saw, so the front-end must look the points up per-observation rather than
    off one shared object — this is the single hook that makes the whole front-end
    object-aware."""
    obj = objs[o.object_id] if isinstance(objs, dict) else objs
    return obj.pts_3d[o.point_rows]


def _model_aware_seed(model_cls, Kp, ge6, objs, *, return_covariances=False):
    """`ds_msp.calib.camera_seed.model_aware_seed` on a camera's object observations
    (``objs`` is the object map, see `_obs_points`)."""
    return model_aware_seed(
        model_cls, Kp, [_obs_points(objs, o).astype(np.float64) for o in ge6],
        [o.pts_2d.astype(np.float64) for o in ge6], [o.pixel_covariances for o in ge6],
        return_covariances=return_covariances)


def _board_views(objs, obs, min_points: int = 8):
    """Split a camera's object observations into one planar view per printed board.

    A printed board's shape is known exactly, while the inter-board poses of a fused object are
    estimates, so fitting a lens to board-level views keeps any inter-board error out of the lens.
    Returns parallel lists ``(object_points, pixels, covariances)``; each board view gets its own
    pose in the fit, including when two boards share an image."""
    points, pixels, covs = [], [], []
    for o in obs:
        obj = objs[o.object_id] if isinstance(objs, dict) else objs
        rows = np.asarray(o.point_rows, int)
        boards = np.asarray(obj.pts_obj_2_board, int)[rows, 0] if len(rows) else np.zeros(0, int)
        for bid in np.unique(boards):
            m = boards == bid
            if m.sum() >= min_points:
                points.append(obj.pts_3d[rows[m]].astype(np.float64))
                pixels.append(np.asarray(o.pts_2d, float)[m])
                covs.append(None if o.pixel_covariances is None
                            else np.asarray(o.pixel_covariances)[m])
    return points, pixels, covs


def _fit_one_camera(model_cls, objs, obs, w, h, init_K_cam, loss, f_scale, max_nfev):
    """One camera's independent intrinsic pre-calibration — the front-end's parallelizable
    unit of work (no dependency on any other camera). Returns ``dict(model=.., cls=..)``,
    the exact per-camera result the serial loop used to build inline. Pulled out to a
    top-level function so it is picklable for `concurrent.futures.ProcessPoolExecutor`
    (see `make_bundle_front_end`'s ``n_jobs``). ``objs`` is the ``{object_id: Object3D}``
    map (see `_obs_points`) so a camera that observes several objects still pools all its
    board views into one intrinsic fit.

    Both seeds of `ds_msp.calib.camera_seed` run: the radial seed on board-level views
    (`_board_views`) and the pinhole seed on the views with 6+ points; the lower median on
    the board-level views is kept (`ds_msp.calib.camera_seed.fit_camera_views`).

    ``fit`` in the result records how the model was obtained: the chosen candidate's solver
    ``status``, ``rms_px`` and ``excluded`` count, ``seed`` (``"radial_boards"`` or ``"pinhole"``),
    and ``fallback`` -- ``None`` for a fitted model,
    ``"no_correspondences"`` when fewer than 3 views survive the seed (the model-aware seed is
    used unfitted), ``"focal_collapse"`` when every candidate failed the focal check or had a
    non-finite RMS (seed focal, neutral distortion; the global BA fits the rest)."""
    points, pixels, covs = _board_views(objs, obs)
    ge6 = [o for o in obs if len(o.point_rows) >= 6]   # views usable for intrinsics
    return fit_camera_views(
        model_cls, points, pixels, covs,
        [_obs_points(objs, o).astype(np.float64) for o in ge6],
        [o.pts_2d.astype(np.float64) for o in ge6], [o.pixel_covariances for o in ge6],
        w, h, init_K_cam, loss, f_scale, max_nfev)


def _init_pool_worker(objs: Dict[int, Object3D]) -> None:
    """``ProcessPoolExecutor`` initializer for the front-end's per-camera pool.

    Two jobs, both done once per **worker process**, not once per camera:
    1. Force single-threaded BLAS (same fix as CI's ``OMP_NUM_THREADS=1`` for pytest-xdist —
       see ``.github/workflows/ci.yml``) so N worker processes don't each also fan out into M
       BLAS threads and oversubscribe the machine. Must happen before any BLAS-backed NumPy
       call in this fresh interpreter, which is exactly what an initializer guarantees.
    2. Stash the (potentially large, shared, read-only) ``{object_id: Object3D}`` map in a
       module global so it is pickled to each worker **once**, not once per camera — the
       difference between O(workers) and O(cameras) serialization at 100s-1000s of cameras.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    global _POOL_OBJS
    _POOL_OBJS = objs


_POOL_OBJS: Optional[Dict[int, Object3D]] = None


def _fit_one_camera_pooled(cam_id, model_cls, obs, w, h, init_K_cam, loss, f_scale, max_nfev):
    """Pool task: identical to `_fit_one_camera` but reads the shared object map from
    the worker-local global set by `_init_pool_worker` instead of a per-task argument."""
    r = _fit_one_camera(model_cls, _POOL_OBJS, obs, w, h, init_K_cam, loss, f_scale, max_nfev)
    return cam_id, r


def _resolve_model_map(model_spec, cam_ids) -> Dict[int, type]:
    """Resolve ``model_spec`` to a ``{cam_id: model_cls}`` map.

    Accepts a single model class / name string (every camera uses it — the model-agnostic
    case), or a dict ``{cam_id: class-or-name}`` to give each camera its **own** model, the
    MC-Calib ``camera_models`` / ``distortion_per_camera`` behaviour (camera 0 can be DS,
    camera 1 KB, ...). Name strings are resolved through `ds_msp.models.registry`, so
    MC-Calib spellings (``double_sphere``) and DS-MSP spellings (``ds``) both work.
    """
    from ..models.registry import model_class
    if isinstance(model_spec, dict):
        return {c: (m if isinstance(m, type) else model_class(m))
                for c, m in ((c, model_spec[c]) for c in cam_ids)}
    cls = model_spec if isinstance(model_spec, type) else model_class(model_spec)
    return {c: cls for c in cam_ids}


def make_bundle_front_end(model_spec, *, loss: str = "soft_l1", f_scale: float = 1.0,
                          max_nfev: int = 150, init_K: Optional[Dict[int, np.ndarray]] = None,
                          n_jobs: Optional[int] = -1):
    """Build a front-end that calibrates each camera with its chosen model.

    ``model_spec`` is either one model (class or name) used for **every** camera, or a
    ``{cam_id: model}`` map giving each camera its own model — the MC-Calib per-camera
    ``camera_models`` behaviour (camera 0 → DS, camera 1 → KB, ...). Seeding is data-driven
    and model-independent: a from-scratch robust pinhole pre-calibration (RANSAC DLT) gives
    a focal / principal-point seed, then the DS-MSP single-camera bundle adjuster
    (``calib.bundle.calibrate``) refines the *chosen model's* full parameter vector from
    that seed. Avoiding a blind focal sweep matters for models whose distortion can absorb a
    focal-seed error (e.g. KB). The default pseudo-Huber (``soft_l1``) refine follows the
    GNC-TLS-filtered correspondence set: it bounds an individual corner's influence without
    redescending to
    zero, so every view retains a corrective gradient. A Cauchy refine here can silently
    abandon an initially flipped view while reporting a good median over all other views.
    The later global rig BA still uses Cauchy + GNC, after the rig is in the correct basin.
    Returns a callable with the ``front_end`` signature used by `calibrate_rig`. After
    each call its ``report`` attribute maps every camera to its ``fit`` record (see
    `_fit_one_camera`), with ``fallback="focal_consensus"`` for a camera reset to the
    rig's median focal.

    ``init_K`` (``{cam_id: 3x3}``) supplies a per-camera focal / principal-point **seed** from
    a known intrinsics file — MC-Calib's ``cam_params_path`` initialization. When given for a
    camera it replaces the from-scratch pinhole pre-calibration (which is biased on a real
    strong-fisheye lens) and that camera bypasses the cross-camera focal-consensus reset (the
    consensus median is meaningless across a mixed-resolution rig, e.g. 2592 + 640 px cameras).
    The chosen model still fits its native distortion and the global BA still refines unless
    intrinsics are fixed.

    ``n_jobs`` — every camera's intrinsic pre-calibration (and, once intrinsics are known,
    every camera's per-frame pose seeding) is independent of every other camera, so it runs
    across a `concurrent.futures.ProcessPoolExecutor`: ``-1`` (default) uses all CPU
    cores (capped at the camera count — never more workers than cameras), a positive int caps
    the worker count, ``1`` forces the original serial loop (useful for debugging or a
    single-camera rig, where pool startup would only add overhead). This is **pure
    parallelism, not an approximation** — same seeds, same solver, same deterministic result,
    it just runs concurrently instead of one-camera-at-a-time; it therefore speeds up *every*
    camera model and distortion level equally, and the benefit grows with the camera count
    (unlike the model-specific redundancy fixes elsewhere in this module).
    """
    def front_end(obj, obs_by_cam, img_size):
        """Per-camera intrinsic calibration + pose seeding front-end.

        Matches the ``front_end(obj, obs_by_cam, img_size) -> {cam_id: CameraModel}``
        signature `calibrate_rig` expects; see `make_bundle_front_end`'s
        docstring for the seeding/parallelism strategy.
        """
        objs = obj if isinstance(obj, dict) else {obj.object_id: obj}
        model_map = _resolve_model_map(model_spec, list(obs_by_cam))
        seeded = set(init_K) if init_K else set()
        cam_ids = list(obs_by_cam)
        workers = (os.cpu_count() or 1) if n_jobs is None or n_jobs < 0 else max(1, n_jobs)
        workers = min(workers, len(cam_ids))

        def _args(cam_id):
            obs = obs_by_cam[cam_id]
            w, h = img_size[cam_id]
            init_K_cam = np.asarray(init_K[cam_id], float) if cam_id in seeded else None
            return model_map[cam_id], obs, w, h, init_K_cam, loss, f_scale, max_nfev

        # One pool spans both independent-per-camera stages below (intrinsic fit, then pose
        # seeding once intrinsics are known) so process start-up is paid once, not twice.
        pool = (ProcessPoolExecutor(max_workers=workers, initializer=_init_pool_worker,
                                    initargs=(objs,)) if workers > 1 else nullcontext())
        with pool as ex:
            raw = {}
            if ex is not None:
                futs = [ex.submit(_fit_one_camera_pooled, cam_id, *_args(cam_id))
                       for cam_id in cam_ids]
                for fut in futs:
                    cam_id, r = fut.result()
                    raw[cam_id] = dict(r, obs=obs_by_cam[cam_id])
            else:
                for cam_id in cam_ids:
                    model_cls, obs, w, h, init_K_cam, *rest = _args(cam_id)
                    r = _fit_one_camera(model_cls, objs, obs, w, h, init_K_cam, *rest)
                    raw[cam_id] = dict(r, obs=obs_by_cam[cam_id])

            # Consensus guard: a camera that views the target near-planar (e.g. an obliquely
            # angled camera seeing one board) hits the focal ambiguity and calibrates to a
            # wrong / anamorphic focal. Detect such cameras by deviation from the per-rig
            # median *paraxial* focal (the model-independent f_eff — comparing raw fx across a
            # model with non-trivial axial terms is meaningless), reset to the consensus, and
            # let the global BA refine them through the rigid-rig constraint.
            feff = {c: paraxial_focal(raw[c]["model"]) for c in raw}
            med_fx = float(np.median([feff[c][0] for c in raw]))
            med_fy = float(np.median([feff[c][1] for c in raw]))

            cameras = {}
            pnp_args = {}
            report = {}
            for cam_id, r in raw.items():
                report[cam_id] = dict(r["fit"])
                fx, fy = feff[cam_id]
                # A board-level fit stands on known target geometry; a rig median cannot correct it,
                # and across mixed lenses the median is meaningless (it would reset a correct lens).
                # A pinhole seed that beat the radial seed on the board views is one too.
                if (cam_id not in seeded and len(raw) >= 2
                        and r["fit"].get("seed") != "radial_boards"
                        and "seed_median_px" not in r["fit"]
                        and (abs(fx - med_fx) > 0.25 * med_fx
                             or abs(fy - med_fy) > 0.25 * med_fy)):
                    w, h = img_size[cam_id]
                    Kc = np.array([[med_fx, 0, w / 2.0], [0, med_fy, h / 2.0], [0, 0, 1.0]])
                    model = _seed_from_K(r["cls"], Kc)
                    report[cam_id]["fallback"] = "focal_consensus"
                else:
                    model = r["model"]
                cameras[cam_id] = model
                pnp_args[cam_id] = [(o.object_id, o.point_rows, o.pts_2d) for o in r["obs"]]

            # All object poses via robust gated PnP (keeps every point downstream; the global
            # BA does the IRLS weighting, no per-point rejection in the answer) — independent
            # per camera exactly like the intrinsic fit above, so it shares the same pool.
            if ex is not None:
                futs = [ex.submit(_pnp_poses_pooled, cam_id, cameras[cam_id], pnp_args[cam_id])
                       for cam_id in cam_ids]
                poses = dict(fut.result() for fut in futs)
            else:
                poses = {cam_id: _pnp_poses_one_camera(cameras[cam_id], objs, pnp_args[cam_id])
                         for cam_id in cam_ids}
        for cam_id in cam_ids:
            for o, T in zip(raw[cam_id]["obs"], poses[cam_id]):
                o.T_c_o = T
        front_end.report = report
        return cameras
    return front_end


def _gated_pnp(model, X, uv, max_rms_px: float = 2.0):
    """Per-view pose by deterministic **high-breakdown GNC-TLS PnP**.

    `ds_msp.ops.solve_pnp_robust` applies GNC-TLS to the model's unit bearings with an
    explicit model-derived local pixel noise bound, then refines the hard consensus. This replaces
    random minimal-set sampling in the per-view pose front end and stays deterministic past
    the 50% breakdown of median-scaled reweighting. A non-coplanar 4--5 point view uses the
    deterministic ray-aligned SQPnP seed documented by `robust_pose_irls` when the rays fit a
    numerically usable hemisphere; an unsupported small full-sphere geometry or a failed robust
    consensus returns ``None`` rather than silently refining from identity. ``max_rms_px`` is the
    GNC-TLS inlier bound in pixels.

    GNC-TLS is used only to identify gross-outlier corners; the final pose is refined by the
    accurate IRLS on that clean subset. Clean data keeps all corners."""
    from ..ops.pose import solve_pnp_robust
    ok, rvec, tvec, inliers = solve_pnp_robust(
        model, X, uv, noise_bound_px=max_rms_px, max_iters=100, refine=False,
    )
    X = np.asarray(X, float)
    uv = np.asarray(uv, float)
    if ok and inliers is not None and int(inliers.sum()) >= 4:
        T0 = np.eye(4)
        T0[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
        T0[:3, 3] = np.asarray(tvec, float).ravel()
        return robust_pose_irls(model, X[inliers], uv[inliers], T0=T0, kernel="cauchy",
                                gnc_iters=5, gnc_start=4.0, studentize=True)
    return robust_pose_irls(model, X, uv, kernel="cauchy", gnc_iters=5, gnc_start=4.0,
                            studentize=True)


def _pnp_poses_one_camera(model, objs, obs_light):
    """Per-frame pose seeding for one camera's observations — independent of every other
    camera once ``model`` (its calibrated intrinsics) is known. ``obs_light`` is
    ``[(object_id, point_rows, pts_2d), ...]`` and each pose is resected against the object
    that observation saw (``objs`` is the ``{object_id: Object3D}`` map); returns the matching
    list of ``T_cam_obj`` (or ``None``).
    """
    return [_gated_pnp(model, (objs[oid] if isinstance(objs, dict) else objs).pts_3d[rows], uv)
            for oid, rows, uv in obs_light]


def _pnp_poses_pooled(cam_id, model, obs_light):
    """Pool task counterpart of `_pnp_poses_one_camera`, reading the shared object map
    from the worker-local global set by `_init_pool_worker`."""
    return cam_id, _pnp_poses_one_camera(model, _POOL_OBJS, obs_light)


def _merge_and_relink(objects, object_obs, cameras, cam_ids, he_approach, verbose,
                      links=None, bridge_graph='legacy'):
    """MC-Calib ``merge3DObjects`` + re-group loop — link rigidly-connected objects that are
    never co-observed at the board level.

    With per-camera extrinsics known (from covisibility grouping + hand-eye), fuse the objects
    into one rigid object (`rig.merge.merge_objects`), re-seed every observation's pose
    against the fused geometry (robust gated PnP), and re-derive the camera groups — which are
    now joined *through* the shared fused object, so a non-overlapping rig collapses to a single
    group whose inter-camera extrinsic is finally identifiable by the joint BA (see
    ``docs/RIG_MULTIOBJECT_IMPLEMENTATION_PLAN.md`` §1). Iterated so a chain of objects linked
    only pairwise still converges to one object. Returns ``(objects, objects_by_id, groups,
    extr)``; leaves ``object_obs`` relabelled in place onto the fused object(s)."""
    from .handeye import link_groups
    from .merge import merge_objects
    for _ in range(max(1, len(objects))):
        groups, extr = init_camera_groups(object_obs, cam_ids)
        if len(groups) > 1:
            extr = link_groups(groups, extr, object_obs, he_approach=he_approach, report=links, bridge_graph=bridge_graph)
        if bridge_graph == "strict":
            from .bridge_graph import strict_target_transforms
            target_edges = strict_target_transforms(extr, object_obs, report=links)
            merged, remap = merge_objects(objects, object_obs, extr,
                                          validated_transforms=target_edges)
        else:
            merged, remap = merge_objects(objects, object_obs, extr)
        if len(merged) == len(objects):
            break                                    # nothing fused this round -> stable
        mbid = {o.object_id: o for o in merged}
        for o in object_obs:                         # relabel onto fused object + re-seed pose
            new_oid, offset = remap[o.object_id]
            o.object_id = new_oid
            o.point_rows = np.asarray(o.point_rows, int) + offset
            T = _gated_pnp(cameras[o.cam_id], mbid[new_oid].pts_3d[o.point_rows], o.pts_2d)
            if T is not None or bridge_graph == 'strict':
                o.T_c_o = T
        if bridge_graph == "strict" and links is not None:
            links.append({"stage": "strict_target_remap_v1",
                          "old_to_new_object_and_point_offset": dict(sorted(remap.items())),
                          "merged_board_ids": {m.object_id: list(m.board_ids) for m in merged}})
        objects = merged
        if verbose:
            print(f"[merge] fused to {len(objects)} object(s): "
                  f"{[o.board_ids for o in objects]}")
    groups, extr = init_camera_groups(object_obs, cam_ids)
    if len(groups) > 1:                              # any groups still disjoint -> hand-eye rebase
        extr = link_groups(groups, extr, object_obs, he_approach=he_approach, report=links, bridge_graph=bridge_graph)
    return objects, {o.object_id: o for o in objects}, groups, extr


def _observation_reproj_rms(rig: RigState, o: ObjectObs) -> float:
    """Reprojection RMS (px) of one observation through the **assembled rig**
    (``T_c_g @ T_g_o``) — the metric a mis-detection reveals itself in. A self-consistent
    mis-decoded ChArUco board resects to a plausible-but-wrong pose (low per-board RMS) yet
    lands far off once composed with the rig's extrinsics + shared object pose, so this
    rig-level reprojection (not the per-board resection) is what catches it. Returns ``inf``
    when the observation cannot be projected (no valid corners / missing pose)."""
    key = (o.object_id, o.frame_id)
    if o.cam_id not in rig.cameras or key not in rig.object_poses:
        return float("inf")
    Xo = rig.objects[o.object_id].pts_3d[o.point_rows]
    Xg = (rig.object_poses[key][:3, :3] @ Xo.T).T + rig.object_poses[key][:3, 3]
    Xc = (rig.T_c_g[o.cam_id][:3, :3] @ Xg.T).T + rig.T_c_g[o.cam_id][:3, 3]
    uv, val = rig.cameras[o.cam_id].project(Xc)
    val = np.asarray(val).ravel()
    if not val.any():
        return float("inf")
    r = np.linalg.norm(uv[val] - o.pts_2d[val], axis=1)
    return float(np.sqrt(np.mean(r ** 2)))


def _reject_outlier_observations(rig: RigState, object_obs: List[ObjectObs], gate_px: float):
    """Hard-drop board observations whose rig reprojection exceeds ``gate_px`` — MC-Calib's
    ``ransac_threshold`` ("keep it high, remove only strong outliers"). The robust BA recovers
    the correct rig even with gross mis-detections present (it down-weights them), but they
    then stay in the object set and inflate every reported metric (max / RMS / the BA readout);
    a mis-decoded board is a real blunder, not noise, so it is removed, not merely muted.
    Returns ``(kept_obs, dropped)`` with one ledger record per dropped observation."""
    kept, dropped = [], []
    for o in object_obs:
        rms = _observation_reproj_rms(rig, o)
        if rms <= gate_px:
            kept.append(o)
        else:
            dropped.append({"cam_id": int(o.cam_id), "frame_id": int(o.frame_id),
                            "object_id": int(o.object_id), "corners": int(len(o.pts_2d)),
                            "reprojection_rms_px": float(rms), "gate_px": float(gate_px),
                            "image_path": getattr(o, "image_path", None),
                            "reason": "rig reprojection above ransac_threshold"})
    return kept, dropped


def calibrate_rig(obj: Object3D, object_obs: List[ObjectObs],
                  img_size: Dict[int, Tuple[int, int]],
                  *, fix_intrinsics: FixIntrinsics = False, verbose: bool = False,
                  front_end: Optional[Callable] = None, he_approach: int = 0,
                  refine_structure: bool = False, structure_rounds: int = 6,
                  structure_prior_sigma: Optional[float] = None,
                  structure_mode: Optional[str] = None,
                  gnc_iters: int = 5, gnc_start: float = 4.0,
                  noise_bound: Optional[float] = None, on_iter=None,
                  objects: Optional[List[Object3D]] = None,
                  reproj_gate_px: Optional[float] = None,
                  bridge_graph: str = 'legacy',
                  stages: Optional[Sequence] = None) -> RigState:
    """Calibrate a multi-camera rig from fused-object observations.

    The strict bridge_graph requires synchronized frames, validates all
    inter-group edges, uses informative transitive bridges, and refuses
    disconnected/unobservable groups during initialization. Different targets must pass independent
    within-capture consistency checks, which do not prove physical rigidity.
    This is a seed-only guard, not a final rank or export certificate. After BA
    robustness weights/pruning, strict support has not been certified again.
    The legacy default preserves historical hand-eye and placeholders.

    Returns a `RigState` with per-camera intrinsics, ``T_c_g`` extrinsics
    (reference camera = identity), and per-frame object poses.

    ``fix_intrinsics`` holds lenses in the joint stages (c)-(e): ``True`` every camera,
    ``False`` none, or a collection of camera ids to hold only those and estimate the rest
    (:func:`ds_msp.rig.params.held_intrinsics`). Stages (a)/(b) always hold every lens.

    ``noise_bound`` (per-corner reprojection σ in pixels) makes the **global joint** BA run the
    median-free **GNC-TLS** solver (``barc = 3.03·σ`` inlier band), which rejects gross-outlier
    corners past the 50% breakdown of the MAD auto-scale; the cheaper stages (group refine,
    structure polish) stay on the legacy reweighting so the cost stays bounded. The per-frame
    pose seed (`_gated_pnp`) always uses deterministic high-breakdown GNC-TLS PnP. This
    low-level
    primitive defaults to ``None`` (legacy path); the config-driven product entry
    `ds_msp.rig.calib_param.calibrate_from_config` supplies a ``noise_bound`` (config
    default ``1.0`` px) so a real calibration is robust by default.

    ``structure_mode`` selects the multi-board target refinement (stage d): ``"rigid"``
    (default) refines each non-reference board's 6-DOF pose in the fused object with its
    printed shape held; ``"bend"`` adds a 3-parameter quadratic out-of-plane bow per board for
    physically warped targets, and also acts on a single-board target (its bow is then the
    only target parameter); ``"free"`` moves every object point except three spanning corners
    of the reference board that hold the gauge (MC-Calib ``refineObject``), on one board or
    several; it can absorb detector bias — pair it with ``structure_prior_sigma``; ``"off"`` freezes the
    PnP-averaged inter-board poses from `.object3d.build_objects`. The legacy
    ``refine_structure=True`` means ``"free"`` when ``structure_mode`` is not given.

    ``on_iter(it, max_iter, rms, cost, rig_snapshot)`` — optional live-progress callback,
    forwarded to every stage's underlying solver (`bundle.refine` / ``core.optimize.lm_solve`` /
    ``schur_lm``); fires once per solver iteration across every stage in sequence.

    The returned rig's ``solver_report`` records how each step ended: ``stages`` (one
    `bundle.solve_record` per BA solve, labelled with its ``stage``), ``front_end`` (the
    front-end's per-camera ``report``, when it has one) and ``links`` (hand-eye group links).
    The last stage produced the returned estimate; earlier stages are warm starts.

    ``stages`` replaces the list of solve stages run (default
    :func:`ds_msp.rig.engine.default.default_solve_stages`); each is a
    :class:`ds_msp.rig.engine.Stage` or a function of the
    :class:`~ds_msp.rig.engine.RunContext`. See ``docs/process/playbooks/replace-a-rig-stage.md``.
    """
    from .engine.context import RunContext, SolveOptions
    from .engine.default import default_solve_stages
    from .engine.stage import run_stages

    structure_mode = resolve_structure_mode(structure_mode, refine_structure)
    opts = SolveOptions(fix_intrinsics=fix_intrinsics, verbose=verbose, he_approach=he_approach,
                        structure_mode=structure_mode, structure_rounds=structure_rounds,
                        structure_prior_sigma=structure_prior_sigma, gnc_iters=gnc_iters,
                        gnc_start=gnc_start, noise_bound=noise_bound,
                        reproj_gate_px=reproj_gate_px, bridge_graph=bridge_graph)
    ctx = RunContext(opts=opts, obs=object_obs, img_size=img_size,
                     objects=objects if objects is not None else [obj],
                     front_end=front_end, on_iter=on_iter)
    run_stages(default_solve_stages(opts) if stages is None else stages, ctx)
    return ctx.rig


# -- solve steps -----------------------------------------------------------------------------
# Each step reads and updates one RunContext (ds_msp.rig.engine.context); the default stage
# list (ds_msp.rig.engine.default) runs them in the order below. Multi-object rig: ``objects``
# carries every covisibility component (MC-Calib keeps them all instead of dropping the
# non-co-observed boards); a single-object caller passes the one fused object. The object map
# drives the object-aware front-end and the merge stage that fuses non-co-observed objects.

def _prepare_solve(ctx: "RunContext") -> None:
    """Index the observations by camera and the objects by id (the first solve stage, so a
    stage placed before it may still change ``ctx.obs`` or ``ctx.objects``)."""
    obs_by_cam: Dict[int, List[ObjectObs]] = defaultdict(list)
    for o in ctx.obs:
        obs_by_cam[o.cam_id].append(o)
    ctx.obs_by_cam = obs_by_cam
    ctx.cam_ids = sorted(obs_by_cam)
    ctx.objects_by_id = {o.object_id: o for o in ctx.objects}


def _step_front_end(ctx: "RunContext") -> None:
    """1. Per-camera intrinsics + object poses (``T_c_o``).

    Defaults to the robust from-scratch front-end (robust DLT intrinsic seed + per-model
    pseudo-Huber refine), not the plain-L2 cv2.calibrateCamera path (`_front_end_opencv`),
    which collapses the focal under gross outliers. It has no on_iter callback of its own
    (multi-start seed dispersion runs 2 full per-camera solves each -- NFR-PERF-001 -- measured
    ~19s on an 8-camera real rig) so a live view would otherwise sit frozen on the previous
    stage's label for that whole stretch; set_stage still fires here."""
    if ctx.on_iter is not None and hasattr(ctx.on_iter, "set_stage"):
        ctx.on_iter.set_stage("(0) per-camera front-end intrinsics")
    fe = ctx.front_end or make_bundle_front_end(RadTanModel)
    ctx.front_end = fe
    cameras = fe(ctx.objects_by_id, ctx.obs_by_cam, ctx.img_size)
    ctx.cameras = cameras
    if ctx.opts.verbose:
        print(f"[front-end] calibrated {len(cameras)} camera{'s' if len(cameras) != 1 else ''}")


def _step_extrinsic_init(ctx: "RunContext") -> None:
    """2. Camera-group covisibility -> extrinsics init (``T_c_g``; ref cam = identity)."""
    bridge_graph = ctx.opts.bridge_graph
    if bridge_graph not in ("legacy", "strict"):
        raise ValueError("bridge_graph must be legacy or strict")
    groups, extr = init_camera_groups(ctx.obs, ctx.cam_ids)
    if len(groups) > 1:
        # Non-overlapping groups: link with hand-eye, then re-base every camera to the
        # global reference (group 0's reference camera).
        from .handeye import link_groups
        extr = link_groups(groups, extr, ctx.obs, he_approach=ctx.opts.he_approach,
                           report=ctx.links, bridge_graph=bridge_graph)
    ctx.groups, ctx.extr = groups, extr


def _step_merge_objects(ctx: "RunContext") -> None:
    """2b. Multi-object merge (MC-Calib merge3DObjects).

    Fuses rigidly-linked objects that are never co-observed at the board level (each camera
    sees a different board) into ONE rigid object, using the extrinsics just recovered;
    re-seeds poses and re-groups. This reduces the non-overlapping multi-object rig to the
    ordinary single-object case, so everything after it is unchanged. See
    docs/RIG_MULTIOBJECT_IMPLEMENTATION_PLAN.md."""
    if len(ctx.objects) > 1:
        ctx.objects, ctx.objects_by_id, ctx.groups, ctx.extr = _merge_and_relink(
            ctx.objects, ctx.obs, ctx.cameras, ctx.cam_ids, ctx.opts.he_approach,
            ctx.opts.verbose, links=ctx.links, bridge_graph=ctx.opts.bridge_graph)
        # The live-view animator (if any) cached the PRE-merge object's pts_3d/point_rows via
        # bind_scene() before this stage ran (calib_param.py/cli.py bind it right after
        # detection); a merge changes both, so every on_iter callback from here on would index
        # a stale, smaller point cloud. Re-bind to the fused object + relabeled obs.
        if ctx.on_iter is not None and hasattr(ctx.on_iter, "bind_scene"):
            ctx.on_iter.bind_scene(ctx.objects_by_id.get(0, ctx.objects[0]), ctx.obs)


def _step_pose_init(ctx: "RunContext") -> None:
    """3. Per-frame object-in-group poses (average over the cameras that see it), then the
    initial `RigState`."""
    ctx.primary_object = ctx.objects_by_id.get(0, ctx.objects[0])   # primary (largest) object
    groups, extr = ctx.groups, ctx.extr
    assert groups is not None and extr is not None and ctx.cameras is not None
    if ctx.opts.verbose:
        print(f"[groups] {len(groups)} group(s): {groups}")
    ref_cam = groups[0][0]
    ctx.ref_cam = ref_cam
    by_fo: Dict[Tuple[int, int], List[Tuple[int, np.ndarray]]] = defaultdict(list)
    for o in ctx.obs:
        if o.T_c_o is not None and o.cam_id in extr:
            by_fo[(o.object_id, o.frame_id)].append((o.cam_id, o.T_c_o))
    object_poses: Dict[Tuple[int, int], np.ndarray] = {}
    for key, lst in by_fo.items():
        object_poses[key] = average_object_pose_in_group(lst, extr, ref_cam)

    ctx.rig = RigState(cameras=ctx.cameras, T_c_g=extr, ref_cam_id=ref_cam,
                       object_poses=object_poses, objects=ctx.objects_by_id,
                       img_size=ctx.img_size)


# 4. hierarchical refinement, MC-Calib's staged structure, every stage an analytic-Jacobian BA
#    (no autodiff), robust IRLS weighting (no rejection).

def _step_ba_object_poses(ctx: "RunContext") -> None:
    """(a) Per-object: refine each frame's object pose with cameras+intrinsics fixed
    (estimatePoseAllObjects / computeAllObjPoseInCameraGroup): a metric BA warm-up of the
    closed-form averaged object poses before any extrinsic moves."""
    if ctx.on_iter is not None and hasattr(ctx.on_iter, "set_stage"):
        ctx.on_iter.set_stage("(a) per-object pose warm-up")
    n0 = len(ctx.ba_log)
    ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=True, fix_extrinsics=True,
                            robust_kernel="huber", robust_scale="auto", verbose=ctx.opts.verbose,
                            on_iter=ctx.on_iter, log=ctx.ba_log)
    ctx.label_since("a_object_poses", n0)


def _step_ba_group_extrinsics(ctx: "RunContext") -> None:
    """(b) Per-camera-group: refine each group's extrinsics + its object poses, intrinsics
    fixed (calibrateCameraGroup / refineAllCameraGroupAndObjects). Single group -> whole-rig
    poses-only; multiple groups -> each independently before the joint pass."""
    groups = ctx.groups
    assert groups is not None
    if ctx.on_iter is not None and hasattr(ctx.on_iter, "set_stage"):
        ctx.on_iter.set_stage("(b) per-camera-group extrinsics" if len(groups) > 1
                              else "(b) rig extrinsics")
    n0 = len(ctx.ba_log)
    ctx.rig = bundle.refine_groups(ctx.rig, ctx.obs, groups,
                                   robust_kernel="huber", robust_scale="auto",
                                   verbose=ctx.opts.verbose, on_iter=ctx.on_iter,
                                   log=ctx.ba_log)
    ctx.label_since("b_group_extrinsics", n0)


def _joint_ba(ctx: "RunContext", name: str) -> None:
    """The robust joint BA (Cauchy + GNC, or GNC-TLS with a noise bound) every repair stage
    re-runs, labelled ``name``."""
    opts = ctx.opts
    n0 = len(ctx.ba_log)
    ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics,
                            robust_kernel="cauchy", robust_scale="auto",
                            gnc_iters=opts.gnc_iters, gnc_start=opts.gnc_start,
                            noise_bound=opts.noise_bound, verbose=opts.verbose,
                            on_iter=ctx.on_iter, log=ctx.ba_log)
    ctx.label_since(name, n0)


def _step_ba_global_joint(ctx: "RunContext") -> None:
    """(c) Global joint: full rig + (optionally) intrinsics with a redescending Cauchy kernel
    and a short GNC anneal (refineAllCameraGroupAndObjectsAndIntrinsics).

    Graduated non-convexity anneals the robust scale from ``gnc_start``×MAD down. A wider
    start + more steps escapes the bad-data basin under heavy (≈50%) gross-outlier
    contamination, where a MAD scale is itself corrupted — measurably more robust at the
    breakdown point with negligible cost on clean data."""
    fix_intrinsics = ctx.opts.fix_intrinsics
    if ctx.on_iter is not None and hasattr(ctx.on_iter, "set_stage"):
        partial = is_partial(fix_intrinsics, ctx.rig.cameras)
        ctx.on_iter.set_stage("(c) global joint BA" + (" + intrinsics" if fix_intrinsics is False
                                                         else " + unheld intrinsics" if partial
                                                         else ""))
    _joint_ba(ctx, "c_global_joint")


def _recovery_band_px(opts) -> float:
    """Whole-frame pose-recovery support band (px): the GNC-TLS inlier band of the noise
    bound, ``3.03`` px without one."""
    return 3.03 * opts.noise_bound if opts.noise_bound is not None else 3.03


def _step_pose_recovery(ctx: "RunContext") -> None:
    """(c4) Redescending losses can give a badly initialized frame almost no influence.
    Try a new pose against the whole frame before treating its pixels as outliers."""
    ctx.rig, recovered = recover_frame_poses(ctx.rig, ctx.obs,
                                             threshold_px=_recovery_band_px(ctx.opts))
    ctx.recovery.extend(dict(r, stage="c4_pose_recovery") for r in recovered)
    ctx.last_recovery = recovered


def _step_ba_after_pose_recovery(ctx: "RunContext") -> None:
    """(c4) Re-solve the joint BA when pose recovery accepted a new frame pose."""
    if any(r["accepted"] for r in ctx.last_recovery):
        _joint_ba(ctx, "c4_after_pose_recovery")


def _step_outlier_rejection(ctx: "RunContext") -> None:
    """(c.5) Gross-outlier rejection (MC-Calib's ``ransac_threshold``).

    The robust BA above recovers the correct rig even with mis-detections, but a
    *self-consistent* blunder — e.g. a ChArUco board a different OpenCV build mis-decodes
    (wrong corner ids -> a plausible-but-wrong pose, low per-board RMS) — stays in the object
    set and inflates every reported metric while contributing nothing true. It only reveals
    itself once composed with the assembled rig, so gate on the rig reprojection, hard-drop,
    and re-solve (`_step_ba_after_outlier_rejection`). Down-weighting alone cannot:
    ``per_observation_errors`` still counts it, so a correct calibration reads as a 25px
    failure. Off unless ``reproj_gate_px`` set (an API caller may pass ``reproj_gate_px``
    explicitly; the inherited config field ``ransac_threshold`` is parsed for compatibility but
    is deliberately not auto-wired). Cleans the caller's observation list in place."""
    reproj_gate_px = ctx.opts.reproj_gate_px
    ctx.dropped = []
    if reproj_gate_px and reproj_gate_px > 0:
        kept, dropped = _reject_outlier_observations(ctx.rig, ctx.obs, reproj_gate_px)
        ndrop = len(dropped)
        if ndrop:
            ctx.obs[:] = kept                            # clean the caller's set (metrics/save)
            live = {(o.object_id, o.frame_id) for o in ctx.obs}
            ctx.rig.object_poses = {k: v for k, v in ctx.rig.object_poses.items() if k in live}
            if ctx.opts.verbose:
                print(f"[outliers] dropped {ndrop} board observation(s) reprojecting > "
                      f"{reproj_gate_px:.1f}px through the rig (mis-detections); re-solving")
            ctx.dropped = dropped
            ctx.rig.rejected = list(dropped)


def _step_ba_after_outlier_rejection(ctx: "RunContext") -> None:
    """(c.5) Re-solve the joint BA without the dropped observations, and record them."""
    if ctx.dropped:
        _joint_ba(ctx, "c5_after_outlier_rejection")
        ctx.rig.rejected = list(ctx.dropped)


def _target_flags(ctx: "RunContext") -> Tuple[bool, bool]:
    """``(multi_board, bend)`` of the target refinement, computed on first use and kept.

    build_objects fixes inter-board poses from averaged single-view PnP and no BA stage before
    (d) touches them, so their error is frozen into the object unless refined. A single board
    has no inter-board pose to refine, but it can bow like any other: "bend" runs the board
    stage for it too, with the bow as the only target parameters."""
    mode = ctx.opts.structure_mode
    if ctx.multi_board is None:
        ctx.multi_board = (any(len(o.board_ids) > 1 for o in ctx.rig.objects.values())
                           if mode in ("rigid", "bend")
                           else len(ctx.primary_object.board_ids) > 1)
    return ctx.multi_board, mode == "bend"


def _step_structure_boards(ctx: "RunContext") -> None:
    """(d) ``rigid``/``bend`` target refinement: each non-reference board's 6-DOF pose (and,
    for ``bend``, its bow) joins one joint BA with the printed shape held, so it cannot absorb
    per-corner detector bias; alternating it with the BA zig-zags and stalls."""
    opts = ctx.opts
    structure_mode = opts.structure_mode
    multi_board, bend = _target_flags(ctx)
    if structure_mode in ("rigid", "bend") and (multi_board or bend):
        if ctx.on_iter is not None and hasattr(ctx.on_iter, "set_stage"):
            ctx.on_iter.set_stage(f"(d) {structure_mode} board-pose refinement")
        n0 = len(ctx.ba_log)
        ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics,
                                robust_kernel="cauchy", robust_scale="auto", refine_boards=True,
                                bend_boards=bend, gnc_iters=opts.gnc_iters,
                                gnc_start=opts.gnc_start, noise_bound=opts.noise_bound,
                                verbose=opts.verbose, on_iter=ctx.on_iter, log=ctx.ba_log)
        ctx.label_since(f"d_{structure_mode}_boards", n0)


def _step_structure_free(ctx: "RunContext") -> None:
    """(d) ``free`` target refinement: re-triangulate every point (MC-Calib's refineObject),
    alternating with a light joint polish. Every corner moves except three spanning corners of
    the reference board, which hold the scale and frame -- so a single board works too (an
    uneven print is per corner)."""
    from .engine.stage import caller_stacklevel
    opts = ctx.opts
    _target_flags(ctx)
    if opts.structure_mode != "free":
        return
    if opts.structure_prior_sigma is None:
        warnings.warn("unconstrained structure refinement can absorb camera/detection bias; "
                      "supply structure_prior_sigma in target units for a geometry prior",
                      UserWarning, stacklevel=caller_stacklevel(_SOLVE_WARNING_SITE))
    prior_points = ctx.rig.objects[next(iter(ctx.rig.objects))].pts_3d.copy()
    prev = float("inf")
    structure_rounds = opts.structure_rounds
    for round_i in range(structure_rounds):
        ctx.rig = bundle.refine_object_structure(ctx.rig, ctx.obs,
                                                 prior_sigma=opts.structure_prior_sigma,
                                                 prior_points=prior_points)
        # a light joint polish each round (no GNC, capped iters): the structure step did
        # the heavy lifting, so the BA only has to absorb it — full-length GNC passes here
        # were ~80% of total runtime for <0.5% extra accuracy.
        if ctx.on_iter is not None and hasattr(ctx.on_iter, "set_stage"):
            ctx.on_iter.set_stage(f"(d) structure refinement {round_i + 1}/{structure_rounds}")
        n0 = len(ctx.ba_log)
        ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics,
                                robust_kernel="cauchy", robust_scale="auto", max_iter=25,
                                verbose=opts.verbose, on_iter=ctx.on_iter, log=ctx.ba_log)
        ctx.label_since(f"d_free_structure_{round_i + 1}", n0)
        cur = max_or_nan(bundle.reprojection_rms(ctx.rig, ctx.obs).values())
        if prev - cur < 0.003 * prev:           # converged -> stop early
            break
        prev = cur


#: Where the free-structure warning points: the caller of `calibrate_rig`, or the
#: `calibrate_scenario` frame itself (which called `calibrate_rig` before the run was staged).
_SOLVE_WARNING_SITE = {("ds_msp.rig.calibrate", "calibrate_rig"): 1,
                       ("ds_msp.rig.pipeline", "calibrate_scenario"): 0}


def _step_final_pose_recovery(ctx: "RunContext") -> None:
    """(e) Board/lens refinement can change which frames are supported. Check the returned
    geometry as well (`_step_ba_final` polishes the same parameterization if repaired)."""
    ctx.rig, recovered = recover_frame_poses(ctx.rig, ctx.obs,
                                             threshold_px=_recovery_band_px(ctx.opts))
    ctx.recovery.extend(dict(r, stage="e_pose_recovery") for r in recovered)
    ctx.last_recovery = recovered


def _step_ba_final(ctx: "RunContext") -> None:
    """(e) The final joint BA, after a repaired frame pose, and always after the free
    structure polish when a noise bound is set: the light polish is not the robust objective,
    so the returned estimate must come from the high-breakdown solve."""
    opts = ctx.opts
    structure_mode = opts.structure_mode
    multi_board, bend = _target_flags(ctx)
    final_tls = structure_mode == "free" and opts.noise_bound is not None
    if any(r["accepted"] for r in ctx.last_recovery) or final_tls:
        n0 = len(ctx.ba_log)
        ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics,
                                robust_kernel="cauchy", robust_scale="auto",
                                refine_boards=(multi_board or bend)
                                and structure_mode in ("rigid", "bend"),
                                bend_boards=bend,
                                noise_bound=opts.noise_bound, gnc_iters=opts.gnc_iters,
                                gnc_start=opts.gnc_start, verbose=opts.verbose,
                                on_iter=ctx.on_iter, log=ctx.ba_log)
        ctx.label_since("e_after_pose_recovery", n0)


def _step_solver_report(ctx: "RunContext") -> None:
    """Record how each solve step ended on ``rig.solver_report`` (keep this stage last)."""
    fe_report = getattr(ctx.front_end, "report", None)
    rig = ctx.rig
    rig.solver_report = {"stages": ctx.ba_log, "links": ctx.links,
                         "bridge_graph": ctx.opts.bridge_graph,
                         "estimator": _final_estimator(ctx.ba_log),
                         "pose_recovery": ctx.recovery,
                         "frame_support": frame_support(rig, ctx.obs,
                                                        threshold_px=_recovery_band_px(ctx.opts)),
                         "front_end": ({str(c): v for c, v in fe_report.items()}
                                       if fe_report is not None else None)}


def _final_estimator(stages: List[Dict]) -> Optional[Dict]:
    """The objective of the BA solve that produced the returned estimate -- the last entry of
    the stage log, whichever stage that was -- for a covariance that matches it
    (`bundle.covariance_estimator`): ``kernel`` (``"tls"`` for GNC-TLS), ``scale``
    (fixed M-estimator scale, ``None`` = MAD auto), ``tls_band`` (px) and ``tls_mu`` (final
    GNC parameter: with the final state it reproduces the final inlier weights exactly) and
    the ``stage``/``solver`` it came from. ``None`` when no stage logged an estimator."""
    if not stages or not stages[-1].get("kernel"):
        return None
    last = stages[-1]
    return {k: last.get(k)
            for k in ("stage", "solver", "kernel", "scale", "tls_band", "tls_mu", "residual")}


STRUCTURE_MODES = ("rigid", "bend", "free", "off")


def resolve_structure_mode(structure_mode: Optional[str], refine_structure: bool = False) -> str:
    """Normalize the multi-board target-refinement mode; legacy ``refine_structure=True``
    selects ``"free"`` when no explicit mode is given, otherwise the default is ``"rigid"``."""
    if structure_mode is None:
        return "free" if refine_structure else "rigid"
    mode = str(structure_mode).strip().lower()
    if mode not in STRUCTURE_MODES:
        raise ValueError(f"structure_mode must be one of {STRUCTURE_MODES}, got {structure_mode!r}")
    return mode
