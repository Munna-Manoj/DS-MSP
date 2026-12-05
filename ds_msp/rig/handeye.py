"""Hand-eye linking for non-overlapping camera groups
(``handeyeBootstraptTranslationCalibration``, geometrytools.cpp:621).

When ``rig.extrinsics`` yields more than one connected component (camera groups that
never co-observe an object), the inter-group transform cannot come from direct
covisibility. It is recovered from the *motion* of the object as seen by a camera in
each group: cluster the motions, run repeated Tsai hand-eye solves on diverse motion
subsets, gate by rotational consistency (15 deg), and aggregate.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np

from ..core.lie import so3_log
from .averaging import average_rotation, average_translation, robust_average_transform


def _rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _kmeans(x: np.ndarray, k: int, rng: np.random.Generator, *, attempts: int = 5,
            max_iter: int = 10, eps: float = 0.01) -> np.ndarray:
    """Cluster labels for the rows of ``x``: k-means++ seeding, Lloyd iterations until no
    centre moves more than ``eps`` (or ``max_iter``), best compactness over ``attempts``
    restarts -- the same criteria ``cv2.kmeans`` was called with here.

    The only randomness is ``rng``, so the result depends on the caller's seed alone.
    ``cv2.kmeans`` draws from OpenCV's process-global RNG instead, which made the clustering
    depend on whatever had consumed that RNG earlier in the process.
    """
    n = len(x)
    best_labels, best_compact = np.zeros(n, int), np.inf
    for _ in range(attempts):
        centres = [x[rng.integers(n)]]
        for _c in range(1, k):
            d2 = np.min(((x[:, None, :] - np.asarray(centres)[None]) ** 2).sum(-1), axis=1)
            total = float(d2.sum())
            centres.append(x[rng.choice(n, p=d2 / total)] if total > 0.0 else x[rng.integers(n)])
        C = np.asarray(centres, float)
        for _it in range(max_iter):
            labels = np.argmin(((x[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
            C_new = C.copy()
            for j in range(k):
                members = x[labels == j]
                if len(members):
                    C_new[j] = members.mean(axis=0)
            moved = float(np.max(np.linalg.norm(C_new - C, axis=1)))
            C = C_new
            if moved <= eps:
                break
        labels = np.argmin(((x[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        compact = float(((x - C[labels]) ** 2).sum())
        if compact < best_compact:
            best_labels, best_compact = labels, compact
    return best_labels


def _tsai_solve(motions_a: List[np.ndarray], motions_b: List[np.ndarray],
                min_angle: float = 1e-3) -> Optional[np.ndarray]:
    """Solve ``M_b = X · M_a · X⁻¹`` for the rigid transform ``X = T_b_a`` from paired
    relative motions (Tsai–Lenz). Rotation: ``log(R_b) = R_X · log(R_a)`` solved by SVD
    (Kabsch); translation: ``(R_{M_b} − I) t_X = R_X t_{M_a} − t_{M_b}`` by least squares.

    A direct solve avoids ``cv2.calibrateHandEye``'s absolute-pose convention (it rebuilds
    motions internally, so feeding it motions is wrong). Motions with near-zero rotation
    carry no constraint and are dropped (need rotational diversity); fewer than two
    rotational motions leave the rotation unidentified and return ``None``.
    """
    A, B = [], []
    for Ma, Mb in zip(motions_a, motions_b):
        a = so3_log(Ma[:3, :3])
        if np.linalg.norm(a) < min_angle:
            continue
        A.append(a)
        B.append(so3_log(Mb[:3, :3]))
    if len(A) < 2:
        return None
    A, B = np.array(A), np.array(B)
    U, _, Vt = np.linalg.svd(B.T @ A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rx = U @ D @ Vt
    C, d = [], []
    for Ma, Mb in zip(motions_a, motions_b):
        C.append(Mb[:3, :3] - np.eye(3))
        d.append(Rx @ Ma[:3, 3] - Mb[:3, 3])
    tx = np.linalg.lstsq(np.vstack(C), np.concatenate(d), rcond=None)[0]
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = Rx, tx
    return X


def _paired_motions(poses_a, poses_b, idx, labels=None):
    """Relative motions between consecutive entries of ``idx``. With ``labels`` (one
    hashable per pose: which object each side observed), a motion is only formed between
    poses with equal labels -- a "motion" between two different targets is not a rigid-body
    motion of the rig. The order of ``idx`` is kept within each label."""
    if labels is None:
        chains = [list(idx)]
    else:
        by: Dict = {}
        for i in idx:
            by.setdefault(labels[i], []).append(i)
        chains = list(by.values())
    Ma, Mb = [], []
    for ch in chains:
        for u, v in zip(ch[:-1], ch[1:]):
            Ma.append(poses_a[v] @ np.linalg.inv(poses_a[u]))
            Mb.append(poses_b[v] @ np.linalg.inv(poses_b[u]))
    return Ma, Mb


def handeye_bootstrap(poses_a: List[np.ndarray], poses_b: List[np.ndarray], *,
                      nb_cluster: int = 20, nb_pick: int = 6, nb_it: int = 200,
                      gate_deg: float = 15.0, seed: int = 0,
                      pair_labels: Optional[list] = None) -> Optional[np.ndarray]:
    """Estimate ``T_b_a`` (group-a-ref -> group-b-ref) from paired absolute object poses
    ``poses_a[i]`` / ``poses_b[i]`` (object->camera 4x4) observed in the same frame.
    ``pair_labels[i]`` (optional) identifies the target pair behind sample ``i``; motions are
    then only formed between samples with the same label.
    Returns ``None`` when the motions have too little rotation to identify ``T_b_a``.
    """
    n = len(poses_a)
    if n < 3:
        return _single_handeye(poses_a, poses_b, pair_labels)
    feats = np.array([np.r_[Ta[:3, 3], Tb[:3, 3]] for Ta, Tb in zip(poses_a, poses_b)], float)
    k = min(nb_cluster, n)
    labels = _kmeans(feats, k, np.random.default_rng([seed, 1]))
    by_cluster: Dict[int, List[int]] = {}
    for i, c in enumerate(labels):
        by_cluster.setdefault(int(c), []).append(i)

    rng = np.random.default_rng(seed)
    Rs, ts = [], []
    for _ in range(nb_it):
        clusters = rng.permutation(list(by_cluster))[:nb_pick]
        sel = [int(rng.choice(by_cluster[c])) for c in clusters]
        if len(sel) < 3:
            continue
        # relative motions between consecutive selected poses (same target only)
        Ma_list, Mb_list = _paired_motions(poses_a, poses_b, sel, pair_labels)
        X = _tsai_solve(Ma_list, Mb_list)
        if X is None:
            continue
        # consistency: X must satisfy Mb @ X ~ X @ Ma for each motion
        worst = max((_rot_angle_deg((np.linalg.inv(Mb @ X) @ (X @ Ma))[:3, :3])
                     for Ma, Mb in zip(Ma_list, Mb_list)), default=180.0)
        if worst < gate_deg:
            Rs.append(X[:3, :3])
            ts.append(X[:3, 3])

    if len(Rs) > 3:
        R = average_rotation(Rs)
        t = average_translation(np.array(ts))
    else:
        return _single_handeye(poses_a, poses_b, pair_labels)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _single_handeye(poses_a, poses_b, labels=None) -> Optional[np.ndarray]:
    """Fallback solve over all consecutive (same-target) motions (no RANSAC clustering);
    ``None`` when the motions do not identify the transform."""
    if len(poses_a) < 2:
        return None
    Ma, Mb = _paired_motions(poses_a, poses_b, range(len(poses_a)), labels)
    return _tsai_solve(Ma, Mb)


def link_groups(groups: List[List[int]], extr: Dict[int, np.ndarray],
                object_obs, *, he_approach: int = 0,
                report: Optional[List[Dict]] = None, bridge_graph: str = 'legacy') -> Dict[int, np.ndarray]:
    """Merge non-overlapping camera groups into one frame.

    Each group's cameras keep their intra-group ``T_c_g`` (relative to the group's own
    reference). We estimate the transform from each non-base group's reference camera to
    the base group's reference camera via hand-eye on the object motion seen by each group,
    then re-base every camera in that group. Returns a flat ``{cam: T_c_g0}``.

    ``he_approach`` mirrors MC-Calib's config key: ``0`` = the robust bootstrap
    (cluster + RANSAC Tsai, ``handeye_bootstrap``); ``1`` = the traditional single Tsai
    solve over all motions (``_single_handeye``).

    Object poses are taken from every camera of a group, lifted into the group's reference
    frame through its intra-group extrinsic and robust-averaged per (frame, object); a sample
    pairs the two groups' poses of one frame, and motions are only formed between samples of
    the same (base object, group object) pair, so different targets are never mixed into one
    motion sequence.

    A group that cannot be linked (fewer than 3 usable frames shared with the base group, or
    motions without enough rotation) keeps its own frame as the guess, i.e. its
    reference camera is placed at the base reference. That is a placeholder, not an estimate,
    so it raises a ``RuntimeWarning``. ``report``, when given, gets one entry per linked group:
    ``{"group", "common_frames", "method", "linked"}``.
    """
    if bridge_graph == "strict":
        from .bridge_graph import strict_link_groups
        return strict_link_groups(groups, extr, object_obs, report)
    if bridge_graph != "legacy":
        raise ValueError("bridge_graph must be 'legacy' or 'strict'")
    solve = (handeye_bootstrap if int(he_approach) == 0 else
             (lambda pa, pb, pair_labels=None: _single_handeye(pa, pb, pair_labels)))
    base = groups[0]
    out = {c: extr[c].copy() for c in base}

    def group_poses(group):
        """``{(frame_id, object_id): T_gref_o}``: every member camera's object pose lifted
        into the group's reference frame (``inv(T_c_gref) @ T_c_o``), robust-averaged when
        several members see the same (frame, object)."""
        members = set(group)
        lifted: Dict = {}
        for o in object_obs:
            if o.cam_id in members and o.T_c_o is not None and o.cam_id in extr:
                P = np.linalg.inv(extr[o.cam_id]) @ o.T_c_o
                if np.isfinite(P).all():
                    key = (o.frame_id, getattr(o, "object_id", 0))
                    lifted.setdefault(key, []).append((o.cam_id, P))
        poses = {}
        for key, items in lifted.items():
            items.sort(key=lambda p: p[0])
            poses[key] = (items[0][1] if len(items) == 1 else
                          robust_average_transform([P for _, P in items]))
        return poses

    def paired(pa_by, pb_by):
        """Same-frame sample pairs ``(frame, object_a, object_b)``; the label is the object
        pair, so motions never mix targets on either side."""
        fa: Dict = {}
        for f, oid in pa_by:
            fa.setdefault(f, []).append(oid)
        fb: Dict = {}
        for f, oid in pb_by:
            fb.setdefault(f, []).append(oid)
        keys = [(f, oa, ob) for f in sorted(fa.keys() & fb.keys())
                for oa in sorted(fa[f]) for ob in sorted(fb[f])]
        return keys

    base_poses = group_poses(base)
    for group in groups[1:]:
        gposes = group_poses(group)
        keys = paired(base_poses, gposes)
        common = sorted({f for f, _, _ in keys})
        labels = [(oa, ob) for _, oa, ob in keys]
        # a target pair seen in a single frame forms no motion; leave it out
        support: Dict = {}
        for lab in labels:
            support[lab] = support.get(lab, 0) + 1
        usable = [i for i, lab in enumerate(labels) if support[lab] >= 2]
        T_gref_baseref = None
        if len(usable) >= 3:
            pa = [base_poses[(keys[i][0], keys[i][1])] for i in usable]
            pb = [gposes[(keys[i][0], keys[i][2])] for i in usable]
            lab = [labels[i] for i in usable]
            if len(set(lab)) == 1:
                T_gref_baseref = solve(pa, pb)                 # base-ref -> g-ref
            else:
                T_gref_baseref = solve(pa, pb, pair_labels=lab)
        if report is not None:
            report.append({"group": [int(c) for c in group], "common_frames": len(common),
                           "method": "bootstrap" if int(he_approach) == 0 else "tsai",
                           "linked": T_gref_baseref is not None})
        if T_gref_baseref is None:
            warnings.warn(
                f"hand-eye could not link camera group {group} to the base group "
                f"({len(common)} shared frame(s); needs at least 3 with rotational variety): "
                f"its extrinsics start from an identity placeholder", RuntimeWarning,
                stacklevel=2)
            T_gref_baseref = np.eye(4)
        # re-base: camera in group has T_c_gref; want T_c_baseref = T_c_gref @ T_gref_baseref
        for c in group:
            out[c] = extr[c] @ T_gref_baseref
    return out
