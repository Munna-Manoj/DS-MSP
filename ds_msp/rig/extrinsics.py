"""Camera-group extrinsics initialization — co-visibility over objects, not boards
(``computeCamerasPairPose`` -> ``initInterTransform`` -> ``initInterCamerasGraph`` ->
``initCameraGroup``, McCalib.cpp:1054-1163).

Each directed edge (a, b) maps camera a coordinates into camera b coordinates.
Traversing from the group reference to a camera therefore left-multiplies each
successive edge to obtain the group-reference-to-camera transform.

An edge is only trusted when its per-frame samples agree: it needs at least
:data:`MIN_EDGE_SAMPLES` co-observations and a consensus fraction (share of samples
within :data:`CONSENSUS_ROT_TOL_DEG` / :data:`CONSENSUS_TRANS_FRAC` of the fused
estimate) of at least :data:`MIN_EDGE_CONSENSUS`. A camera whose every evaluable edge
fails consensus is named in a warning (the signature of mis-associated frame numbers, or of
noisy starting poses) and starts from its most consistent edge; the decision then blocks it
when its fit fails, instead of it calibrating silently to a wrong pose.
"""

from __future__ import annotations

from collections import defaultdict
import warnings
from typing import Dict, List, Tuple

import numpy as np

from .averaging import consensus_average_transform
from .graph import connected_components, covis_weights, shortest_path
from .types import ObjectObs


#: Rotation gate (deg) of the edge consensus test.
CONSENSUS_ROT_TOL_DEG = 2.0
#: Translation gate of the edge consensus test, as a fraction of the median camera-object
#: range of all observations (pose translation error grows with range, and the fraction
#: keeps the test unit-free). 0.015 is 30.5 mm / 27.5 mm at the 2.04 m / 1.83 m median
#: ranges of the two 20-camera lab sessions the thresholds were measured on.
CONSENSUS_TRANS_FRAC = 0.015
#: Minimum consensus fraction for a camera-graph edge. Measured on a 20-camera lab rig with
#: fixed intrinsics (session A: 2 boards, 177 edges; session B: 1 board, 133 edges): with
#: correct frame association the 14 edges (>= 3 samples) of the test camera had consensus
#: 0.67-1.00 in both sessions, and all edges a median of 0.86; after shifting that camera's
#: frame numbers by +1 its edges dropped to 0.00-0.22 (A) and 0.00 (B). A few correct but
#: noisy edges also fall below 0.5 (6 of 148 in A, 1 of 88 in B) and are dropped; their
#: cameras keep other edges.
MIN_EDGE_CONSENSUS = 0.5
#: Minimum per-frame samples (co-observations) for a camera-graph edge: one or two samples
#: cannot show whether they agree.
MIN_EDGE_SAMPLES = 3


def _camera_pair_transforms(object_obs: List[ObjectObs]):
    """For every (frame, object) seen by >1 camera, accumulate inter-camera transforms
    ``T_c2_c1 = T_c2_o @ inv(T_c1_o)`` and co-observation counts."""
    by_fo: Dict[Tuple[int, int], List[ObjectObs]] = defaultdict(list)
    for o in object_obs:
        if o.T_c_o is not None:
            by_fo[(o.frame_id, o.object_id)].append(o)

    samples: Dict[Tuple[int, int], List[np.ndarray]] = defaultdict(list)
    counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for obs in by_fo.values():
        for a in obs:
            for b in obs:
                if a.cam_id == b.cam_id:
                    continue
                T_pair = b.T_c_o @ np.linalg.inv(a.T_c_o)      # camera a -> camera b
                samples[(a.cam_id, b.cam_id)].append(T_pair)
                if a.cam_id < b.cam_id:
                    counts[(a.cam_id, b.cam_id)] += 1
    return samples, counts


def _consistent_edges(samples, counts, trans_tol):
    """Fuse each camera pair's samples and keep only the edges that pass the sample-count
    and consensus tests. Returns ``(inter, kept_counts, rejected)`` where ``rejected[cam]``
    lists ``(other, n_samples, consensus)`` for every edge of ``cam`` that was dropped."""
    rot_tol = np.deg2rad(CONSENSUS_ROT_TOL_DEG)
    inter: Dict[Tuple[int, int], np.ndarray] = {}
    kept: Dict[Tuple[int, int], int] = {}
    rejected: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    for (a, b), n in sorted(counts.items()):
        Ts = samples[(a, b)]
        T_ab, frac = consensus_average_transform(Ts, rot_tol=rot_tol, trans_tol=trans_tol)
        if len(Ts) < MIN_EDGE_SAMPLES or frac < MIN_EDGE_CONSENSUS:
            rejected[a].append((b, len(Ts), frac))
            rejected[b].append((a, len(Ts), frac))
            continue
        inter[(a, b)] = T_ab
        inter[(b, a)] = consensus_average_transform(samples[(b, a)], rot_tol=rot_tol,
                                                    trans_tol=trans_tol)[0]
        kept[(a, b)] = n
    return inter, kept, rejected


def init_camera_groups(object_obs: List[ObjectObs], cam_ids: List[int]):
    """Partition cameras into overlapping groups and seed each camera's extrinsic.

    Returns ``(groups, extrinsics)`` where ``groups`` is a list of camera-id lists (one
    per connected component, each with ``group[0]`` as the reference camera) and
    ``extrinsics[cam_id]`` is the ``T_c_g`` (group-ref -> camera; ref cam = identity).

    Camera pairs with fewer than :data:`MIN_EDGE_SAMPLES` co-observations or a consensus
    below :data:`MIN_EDGE_CONSENSUS` contribute no edge. A camera none of whose edges with
    enough samples is consistent (an offset frame numbering, or noisy starting poses) keeps
    its most consistent edge, with a ``RuntimeWarning`` naming it; the decision then judges
    its fit. A camera left only with too-sparse edges becomes its own group, with a
    ``RuntimeWarning``.
    """
    samples, counts = _camera_pair_transforms(object_obs)
    ranges = [float(np.linalg.norm(o.T_c_o[:3, 3])) for o in object_obs
              if o.T_c_o is not None and np.isfinite(o.T_c_o).all()]
    trans_tol = CONSENSUS_TRANS_FRAC * (float(np.median(ranges)) if ranges else 1.0)
    inter, kept, rejected = _consistent_edges(samples, counts, trans_tol)
    connected = {c for pair in kept for c in pair}
    inconsistent, sparse = [], []
    for cam in sorted(rejected):
        if cam in connected or cam not in set(cam_ids):
            continue
        evaluable = [r for r in rejected[cam] if r[1] >= MIN_EDGE_SAMPLES]
        (inconsistent if evaluable else sparse).append(cam)
    if inconsistent:
        # Low consensus has two causes: wrong frame association (the camera's fit then fails
        # and the decision blocks it, naming frame numbering) and noisy starting poses (e.g.
        # free lenses seeded far from the truth, where the bundle adjustment still converges).
        # Init cannot tell them apart, so it keeps each such camera's best edge and warns.
        rot_tol = np.deg2rad(CONSENSUS_ROT_TOL_DEG)
        lines = []
        for cam in inconsistent:
            ev = sorted((r for r in rejected[cam] if r[1] >= MIN_EDGE_SAMPLES),
                        key=lambda r: (-r[2], -r[1]))
            lines.append(f"camera {cam}: " + ", ".join(
                f"with camera {o} {f:.0%} of {n} frames agree" for o, n, f in ev[:4]))
            o = ev[0][0]
            a, b = min(cam, o), max(cam, o)
            for x, y in ((a, b), (b, a)):
                inter[(x, y)] = consensus_average_transform(samples[(x, y)], rot_tol=rot_tol,
                                                            trans_tol=trans_tol)[0]
            kept[(a, b)] = counts[(a, b)]
        warnings.warn(
            "camera(s) " + ", ".join(str(c) for c in inconsistent) + " share frames with "
            "other cameras but their relative poses disagree from frame to frame (no edge "
            f"reaches {MIN_EDGE_CONSENSUS:.0%} of samples within {CONSENSUS_ROT_TOL_DEG:g} deg"
            f" / {trans_tol:.3g} scene units): " + "; ".join(lines) + ". Each starts from "
            "its most consistent edge. If its fit then fails, the frame numbering of that "
            "camera is probably offset from the others (images taken at the same instant must "
            "carry the same frame number), or a target that moved independently was treated "
            "as rigid", RuntimeWarning, stacklevel=2)
    if sparse:
        warnings.warn(
            "camera(s) " + ", ".join(str(c) for c in sparse) + f" co-observe the target "
            f"with other cameras in fewer than {MIN_EDGE_SAMPLES} frames; they start as "
            "their own camera group", RuntimeWarning, stacklevel=2)
    weights = covis_weights(kept)
    comps = connected_components(sorted(cam_ids), weights)

    extrinsics: Dict[int, np.ndarray] = {}
    groups: List[List[int]] = []
    for comp in comps:
        ref = comp[0]
        groups.append(list(comp))
        for cam in comp:
            T = np.eye(4)
            if cam != ref:
                path = shortest_path(ref, cam, weights)
                for cur, nxt in zip(path[:-1], path[1:]):
                    T = inter[(cur, nxt)] @ T                 # T_nxt_cur @ T_cur_ref
            extrinsics[cam] = T
    return groups, extrinsics
