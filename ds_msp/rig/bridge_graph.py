"""Conservative, opt-in camera-group bridge seeding from fixed target trajectories."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import heapq

import numpy as np

from ..core.lie import so3_log
from .averaging import robust_average_transform
from .bridge_refusal import refusal


def _limits(scale):
    # Translation tolerances are in capture length units relative to typical range.
    return .035, .005 * scale


def _errors(x, y):
    z = np.linalg.inv(x) @ y
    return float(np.linalg.norm(so3_log(z[:3, :3]))), float(np.linalg.norm(z[:3, 3]))


def _compatible(x, y, scale):
    return all(e <= t for e, t in zip(_errors(x, y), _limits(scale)))


def _trajectories(groups, extr, rows):
    to_g = {c: i for i, cs in enumerate(groups) for c in cs}
    inv = {c: np.linalg.inv(extr[c]) for c in to_g}
    samples = defaultdict(list)
    for o in rows:
        if o.T_c_o is None or o.cam_id not in to_g:
            continue
        P = inv[o.cam_id] @ o.T_c_o
        if np.isfinite(P).all():
            samples[(to_g[o.cam_id], o.object_id, o.frame_id)].append((o.cam_id, P))
    out = [defaultdict(dict) for _ in groups]
    for (g, oid, f), items in samples.items():
        ordered = sorted(items, key=lambda p: (p[0], tuple(p[1].ravel())))
        out[g][oid][f] = robust_average_transform([v for _, v in ordered])
    return out


def _edge(a, b, same):
    from .handeye import _tsai_solve

    fs = sorted(a.keys() & b.keys())
    rec = {"common_frames": len(fs), "accepted": False}
    if not fs:
        return None, rec | {"reason": "no_shared_frames"}
    if len(fs) < 6:
        return None, rec | {"reason": "insufficient_shared_frames"}
    # Frozen deterministic in-capture validation; the motion fit never sees these frames.
    hold = fs[2::3]
    fit = [f for f in fs if f not in set(hold)]
    rec.update(fit_frames=fit, validation_frames=hold,
               method="same_target" if same else "distinct_target_motion")
    scale = float(np.median([np.linalg.norm(x[f][:3, 3]) for x in (a, b) for f in fit]))
    if not np.isfinite(scale) or scale <= 0:
        return None, rec | {"reason": "invalid_range"}
    if same:
        X = robust_average_transform([b[f] @ np.linalg.inv(a[f]) for f in fit])
        D = np.eye(4)
    else:
        A = [a[v] @ np.linalg.inv(a[u]) for u, v in zip(fit[:-1], fit[1:])]
        B = [b[v] @ np.linalg.inv(b[u]) for u, v in zip(fit[:-1], fit[1:])]
        rot = [np.stack([so3_log(m[:3, :3]) for m in motions]) for motions in (A, B)]
        rn = [np.linalg.svd(p, compute_uv=False)[1] / np.sqrt(len(p)) for p in rot]
        C = np.concatenate([v[:3, :3] - np.eye(3) for v in B])
        tn = np.linalg.svd(C, compute_uv=False)[-1] / np.sqrt(len(B))
        # 0.035 rad/range-normalized thresholds are explicit, conservative policy,
        # not a calibrated confidence interval. Reject exact and practically weak axes.
        rec.update(rotation_secondary_per_motion=[float(x) for x in rn],
                   translation_min_singular_per_motion=float(tn))
        excitation_threshold = .035
        rec['excitation_threshold'] = excitation_threshold
        if min(rn) < excitation_threshold or tn < excitation_threshold:
            return None, rec | {"reason": "insufficient_excitation"}
        X = _tsai_solve(A, B)
        if X is None:
            return None, rec | {"reason": "numerical_fit_failed"}
        D = robust_average_transform([np.linalg.inv(X @ a[f]) @ b[f] for f in fit])
    fit_e = [_errors(X @ a[f] @ D, b[f]) for f in fit]
    hold_e = [_errors(X @ a[f] @ D, b[f]) for f in hold]
    if not np.isfinite(fit_e + hold_e).all():
        return None, rec | {"reason": "nonfinite_motion_error"}
    rec.update(fit_worst_frames=[int(fit[i]) for i in np.argmax(fit_e, axis=0)],
               validation_worst_frames=[int(hold[i]) for i in np.argmax(hold_e, axis=0)],
               fit_max_error=np.max(fit_e, axis=0).tolist(),
               validation_max_error=np.max(hold_e, axis=0).tolist(),
               rotation_limit_rad=_limits(scale)[0], translation_limit=_limits(scale)[1])
    if any(p > lim for p, lim in zip(np.max(fit_e + hold_e, axis=0), _limits(scale))):
        return None, rec | {"reason": "inconsistent_target_motion"}
    rec["accepted"] = True
    return (X, scale, len(hold)), rec


def strict_link_groups(groups, extr, rows, report=None):
    """Rebase all groups via compatible observed edges or refuse to publish a seed.

    Shared target IDs are preferred. Different fixed IDs may bridge only if a
    constant target-pair transform explains the synchronized fitting *and* unseen
    validation frames. This assumes exact synchronization and common metric units.
    Keep each target trajectory distinct; validate every loop before returning.
    """
    poses = _trajectories(groups, extr, rows)
    adjacency = defaultdict(list)
    records = []
    for i, j in combinations(range(len(groups)), 2):
        options = []
        tr = []
        for a in sorted(poses[i]):
            for b in sorted(poses[j]):
                e, rec = _edge(poses[i][a], poses[j][b], a == b)
                tr.append(rec | {"target_a": int(a), "target_b": int(b)})
                if e is not None:
                    options.append((a == b, *e, a, b))
        rec = {"stage": "strict_bridge_v1", "groups": [list(groups[i]), list(groups[j])],
               "pairs": tr, "linked": False, "reason": "no_supported_target_pair"}
        if options:
            options.sort(key=lambda v: (-int(v[0]), -v[3], v[4], v[5]))
            same, X, scale, n, a, b = options[0]
            compatible = all(_compatible(X, opt[1], min(scale, opt[2]))
                             for opt in options[1:])
            if not compatible:
                rec["reason"] = "ambiguous_target_pair_transforms"
            else:
                rec.update(linked=True, reason="validated", selected=[int(a),int(b)])
                cost = 1. / n + (0. if same else 1.)
                adjacency[i].append((j, X, scale, cost))
                adjacency[j].append((i, np.linalg.inv(X), scale, cost))
        records.append(rec)
    if report is not None:
        report.extend(records)
    # Weighted shortest path: supported direct-ID first, then choose higher
    # validation support; each edge is checked again against the final loop.
    states = {0: np.eye(4)}
    dist = {0: 0.}
    queue = [(0., 0)]
    while queue:
        cost, i = heapq.heappop(queue)
        if cost != dist[i]:
            continue
        for j, X, _, edge_cost in sorted(adjacency[i], key=lambda k:k[0]):
            if cost + edge_cost < dist.get(j, np.inf):
                dist[j] = cost + edge_cost
                states[j] = X @ states[i]
                heapq.heappush(queue, (dist[j], j))
    missing = [list(groups[i]) for i in range(len(groups)) if i not in states]
    if missing:
        rs = sorted({q["reason"] for r in records if not r["linked"] for q in r["pairs"] if not q["accepted"]}
                    | {r["reason"] for r in records if not r["linked"]})
        reachable = {c for i in states for c in groups[i]}
        crossing = [r for r in records if (r["groups"][0][0] in reachable) !=
                    (r["groups"][1][0] in reachable)]
        raise refusal(f"strict camera-group bridge disconnected or unobservable: {missing}; {rs}",
                      missing, crossing)
    for i, edges in adjacency.items():
        for j, X, scale, _ in edges:
            if i < j and not _compatible(X @ states[i], states[j], scale):
                raise refusal(f"strict camera-group bridge cycle disagrees: {groups[i]}, {groups[j]}",
                              [groups[i], groups[j]], [], cycle=True)
    return {c: extr[c] @ states[i] for i, cs in enumerate(groups) for c in cs}


def strict_target_transforms(extr, rows, report=None):
    """Only allow fixed target transforms supported after camera graph rebasing."""
    traj, = _trajectories([sorted(extr)], extr, rows)
    approved = {}
    scales = {}
    adjacency = defaultdict(list)
    for a, b in combinations(sorted(traj), 2):
        A, B = traj[a], traj[b]
        fs = sorted(A.keys() & B.keys())
        rec = {"stage": "strict_target_merge_v1", "target_pair": [int(a), int(b)],
               "common_frames": len(fs), "linked": False,
               "reason": "insufficient_shared_frames"}
        if report is not None:
            report.append(rec)
        if len(fs) < 6:
            continue
        hold = fs[2::3]
        hold_set = set(hold)
        fit = [f for f in fs if f not in hold_set]
        scale = float(np.median([np.linalg.norm(x[f][:3, 3]) for x in (A, B) for f in fit]))
        if not np.isfinite(scale) or scale <= 0:
            rec["reason"] = "invalid_range"
            continue
        # merge_objects expects T_b_a (A expressed in B).
        T = robust_average_transform([np.linalg.inv(B[f]) @ A[f] for f in fit])
        fit_e = np.max([_errors(B[f] @ T, A[f]) for f in fit], axis=0)
        hold_e = np.max([_errors(B[f] @ T, A[f]) for f in hold], axis=0)
        rec.update(fit_frames=fit, validation_frames=hold,
                   fit_max_error=fit_e.tolist(), validation_max_error=hold_e.tolist(),
                   rotation_limit_rad=_limits(scale)[0], translation_limit=_limits(scale)[1])
        if any(e > t for e, t in zip(np.maximum(fit_e, hold_e), _limits(scale))):
            rec["reason"] = "independently_moving_or_inconsistent_target"
            continue
        approved[a,b] = T
        approved[b,a] = np.linalg.inv(T)
        scales[a,b] = scale
        adjacency[a].append(b)
        adjacency[b].append(a)
        rec.update(linked=True, reason="validated_fixed_target_pair")
    state = {}
    for i in sorted(traj):
        if i in state:
            continue
        state[i] = np.eye(4)
        queue = [i]
        for a in queue:
            for b in adjacency[a]:
                H = approved[a,b] @ state[a]
                if b not in state:
                    state[b] = H
                    queue.append(b)
                elif not _compatible(H, state[b], scales[min(a,b),max(a,b)]):
                    raise ValueError(f"strict target merge cycle disagrees: {a}, {b}")
    return approved
