"""Known-truth tests for rigid hand-eye information, not pixel BA."""

import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ds_msp.rig.handeye import _single_handeye, link_groups

pytestmark = pytest.mark.req("FR-RIG-037")


def T(rv, xyz):
    q = np.eye(4)
    q[:3, :3] = Rotation.from_rotvec(rv).as_matrix()
    q[:3, 3] = xyz
    return q


def poses():
    rng = np.random.default_rng(17813)
    return [
        T(rng.uniform(-0.65, 0.65, 3), rng.uniform([-0.3, -0.3, 1.6], [0.3, 0.3, 2.4]))
        for _ in range(20)
    ]


def row(cam, frame, board, q):
    return SimpleNamespace(cam_id=cam, frame_id=frame, object_id=board, T_c_o=q)


def test_indirect_group_bridge_is_provably_excited_but_legacy_only_links_base():
    P = poses()
    X = [
        np.eye(4),
        T([0.17, -0.22, 0.11], [0.22, 0.13, 0.31]),
        T([-0.21, 0.18, 0.34], [-0.27, 0.19, 0.41]),
    ]
    groups = [[0], [1], [2]]
    windows = [range(10), range(20), range(10, 20)]
    rows = [row(c, f, c, X[c] @ P[f]) for c in range(3) for f in windows[c]]

    def edge(c, d):
        fs = sorted(set(windows[c]) & set(windows[d]))
        aa = [X[c] @ P[f] for f in fs]
        bb = [X[d] @ P[f] for f in fs]
        rv = Rotation.from_matrix(
            np.stack([(b @ np.linalg.inv(a))[:3, :3] for a, b in zip(aa[:-1], aa[1:])])
        ).as_rotvec()
        assert np.linalg.svd(rv, compute_uv=False)[1] > 0.2
        H = _single_handeye(aa, bb)
        np.testing.assert_allclose(H, X[d] @ np.linalg.inv(X[c]), atol=1.0e-12)
        return H

    np.testing.assert_allclose(edge(1, 2) @ edge(0, 1), X[2], atol=1.0e-12)
    assert not (set(windows[0]) & set(windows[2]))
    status = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = link_groups(
            groups, {c: np.eye(4) for c in range(3)}, rows, he_approach=1, report=status
        )
    np.testing.assert_allclose(got[1], X[1], atol=1.0e-12)
    assert status[1]["common_frames"] == 0 and not status[1]["linked"] and caught
    np.testing.assert_allclose(got[2], np.eye(4))
    assert np.linalg.norm(got[2][:3, 3] - X[2][:3, 3]) > 0.50


def test_single_axis_poses_are_indistinguishable_despite_nonzero_angles():
    X = T([0.1, -0.2, 0.32], [0.24, 0.15, 0.32])
    P = [T([0, 0, a], [0, 0, 1.9]) for a in np.linspace(-0.65, 0.65, 11)]
    P2 = [X @ p for p in P]
    rel = [b @ np.linalg.inv(a) for a, b in zip(P[:-1], P[1:])]
    rel2 = [b @ np.linalg.inv(a) for a, b in zip(P2[:-1], P2[1:])]
    U = T([0, 0, 0.23], [0, 0, 0.48])
    assert min(np.linalg.norm(Rotation.from_matrix(z[:3, :3]).as_rotvec()) for z in rel) > 0.1
    for M in rel:
        np.testing.assert_allclose(U @ M, M @ U, atol=1e-12)
    for H in (X, X @ U):
        for a, b in zip(rel, rel2):
            np.testing.assert_allclose(b @ H, H @ a, atol=1e-12)
    C = np.concatenate([v[:3, :3] - np.eye(3) for v in rel2], axis=0)
    assert np.linalg.matrix_rank(C, tol=1e-10) == 2
    status = []
    got = link_groups(
        [[0], [1]],
        {0: np.eye(4), 1: np.eye(4)},
        [row(c, i, c, p) for c, ps in enumerate((P, P2)) for i, p in enumerate(ps)],
        he_approach=1,
        report=status,
    )
    assert status[0]["linked"]  # current false-positive: seed not identifiable
    assert np.linalg.norm(got[1][:3, 3] - X[:3, 3]) > 0.2


def test_concurrent_distinct_rigid_boards_do_not_change_legacy_seed():
    """Legacy linking keys poses by (frame, object) and only pairs same-target motions, so
    a second board seen in some frames neither replaces the first nor changes the seed."""
    P = poses()
    X = T([0.12, -0.15, 0.23], [0.24, 0.15, 0.32])
    C = T([0.15, 0.18, -0.22], [0.12, 0.34, 0.17])
    correct = [row(0, i, 0, p) for i, p in enumerate(P)]
    extra = [row(0, i, 1, P[i] @ C) for i in range(0, len(P), 2)]
    other = [row(1, i, 2, X @ p) for i, p in enumerate(P)]
    identity = {0: np.eye(4), 1: np.eye(4)}
    same = link_groups([[0], [1]], identity, extra + correct + other, he_approach=1)[1]
    mixed = link_groups([[0], [1]], identity, correct + extra + other, he_approach=1)[1]
    np.testing.assert_allclose(same, X, atol=1.0e-9)
    np.testing.assert_allclose(mixed, X, atol=1.0e-9)
