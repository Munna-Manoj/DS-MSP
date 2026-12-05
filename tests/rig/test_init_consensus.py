"""Rig initialization trusts only consistent evidence.

* Camera-graph edges need >= MIN_EDGE_SAMPLES co-observations and a consensus of their
  per-frame samples; a camera whose frame numbers are offset from the others is refused by
  name instead of calibrating to a wrong pose.
* Legacy hand-eye group linking never mixes different targets into one motion sequence and
  uses every member camera of a group, not only its reference camera.
* Multi-object merge fuses inter-object samples with the robust average.
"""
import warnings

import numpy as np
import pytest

from ds_msp.core.lie import so3_exp, so3_log
from ds_msp.rig.extrinsics import init_camera_groups
from ds_msp.rig.handeye import link_groups
from ds_msp.rig.merge import merge_objects
from ds_msp.rig.types import ObjectObs

from ._synth import make_object, make_rig


def _T(rvec, t):
    T = np.eye(4)
    T[:3, :3] = so3_exp(np.asarray(rvec, float))
    T[:3, 3] = t
    return T


def _err(A, B):
    """(rotation deg, translation) between two 4x4 transforms."""
    D = np.linalg.inv(A) @ B
    return float(np.degrees(np.linalg.norm(so3_log(D[:3, :3])))), float(np.linalg.norm(D[:3, 3]))


def _obs_with_poses(n_cam=4, n_frame=30, noise_px=0.3, seed=0):
    """make_rig observations with per-view poses resected through the true lenses."""
    from ds_msp.rig.pose_init import estimate_pose_ransac
    obj, obs, _size, gt_ext, gt_models = make_rig(n_cam=n_cam, n_frame=n_frame,
                                                  noise_px=noise_px, seed=seed)
    for o in obs:
        T = estimate_pose_ransac(gt_models[o.cam_id], obj.pts_3d[o.point_rows], o.pts_2d)
        o.T_c_o = T[0] if isinstance(T, tuple) else T
    return obs, gt_ext


# --- finding 1: frame-offset camera refused by name --------------------------------------

@pytest.mark.req("FR-RIG-025")
def test_frame_offset_camera_is_named_and_still_linked():
    """A camera whose frame numbers are offset has no consistent edge: init names it in a
    warning (pointing at frame numbering) and keeps its best edge, so the solve runs and the
    decision judges its fit (camera_fit_bad blocks it) instead of init raising. Raising here
    also refused correct cameras whose starting poses were noisy (free double-sphere lenses
    on the lab rig: cameras 0, 2 and 6 at 20-33% consensus)."""
    obs, _gt = _obs_with_poses()
    for o in obs:
        if o.cam_id == 2:
            o.frame_id += 1                     # camera 2's frame numbers off by one
    with pytest.warns(RuntimeWarning, match=r"camera\(s\) 2 share frames") as rec:
        groups, extr = init_camera_groups(obs, [0, 1, 2, 3])
    assert any("frame numbering" in str(w.message) for w in rec)
    assert groups == [[0, 1, 2, 3]] and 2 in extr


@pytest.mark.req("FR-RIG-025")
def test_correctly_associated_rig_keeps_every_edge():
    """Positive control for the consensus gate: the same rig, correctly numbered, forms one
    group with every camera seeded within 0.5 deg / 30 mm of the truth."""
    obs, gt = _obs_with_poses()
    groups, extr = init_camera_groups(obs, [0, 1, 2, 3])
    assert groups == [[0, 1, 2, 3]]
    for c in range(4):
        r, t = _err(gt[c], extr[c])
        assert r < 0.5 and t < 0.03, (c, r, t)


@pytest.mark.req("FR-RIG-025")
def test_consensus_average_reports_inlier_fraction():
    from ds_msp.geometry.averaging import consensus_average_transform, robust_average_transform
    rng = np.random.default_rng(0)
    X = _T([0.1, -0.4, 0.2], [0.3, 0.0, 0.05])
    good = [_T(rng.normal(0, 0.002, 3), rng.normal(0, 0.002, 3)) @ X for _ in range(7)]
    bad = [_T(rng.normal(0, 0.8, 3), rng.normal(0, 0.5, 3)) @ X for _ in range(3)]
    T, frac = consensus_average_transform(good + bad, rot_tol=np.deg2rad(2.0), trans_tol=0.03)
    np.testing.assert_allclose(T, robust_average_transform(good + bad))
    assert frac == pytest.approx(0.7)
    scattered = [_T(rng.normal(0, 0.8, 3), rng.normal(0, 0.5, 3)) for _ in range(10)]
    _, frac = consensus_average_transform(scattered, rot_tol=np.deg2rad(2.0), trans_tol=0.03)
    assert frac < 0.5


@pytest.mark.req("FR-RIG-025")
def test_edge_needs_three_co_observations():
    """A camera that co-observes the target with the others in only two frames gets no
    graph edge (two samples cannot show agreement): it starts as its own group."""
    obs, _gt = _obs_with_poses()
    keep = sorted(o.frame_id for o in obs if o.cam_id == 3 and o.T_c_o is not None)[:2]
    obs = [o for o in obs if o.cam_id != 3 or o.frame_id in keep]
    with pytest.warns(RuntimeWarning, match=r"camera\(s\) 3 co-observe"):
        groups, _ = init_camera_groups(obs, [0, 1, 2, 3])
    assert groups == [[0, 1, 2], [3]]


# --- findings 2 + 3: legacy hand-eye linking ----------------------------------------------

def _obs(c, f, o, T):
    return ObjectObs(cam_id=c, frame_id=f, object_id=o, point_rows=np.arange(4),
                     pts_2d=np.zeros((4, 2)), T_c_o=T)


@pytest.mark.req("FR-RIG-017")
@pytest.mark.parametrize("he_approach", [0, 1])
def test_link_groups_does_not_mix_targets(he_approach):
    """Two static targets A and B; camera 0 (group 0) and camera 1 (group 1) never see the
    same target in a frame, and in every third frame they swap targets. Motions must be
    formed per (target, target) pair, never across a swap."""
    rng = np.random.default_rng(3)
    T_W_A = _T([0, 0, 0], [0, 0, 2.0])
    T_W_B = _T([0.3, 2.0, 0], [0.8, 0.2, -1.5])
    X = _T([0.1, 2.9, 0.05], [0.05, 0.0, -0.10])          # true T_c1_c0
    rows = []
    for f in range(40):
        Tc0W = np.linalg.inv(_T(rng.normal(0, 0.35, 3), rng.normal(0, 0.3, 3)))
        Tc1W = X @ Tc0W

        def n(M):
            return _T(rng.normal(0, 0.002, 3), rng.normal(0, 0.002, 3)) @ M
        if f % 3 == 0:
            rows += [_obs(0, f, 1, n(Tc0W @ T_W_B)), _obs(1, f, 0, n(Tc1W @ T_W_A))]
        else:
            rows += [_obs(0, f, 0, n(Tc0W @ T_W_A)), _obs(1, f, 1, n(Tc1W @ T_W_B))]
    rep = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = link_groups([[0], [1]], {0: np.eye(4), 1: np.eye(4)}, rows,
                          he_approach=he_approach, report=rep)
    r, t = _err(X, out[1])
    assert rep[0]["linked"]
    assert r < 1.0 and t < 0.02, (r, t)


@pytest.mark.req("FR-RIG-017")
def test_link_groups_uses_every_group_member():
    """Group [1, 2]'s reference camera 1 sees the motion in 2 frames only; its mate camera 2
    sees all 40. Lifting camera 2's poses through its intra-group extrinsic links the group
    instead of leaving the identity placeholder."""
    rng = np.random.default_rng(5)
    T_W_A = _T([0, 0, 0], [0, 0, 2.0])
    X1 = _T([0.1, 2.9, 0.05], [0.05, 0.0, -0.10])         # T_c1_c0
    X21 = _T([0.0, 0.3, 0.0], [0.1, 0, 0])               # T_c2_c1
    rows = []
    for f in range(40):
        Tc0W = np.linalg.inv(_T(rng.normal(0, 0.35, 3), rng.normal(0, 0.3, 3)))
        rows.append(_obs(0, f, 0, Tc0W @ T_W_A))
        if f < 2:
            rows.append(_obs(1, f, 0, X1 @ Tc0W @ T_W_A))
        rows.append(_obs(2, f, 0, X21 @ X1 @ Tc0W @ T_W_A))
    extr = {0: np.eye(4), 1: np.eye(4), 2: X21}
    rep = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)       # no placeholder warning
        out = link_groups([[0], [1, 2]], extr, rows, report=rep)
    assert rep[0]["linked"] and rep[0]["common_frames"] == 40
    for c, Xt in ((1, X1), (2, X21 @ X1)):
        r, t = _err(Xt, out[c])
        assert r < 0.01 and t < 1e-4, (c, r, t)


# --- finding 5: merge uses the robust average ---------------------------------------------

@pytest.mark.req("FR-RIG-017")
def test_merge_objects_ignores_a_gross_inter_object_sample():
    obj0 = make_object({0: np.eye(4)})
    obj1 = make_object({1: np.eye(4)})
    obj1.object_id = 1
    T_o0_o1 = _T([0.2, -0.3, 0.5], [0.4, 0.1, -0.2])
    extr = {0: _T([0.1, 0.2, -0.05], [0.3, -0.1, 0.5]), 1: _T([0.0, 0.9, 0.1], [0.6, 0.2, -0.3])}
    rng = np.random.default_rng(1)
    obs = []
    n = len(obj0.pts_3d)
    for f in range(12):
        G = _T(rng.normal(0, 0.4, 3), [rng.uniform(-.3, .3), rng.uniform(-.3, .3), 2.0])
        G1 = G @ T_o0_o1
        if f == 4:                                       # one mis-resected view of object 1
            G1 = G1 @ _T([0.0, 1.5, 0.0], [0.3, 0.0, 0.0])
        obs.append(ObjectObs(cam_id=0, frame_id=f, object_id=0, point_rows=np.arange(n),
                             pts_2d=np.zeros((n, 2)), T_c_o=extr[0] @ G))
        obs.append(ObjectObs(cam_id=1, frame_id=f, object_id=1, point_rows=np.arange(n),
                             pts_2d=np.zeros((n, 2)), T_c_o=extr[1] @ G1))
    merged, _ = merge_objects([obj0, obj1], obs, extr)
    r, t = _err(T_o0_o1, merged[0].T_co_b[1])
    assert r < 1e-6 and t < 1e-9, (r, t)
