import numpy as np
import pytest

from ds_msp.rig.handeye import link_groups
from ds_msp.rig.calibrate import calibrate_rig
from ds_msp.rig.pipeline import make_fixed_intrinsic_front_end, solver_acceptance

from .test_bridge_graph_audit import T, poses, row
from ._synth import make_non_overlapping_rig

pytestmark = pytest.mark.req("FR-RIG-037")


def test_recovers_transitive_bridge_through_nonreference_camera():
    P = poses()
    X1 = T([0.17, -0.22, 0.11], [0.22, 0.13, 0.31])
    X2 = T([-0.21, 0.18, 0.34], [-0.27, 0.19, 0.41])
    N = T([0.02, -0.13, 0.032], [0.22, -0.24, 0.029])
    es = {0: np.eye(4), 1: np.eye(4), 3: N, 2: np.eye(4)}
    rows = (
        [row(0, i, 0, P[i]) for i in range(10)]
        + [row(1, i, 1, X1 @ P[i]) for i in range(10)]
        + [row(3, i, 1, N @ X1 @ P[i]) for i in range(10, 20)]
        + [row(2, i, 2, X2 @ P[i]) for i in range(10, 20)]
    )
    report = []
    got = link_groups([[0], [1, 3], [2]], es, rows, bridge_graph="strict", report=report)
    np.testing.assert_allclose(got[1], X1, atol=1e-12)
    np.testing.assert_allclose(got[2], X2, atol=1e-12)
    np.testing.assert_allclose(got[3], N @ X1, atol=1e-12)
    accepted = [a for a in report if a["linked"]]
    assert len(accepted) == 2 and any(not q["linked"] for q in report)
    assert all(
        set(p["fit_frames"]).isdisjoint(p["validation_frames"])
        for a in accepted
        for p in a["pairs"]
    )


def test_single_axis_rotation_rejected_with_specific_information_reason():
    P = [T([0, 0, a], [0, 0, 1.9]) for a in np.linspace(-0.8, 0.8, 18)]
    X = T([0.1, -0.2, 0.32], [0.24, 0.15, 0.32])
    report = []
    with pytest.raises(ValueError, match="insufficient_excitation"):
        link_groups(
            [[0], [1]],
            {0: np.eye(4), 1: np.eye(4)},
            [
                row(c, i, c, x)
                for c, v in enumerate((P, [X @ p for p in P]))
                for i, x in enumerate(v)
            ],
            bridge_graph="strict",
            report=report,
        )
    assert report[0]["pairs"][0]["translation_min_singular_per_motion"] < 1e-12


def test_concurrent_target_rows_are_order_independent():
    P = poses()
    X = T([0.12, -0.15, 0.23], [0.24, 0.15, 0.32])
    D = T([0.15, 0.18, -0.22], [0.12, 0.34, 0.17])
    rows = (
        [row(0, i, 0, p) for i, p in enumerate(P)]
        + [row(0, i, 1, P[i] @ D) for i in range(0, len(P), 2)]
        + [row(1, i, 2, X @ p) for i, p in enumerate(P)]
    )
    results = []
    for obs in (rows, rows[::-1]):
        ledger = []
        v = link_groups(
            [[0], [1]], {0: np.eye(4), 1: np.eye(4)}, obs, bridge_graph="strict", report=ledger
        )
        np.testing.assert_allclose(v[1], X, atol=1e-12)
        results.append(ledger)
    assert results[0] == results[1]


def test_distinct_target_holdout_with_motion_discontinuity_rejected():
    P = poses()
    X = T([0.14, -0.13, 0.22], [0.37, 0.25, 0.42])
    Q = [X @ p for p in P]
    Q[2] = Q[2] @ T([0.11, 0.24, 0.1], [0.31, 0.21, 0.05])
    with pytest.raises(ValueError, match="inconsistent_target_motion"):
        link_groups(
            [[0], [1]],
            {0: np.eye(4), 1: np.eye(4)},
            [row(c, i, c, x) for c, v in enumerate((P, Q)) for i, x in enumerate(v)],
            bridge_graph="strict",
        )


def test_existing_healthy_nonoverlap_topology_remains_calibratable():
    objects, obs, img, ext, cams = make_non_overlapping_rig(n_frame=40, seed=3)
    rig = calibrate_rig(
        objects[0],
        obs,
        img,
        fix_intrinsics=True,
        front_end=make_fixed_intrinsic_front_end(cams),
        objects=objects,
        refine_structure=True,
        bridge_graph="strict",
    )
    assert (
        rig.solver_report["bridge_graph"] == "strict"
        and not solver_acceptance(rig)["unlinked_groups"]
    )
    assert len(rig.objects) == 1
    np.testing.assert_allclose(rig.T_c_g[1], ext[1], atol=0.025)


def test_no_overlap_is_distinguished_from_ambiguous_target_pair():
    P = poses()
    X = T([0.13, -0.15, 0.34], [0.34, 0.15, 0.45])
    a = [row(0, i, 0, p) for i, p in enumerate(P[:10])]
    b = [row(1, i, 1, X @ P[i]) for i in range(10, 20)]
    groups = [[0], [1]]
    ids = {0: np.eye(4), 1: np.eye(4)}
    with pytest.raises(ValueError, match="no_shared_frames"):
        link_groups(groups, ids, a + b, bridge_graph="strict")
    q = T([-0.12, 0.34, 0.28], [-0.31, 0.18, 0.29])
    b1 = [row(1, i, 1, X @ p) for i, p in enumerate(P[:10])]
    b2 = [row(1, i, 2, q @ p) for i, p in enumerate(P[:10])]
    with pytest.raises(ValueError, match="ambiguous_target_pair_transforms"):
        link_groups(groups, ids, a + b1 + b2, bridge_graph="strict")


def test_shared_target_can_bridge_without_rotation_excitation():
    P = [T([0, 0, 0], [0.03 * i, 0, 1.9]) for i in range(12)]
    X = T([0.1, -0.2, 0.32], [0.24, 0.15, 0.32])
    report = []
    got = link_groups(
        [[0], [1]],
        {0: np.eye(4), 1: np.eye(4)},
        [row(c, i, 0, p) for c, ps in enumerate((P, [X @ p for p in P])) for i, p in enumerate(ps)],
        bridge_graph="strict",
        report=report,
    )
    np.testing.assert_allclose(got[1], X, atol=1e-12)
    assert report[0]["pairs"][0]["method"] == "same_target"


def test_strict_bridge_preserves_independently_moving_board_end_to_end():
    from ds_msp.data.observations import ObjectObs
    from ._synth import make_object

    def build():
        objects, obs, img, ext, cams = make_non_overlapping_rig(n_frame=40, seed=3)
        extra = make_object({2: np.eye(4)})
        extra.object_id = 2
        # Independent board motion while it remains visible to camera 0.
        # Place its rows first so legacy pose overwrite uses the true bridge,
        # then diagnose the separate downstream merge failure.
        extra_rows = []
        for i in range(40):
            P = T(
                [0.29 * np.sin(i * 0.91), 0.22 * np.cos(i * 0.65), 0.15 * np.sin(i * 0.8)],
                [
                    0.21 + 0.13 * np.sin(i * 0.53),
                    -0.21 + 0.16 * np.cos(i * 0.66),
                    2.2 + 0.14 * np.sin(i * 0.5),
                ],
            )
            uv, valid = cams[0].project((P[:3, :3] @ extra.pts_3d.T).T + P[:3, 3])
            ii = np.flatnonzero(
                valid
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < img[0][0])
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < img[0][1])
            )
            assert len(ii) >= 8
            extra_rows.append(
                ObjectObs(cam_id=0, frame_id=i, object_id=2, point_rows=ii, pts_2d=uv[ii], T_c_o=P)
            )
        objects.append(extra)
        return objects, extra_rows + obs, img, ext, cams

    objects, obs, img, X, cams = build()
    prefix = obs[:40]
    rig = calibrate_rig(
        objects[0],
        obs,
        img,
        fix_intrinsics=True,
        front_end=make_fixed_intrinsic_front_end(cams),
        objects=objects,
        bridge_graph="strict",
    )
    assert sorted(tuple(o.board_ids) for o in rig.objects.values()) == [(0, 1), (2,)]
    assert all(rig.objects[o.object_id].board_ids == [2] for o in prefix)
    np.testing.assert_allclose(rig.T_c_g[1], X[1], atol=0.02)
    records = rig.solver_report["links"]
    assert any(q.get("stage") == "strict_target_remap_v1" for q in records)
    assert any(
        q.get("target_pair") == [1, 2]
        and q["reason"] == "independently_moving_or_inconsistent_target"
        for q in records
    )

    # Legacy fuses the independently moving board into the rigid target; the re-derived
    # camera graph then sees per-frame camera-pair poses that disagree and warns, naming the
    # cameras and the independently moving target (strict mode above is the fix).
    objects, obs, img, X, cams = build()
    with pytest.warns(RuntimeWarning, match=r"camera\(s\) 0, 1 share frames"):
        calibrate_rig(
            objects[0],
            obs,
            img,
            fix_intrinsics=True,
            front_end=make_fixed_intrinsic_front_end(cams),
            objects=objects,
        )
