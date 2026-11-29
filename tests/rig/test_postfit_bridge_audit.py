"""Counterexample: seed graph is not the retained factor graph."""

import json
import cv2
import numpy as np
import pytest
from ds_msp.rig.pipeline import calibrate_scenario
from ds_msp.rig.types import ObjectObs
from ds_msp.rig.pipeline import Scenario
from ._synth import make_object
from .test_bridge_graph_audit import poses, T
from ds_msp.models.radtan import RadTanModel

pytestmark = pytest.mark.req("FR-RIG-037")


def fixture(control):
    P = poses() + poses() + poses()
    X = [
        np.eye(4),
        T([0.02, -0.14, 0.03], [0.22, 0.05, 0.03]),
        T([-0.07, 0.18, 0.06], [-0.20, 0.05, 0.025]),
    ]
    D = [
        np.eye(4),
        T([0.05, 0.10, 0.04], [0.12, 0.01, 0.06]),
        T([-0.10, 0.06, 0.10], [-0.14, 0.05, 0.045]),
    ]
    objs = [make_object({i: np.eye(4)}) for i in range(3)]
    for i, obj in enumerate(objs):
        obj.object_id = i
    cam = {i: RadTanModel(680, 680, 640, 480, -0.02, 0.005, 0, 0, 0) for i in range(3)}
    fs = [range(10), list(range(20)) + (list(range(30, 40)) if control else []), range(10, 50)]
    obs = []
    bad = set(range(10, 20))
    for c in range(3):
        for f in fs[c]:
            p = X[c] @ P[f] @ D[c]
            xyz = (p[:3, :3] @ objs[c].pts_3d.T).T + p[:3, 3]
            uv, valid = cam[c].project(xyz)
            rr = np.flatnonzero(valid)
            assert len(rr) == 16
            if c == 2 and f in bad:
                uv = uv + np.column_stack((0.30 * (-1.0) ** rr, 0.11 * (-1.0) ** (rr // 4)))
            obs.append(
                ObjectObs(cam_id=c, frame_id=f, object_id=c, point_rows=rr, pts_2d=uv[rr], T_c_o=p)
            )
    sc = Scenario(
        name="strict-bridge-prune",
        object=objs[0],
        object_obs=obs,
        cam_ids=[0, 1, 2],
        img_size={i: (1280, 960) for i in range(3)},
        gt={},
        mccalib={},
        mccalib_rms={},
    )
    return sc, objs, cam, X, bad


@pytest.mark.parametrize("control", [False, True])
def test_strict_seed_cannot_be_final_bridge_certificate(tmp_path, control):
    sc, objects, cam, X, bad = fixture(control)
    # Original capture has no same-target observation across cameras: each
    # camera sees exactly its own distinct board. Only temporal A-B and B-C
    # hand-eye edges are possible (never direct A-C).
    for c in sc.cam_ids:
        assert {o.object_id for o in sc.object_obs if o.cam_id == c} == {c}
    raw_frames = {c: {o.frame_id for o in sc.object_obs if o.cam_id == c} for c in sc.cam_ids}
    assert len(raw_frames[0] & raw_frames[1]) == 10 and not (raw_frames[0] & raw_frames[2])
    assert len(raw_frames[1] & raw_frames[2]) == (20 if control else 10)
    if not control:
        # Pre-existing files must not be overwritten and no new export may appear.
        sentinel = tmp_path / "calibrated_cameras_data.yml"
        sentinel.write_text("pre-existing")
        with pytest.raises(RuntimeError, match="strict retained-factor topology refused"):
            calibrate_scenario(
                sc,
                "radtan",
                fix_intrinsics=True,
                init_cameras=cam,
                objects=objects,
                structure_mode="off",
                bridge_graph="strict",
                reproj_gate_px=0.08,
                audit_gate="off",
                uncertainty_gate="off",
                save_dir=str(tmp_path),
            )
        assert sorted(tmp_path.iterdir()) == [sentinel] and sentinel.read_text() == "pre-existing"
        return
    result = calibrate_scenario(
        sc,
        "radtan",
        fix_intrinsics=True,
        init_cameras=cam,
        objects=objects,
        structure_mode="off",
        bridge_graph="strict",
        reproj_gate_px=0.08,
        audit_gate="off",
        uncertainty_gate="off",
        save_dir=str(tmp_path),
    )
    rig = result["rig"]
    rejection = {x["frame_id"] for x in rig.rejected if x["cam_id"] == 2}
    assert bad <= rejection
    if not control:
        assert rejection == bad
    observations = sc.object_obs

    def times(c):
        return {(o.object_id, o.frame_id) for o in observations if o.cam_id == c}

    assert len(times(0) & times(1)) == 10 and not (times(0) & times(2))
    overlap = len(times(1) & times(2))
    assert overlap >= 6 if control else overlap == 0
    assert any(
        q.get("stage") == "strict_bridge_v1" and q["linked"] and q["groups"] == [[1], [2]]
        for q in rig.solver_report["links"]
    )
    report = json.loads((tmp_path / "calibration_acceptance.json").read_text())
    assert not report["solver"]["unlinked_groups"]
    assert report["solver"]["bridge_graph"] == "strict"
    assert report["solver"]["strict_retained_topology"]["connected_to_reference"]
    assert report["solver"]["strict_retained_observability"]["status"] == "passed"
    merged = [q for q in rig.solver_report["links"] if q.get("stage") == "strict_target_remap_v1"]
    assert any(
        sorted(sum((v for v in q["merged_board_ids"].values()), [])) == [0, 1, 2]
        and len(q["merged_board_ids"]) == 1
        for q in merged
    )
    assert len(rig.objects) == 1 and next(iter(rig.objects.values())).board_ids == [0, 1, 2]
    storage = cv2.FileStorage(result["paths"]["cameras"], cv2.FILE_STORAGE_READ)
    pose = storage.getNode("camera_2").getNode("camera_pose_matrix").mat()
    storage.release()
    np.testing.assert_allclose(pose, np.linalg.inv(rig.T_c_g[2]), atol=1e-10)
    assert report["observability"]["gauge_ok"] is control
    assert report["observability"]["n_weak"] == (0 if control else 6)
    # Independent structural oracle: transform every C-only object pose by Δ^-1
    # and C extrinsic by right Δ; the recovered pixels remain exactly unchanged.
    D = T([0.08, -0.12, 0.09], [0.30, -0.04, 0.1])
    diffs = []
    for o in observations:
        if o.cam_id != 2:
            continue
        P = rig.object_poses[(o.object_id, o.frame_id)]
        Q = P if (o.object_id, o.frame_id) in times(1) else np.linalg.inv(D) @ P
        E = rig.T_c_g[2]
        pts = np.c_[rig.objects[o.object_id].pts_3d[o.point_rows], np.ones(len(o.point_rows))]
        z = (E @ P @ pts.T).T[:, :3]
        zz = (E @ D @ Q @ pts.T).T[:, :3]
        y, _ = cam[2].project(z)
        yy, _ = cam[2].project(zz)
        diffs.append(np.max(abs(y - yy)))
    assert max(diffs) > 10 if control else max(diffs) < 1e-9
    if control:
        np.testing.assert_allclose(rig.T_c_g[2], X[2], atol=0.02)
    print(
        "control",
        control,
        "rejected",
        sorted(rejection),
        "fit",
        report["solver"]["final_status"],
        "weak modes",
        report["observability"]["n_weak"],
        "retained BC",
        overlap,
        "C baseline",
        rig.T_c_g[2][:3, 3].tolist(),
        "max gauge reproj px",
        float(max(diffs)),
        "paths",
        list(result["paths"]),
    )


def test_existing_explicit_audit_refuse_does_not_export(tmp_path):
    sc, objects, cam, _, _ = fixture(False)
    with pytest.raises(RuntimeError, match="strict retained-factor topology refused"):
        calibrate_scenario(
            sc,
            "radtan",
            fix_intrinsics=True,
            init_cameras=cam,
            objects=objects,
            structure_mode="off",
            bridge_graph="strict",
            reproj_gate_px=0.08,
            audit_gate="refuse",
            uncertainty_gate="off",
            save_dir=str(tmp_path),
        )
    assert not list(tmp_path.iterdir())
