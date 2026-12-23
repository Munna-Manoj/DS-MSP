"""End-to-end MC-Calib-style runner: per-camera models, both optimize modes, exact output.

Builds a synthetic Scenario (so the test is self-contained, no external dataset) and exercises
``rig.pipeline.calibrate_scenario`` the way ``scripts/calibrate_rig.py`` does on real data.
"""

import cv2
import numpy as np
import pytest

from ds_msp.io.mccalib import CameraGT, Scenario
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig.accuracy import accuracy_profile_from_dict
from ds_msp.rig.pipeline import calibrate_scenario, random_model_assignment

from ._synth import make_rig

W, H = 1280, 960


def _accuracy_profile():
    return accuracy_profile_from_dict({
        "schema": "ds-msp-rig-accuracy-profile", "schema_version": 1,
        "name": "synthetic-metric-roi", "length_unit": "m",
        "roi": {"frame": "pair_source_camera", "points": [[0, 0, 2], [0, 0, 10]]},
        "required_pairs": [], "limits": {"task_space_p95_max": 1.0},
    })


def _scenario(seed=0, n_cam=3):
    def fac(cam_id, rng):
        fx = 800.0 * rng.uniform(0.98, 1.02)
        return RadTanModel(fx, fx, W / 2, H / 2, -0.05, 0.01, 0.0, 0.0, 0.0)
    obj, obs, img, gt_ext, gtm = make_rig(n_cam=n_cam, n_frame=45, noise_px=0.3, seed=seed,
                                          w=W, h=H, model_factory=fac)
    # Blender GT stores world->camera; MC-Calib calibrated output stores camera->world.
    gt = {c: CameraGT(K=gtm[c].K, dist=None, pose=gt_ext[c])
          for c in range(n_cam)}
    mc = {c: CameraGT(K=gtm[c].K, dist=None, pose=np.linalg.inv(gt_ext[c]))
          for c in range(n_cam)}
    return Scenario(name="synth", object=obj, object_obs=obs, cam_ids=sorted(img),
                    img_size=img, gt=gt, mccalib=mc, mccalib_rms={}), gtm


@pytest.mark.req("FR-RIG-024")
def test_calibrate_scenario_smoke(tmp_path):
    """Fast PR-time smoke test: ``calibrate_scenario`` runs end-to-end on a minimal
    2-camera / few-frame rig and writes the MC-Calib output set. The full-size accuracy
    guarantees are validated by the ``slow`` tests in this module (nightly). Kept fast
    (see ``conftest._FAST_OVERRIDE``) so the rig product pipeline has PR-time coverage."""
    def fac(cam_id, rng):
        fx = 800.0 * rng.uniform(0.98, 1.02)
        return RadTanModel(fx, fx, W / 2, H / 2, -0.05, 0.01, 0.0, 0.0, 0.0)
    obj, obs, img, gt_ext, gtm = make_rig(n_cam=2, n_frame=6, noise_px=0.2, seed=0,
                                          w=W, h=H, model_factory=fac)
    gt = {c: CameraGT(K=gtm[c].K, dist=None, pose=gt_ext[c]) for c in range(2)}
    mc = {c: CameraGT(K=gtm[c].K, dist=None, pose=np.linalg.inv(gt_ext[c])) for c in range(2)}
    scn = Scenario(name="smoke", object=obj, object_obs=obs, cam_ids=sorted(img),
                   img_size=img, gt=gt, mccalib=mc, mccalib_rms={})
    res = calibrate_scenario(scn, {0: "radtan", 1: "ucm"}, save_dir=str(tmp_path),
                             accuracy_profile=_accuracy_profile())
    assert res["models"] == {0: "radtan", 1: "ucm"}
    assert len(res["rig"].cameras) == 2
    # sub-pixel reprojection on the tiny fixture (loose bound; tight accuracy is nightly)
    assert res["metrics"]["max_rms_px"] < 2.0
    accuracy = res["metrics"]["accuracy"]
    assert accuracy["schema_version"] == 1
    assert accuracy["ground_truth"]["summary"]["n_pairs"] == 1
    assert accuracy["ground_truth"]["summary"]["task_space"]["status"] == "EVALUATED"
    assert "worst_baseline_pct_vs_gt" in res["metrics"]["compatibility"]["deprecated_fields"]
    for fn in ("calibrated_cameras_data.yml", "calibrated_objects_data.yml"):
        assert (tmp_path / fn).exists()


def test_calibrate_scenario_per_camera_writes_mccalib_output(tmp_path):
    scn, _ = _scenario()
    spec = {0: "radtan", 1: "double_sphere", 2: "ucm"}
    res = calibrate_scenario(scn, spec, save_dir=str(tmp_path))
    assert res["models"] == {0: "radtan", 1: "ds", 2: "ucm"}
    # within 1% of GT baselines
    assert res["metrics"]["worst_baseline_pct_vs_gt"] < 1.0
    # the full MC-Calib output set exists and parses
    for fn in ("calibrated_cameras_data.yml", "calibrated_objects_data.yml",
               "calibrated_objects_pose_data.yml", "reprojection_error_data.yml"):
        assert (tmp_path / fn).exists()
    fs = cv2.FileStorage(str(tmp_path / "reprojection_error_data.yml"), cv2.FILE_STORAGE_READ)
    assert int(fs.getNode("nb_camera_group").real()) == 1
    fs.release()


def test_fix_intrinsics_extrinsics_only(tmp_path):
    scn, gtm = _scenario(seed=1)
    init = {c: gtm[c] for c in scn.cam_ids}                 # known intrinsics held fixed
    res = calibrate_scenario(scn, "radtan", fix_intrinsics=True, init_cameras=init,
                             save_dir=str(tmp_path))
    # intrinsics unchanged; legacy baseline-length diagnostic remains within 1%
    for c in scn.cam_ids:
        assert np.allclose(res["rig"].cameras[c].K, gtm[c].K, atol=1e-9)
    assert res["metrics"]["worst_baseline_pct_vs_gt"] < 1.0
    # naming every camera is the same solve, bit for bit (FR-RIG-045)
    scn2, _ = _scenario(seed=1)
    named = calibrate_scenario(scn2, "radtan", fix_intrinsics=set(scn2.cam_ids),
                               init_cameras=init, save_dir=str(tmp_path / "named"))
    for c in scn.cam_ids:
        np.testing.assert_array_equal(named["rig"].cameras[c].params, res["rig"].cameras[c].params)
        np.testing.assert_array_equal(named["rig"].T_c_g[c], res["rig"].T_c_g[c])
    assert "fixed_intrinsics" not in named["acceptance"]


@pytest.mark.req("FR-RIG-045")
def test_fix_some_intrinsics_estimates_the_rest(tmp_path):
    scn, gtm = _scenario(seed=1)
    res = calibrate_scenario(scn, "radtan", fix_intrinsics=[1], init_cameras={1: gtm[1]},
                             save_dir=str(tmp_path))
    np.testing.assert_array_equal(res["rig"].cameras[1].params, gtm[1].params)
    from ds_msp.rig.pipeline import intrinsics_error
    err = intrinsics_error(res["rig"], {c: scn.gt[c].K for c in scn.gt})
    assert max(err[c]["focal_pct"] for c in (0, 2)) < 1.0, err
    assert res["metrics"]["worst_baseline_pct_vs_gt"] < 1.0
    import json
    acc = json.loads((tmp_path / "calibration_acceptance.json").read_text())
    assert acc["fixed_intrinsics"] == [1]


def test_random_assignment_runs_within_1pct(tmp_path):
    scn, _ = _scenario(seed=2)
    spec = random_model_assignment(scn.cam_ids, kind="pinhole", seed=3)
    res = calibrate_scenario(scn, spec, save_dir=str(tmp_path))
    assert res["metrics"]["worst_baseline_pct_vs_gt"] < 1.0


def test_intrinsics_and_legacy_baseline_diagnostic_within_1pct():
    """Focal and baseline-length diagnostics remain compatible with the historical output.

    Baseline length is not full extrinsic accuracy; FR-RIG-024 tests the full metric suite.
    """
    from ds_msp.rig.pipeline import baseline_error_per_camera, intrinsics_error
    scn, _ = _scenario(seed=4)
    spec = random_model_assignment(scn.cam_ids, kind="pinhole", seed=5)
    res = calibrate_scenario(scn, spec)
    rig = res["rig"]
    ie = intrinsics_error(rig, {c: scn.gt[c].K for c in scn.gt})
    base = baseline_error_per_camera(rig, scn)
    assert max(v["focal_pct"] for v in ie.values()) < 1.0, ie
    assert max(v for v in base.values()) < 1.0, base


def test_intermediate_refinement_stages_run():
    """The per-object (fix_extrinsics) and per-camera-group stages run with analytic
    Jacobians and keep the fit consistent (reprojection stays sub-pixel)."""
    from ds_msp.rig import bundle
    scn, _ = _scenario(seed=6)
    res = calibrate_scenario(scn, "radtan")
    rig = res["rig"]
    # per-object stage: object poses only, cameras+intrinsics fixed
    r1 = bundle.refine(rig, scn.object_obs, fix_intrinsics=True, fix_extrinsics=True, max_iter=10)
    # per-group stage on the (single) group
    r2 = bundle.refine_groups(r1, scn.object_obs, [sorted(rig.cameras)], max_iter=10)
    assert max(bundle.reprojection_rms(r2, scn.object_obs).values()) < 1.0
