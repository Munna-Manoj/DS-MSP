"""A rig calibration writes the same per-camera ``lensinfo`` export as ``ds-msp-calibrate``, and
converting a camera back to its own model from it reproduces the rig's calibrated lens."""
import pytest
import numpy as np

from ds_msp.adapt import convert_from_lensinfo
from ds_msp.io.lensinfo import read_lensinfo
from ds_msp.io.mccalib import CameraGT, Scenario
from ds_msp.models.double_sphere import DoubleSphereModel
from ds_msp.rig.pipeline import calibrate_scenario

from ._synth import make_rig

pytestmark = pytest.mark.req("FR-IO-006")

W, H = 1280, 960


def test_rig_writes_lensinfo_per_camera(tmp_path):
    def fac(cam_id, rng):
        f = 520.0 * rng.uniform(0.98, 1.02)
        return DoubleSphereModel(f, f, W / 2, H / 2, -0.1, 0.6)
    obj, obs, img, gt_ext, gtm = make_rig(n_cam=2, n_frame=12, noise_px=0.2, seed=1,
                                          w=W, h=H, model_factory=fac)
    gt = {c: CameraGT(K=gtm[c].K, dist=None, pose=gt_ext[c]) for c in range(2)}
    mc = {c: CameraGT(K=gtm[c].K, dist=None, pose=np.linalg.inv(gt_ext[c])) for c in range(2)}
    scn = Scenario(name="lensinfo", object=obj, object_obs=obs, cam_ids=sorted(img),
                   img_size=img, gt=gt, mccalib=mc, mccalib_rms={})
    res = calibrate_scenario(scn, {0: "ds", 1: "ds"}, save_dir=str(tmp_path))
    for cam in (0, 1):
        dsl = tmp_path / "lensinfo" / f"Cam_{cam:03d}.dsl"
        assert dsl.exists() and dsl.stat().st_size <= 1024
        assert (tmp_path / "lensinfo" / f"Cam_{cam:03d}.png").exists()
        info = read_lensinfo(dsl)
        assert info.model == "ds" and (info.width, info.height) == tuple(img[cam])
        assert 0.15 < info.robust_scale < 0.25  # rig corner noise is 0.2 px
        # round trip: the camera's own model, re-derived from the export, matches the rig's lens
        again, report = convert_from_lensinfo(info, "ds")
        calibrated = res["rig"].cameras[cam]
        u, v = np.meshgrid(np.linspace(0.2 * W, 0.8 * W, 9), np.linspace(0.2 * H, 0.8 * H, 7))
        rays, ok = calibrated.unproject(np.c_[u.ravel(), v.ravel()])
        d = again.project(rays[ok])[0] - calibrated.project(rays[ok])[0]
        assert np.max(np.linalg.norm(d, axis=1)) < 0.5, report
    assert "lensinfo_cam0" in res["paths"]


def test_rig_lensinfo_can_be_disabled(tmp_path):
    def fac(cam_id, rng):
        return DoubleSphereModel(520.0, 520.0, W / 2, H / 2, -0.1, 0.6)
    obj, obs, img, gt_ext, gtm = make_rig(n_cam=2, n_frame=6, noise_px=0.2, seed=2,
                                          w=W, h=H, model_factory=fac)
    gt = {c: CameraGT(K=gtm[c].K, dist=None, pose=gt_ext[c]) for c in range(2)}
    scn = Scenario(name="off", object=obj, object_obs=obs, cam_ids=sorted(img),
                   img_size=img, gt=gt, mccalib=gt, mccalib_rms={})
    calibrate_scenario(scn, {0: "ds", 1: "ds"}, save_dir=str(tmp_path), write_lensinfo=False)
    assert not (tmp_path / "lensinfo").exists()
