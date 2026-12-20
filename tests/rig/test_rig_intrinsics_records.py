"""Every rig run writes one ``intrinsics.json`` per calibrated camera (FR-CALIB-011)."""
import os
import warnings

import numpy as np
import pytest

from ds_msp.io.camera_file import list_cameras, load_calibration
from ds_msp.io.intrinsics_record import read_intrinsics_record
from ds_msp.io.mccalib import save_mccalib_detected_keypoints
from ds_msp.models.double_sphere import DoubleSphereModel
from ds_msp.rig.calib_param import calibrate_from_config

from ._synth import make_rig

pytestmark = pytest.mark.req("FR-CALIB-011")


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    root = tmp_path_factory.mktemp("records")
    obj, obs, img_size, _ext, _models = make_rig(
        n_cam=2, n_frame=12, noise_px=0.05, seed=5, multi_board=False,
        model_factory=lambda _c, _rng: DoubleSphereModel(500, 500, 640, 480, -0.1, 0.55))
    kp = root / "kp" / "detected_keypoints_data.yml"
    kp.parent.mkdir()
    save_mccalib_detected_keypoints(obs, obj, img_size, str(kp))
    cfg = root / "calib_param.yml"
    cfg.write_text(f'%YAML:1.0\nnumber_camera: 2\nnumber_board: 1\nnumber_x_square: 5\n'
                   f'number_y_square: 5\nsquare_size: 0.1\nkeypoints_path: "{kp}"\n'
                   f'camera_models: [ "ds", "ds" ]\ncam_prefix: "Cam_"\n'
                   f'verbose: "false"\nwebviewer: "false"\n')
    return root, cfg


def _run(cfg, out, **overrides):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calibrate_from_config(str(cfg), {"save_path": str(out) + os.sep, **overrides})


def test_a_rig_run_writes_one_record_per_camera(capture):
    root, cfg = capture
    res = _run(cfg, root / "a", charuco_detector="edge")
    rig = res["rig"]
    cams = list_cameras(root / "a" / "calibrated_cameras_data.yml")
    for c in sorted(rig.cameras):
        path = root / "a" / "intrinsics" / f"Cam_{c + 1:03d}.intrinsics.json"
        assert res["intrinsics_records"][f"intrinsics_camera_{c}"] == str(path)
        rec = read_intrinsics_record(path)
        assert rec.model == "ds" and (rec.width, rec.height) == tuple(rig.img_size[c])
        np.testing.assert_allclose(rec.to_model().params, rig.cameras[c].params)
        np.testing.assert_allclose(rec.to_model().params, cams[c].loaded.model.params,
                                   rtol=1e-9, atol=1e-9)
        assert rec.detector == {"charuco_detector": "edge", "legacy": True}
        assert rec.board["type"] == "charuco" and len(rec.board["boards"]) == 1
        assert rec.stats["n_frames"] >= 1 and rec.stats["n_corners"] > 0
        assert 0 <= rec.stats["median_px"] < 1.0
        assert rec.heldout is not None and rec.heldout["passed"] is None   # lens check only
        assert {"sigma_median_px", "sigma_median_widened_px",
                "sigma_p95_px"} <= set(rec.heldout["lens_check"])
        assert rec.status == "provisional"
        assert rec.provenance["images"] == []          # saved keypoints: no images to hash
        assert load_calibration(path).model.name == "ds"


def test_a_passed_crossvalidation_makes_the_record_validated(capture):
    root, cfg = capture
    res = _run(cfg, root / "b", crossval_gate="warn")
    cv = res["crossval"]
    for c in sorted(res["rig"].cameras):
        rec = read_intrinsics_record(root / "b" / "intrinsics" / f"Cam_{c + 1:03d}.intrinsics.json")
        row = cv["cameras"].get(str(c), {}) if cv.get("applicable") else {}
        expected = bool(row["ok"]) if row.get("applicable") else None
        assert rec.heldout["passed"] is expected
        assert rec.status == ("validated" if expected else "provisional")


def test_record_images_are_that_cameras_folder(tmp_path):
    """A camera's record lists its own readable photos, not other files in the folder."""
    import cv2

    from ds_msp.rig import calib_param
    for cam in (1, 2):
        d = tmp_path / f"Cam_{cam:03d}"
        d.mkdir()
        cv2.imwrite(str(d / "000001.png"), np.full((8, 8), cam, np.uint8))
        (d / "000002.png").write_bytes(b"not an image")
        (d / "notes.txt").write_text("x")
    cfg = tmp_path / "calib_param.yml"
    cfg.write_text(f"%YAML:1.0\nnumber_camera: 2\nroot_path: \"{tmp_path}\"\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conf = calib_param.load_config(str(cfg))
    assert calib_param._camera_images(conf, 1, []) == [str(tmp_path / "Cam_002" / "000001.png")]
