"""Per-camera starting lenses for a rig (FR-RIG-036): saved intrinsics.json, a camera of any
calibration file, or estimate; resolved into the MC-Calib camera file the solver reads."""
import json
import os
import warnings

import numpy as np
import pytest

from ds_msp.io.intrinsics_record import IntrinsicsRecord, sha256_file, write_intrinsics_record
from ds_msp.io.kalibr import save_kalibr
from ds_msp.io.mccalib import _load_cameras, load_camera, save_mccalib_detected_keypoints
from ds_msp.models.double_sphere import DoubleSphereModel
from ds_msp.models.kb import KannalaBrandtModel
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig import lens_sources as ls
from ds_msp.rig.calib_param import calibrate_from_config

from ._synth import make_rig

pytestmark = pytest.mark.req("FR-RIG-036")

STATS = {"mean_px": 0.3, "median_px": 0.25, "p95_px": 0.6, "rms_px": 0.35,
         "n_frames": 20, "n_corners": 600}
KB = KannalaBrandtModel(400.0, 401.0, 640.0, 480.0, 0.01, -0.002, 0.0003, -0.0001)
DS = DoubleSphereModel(500.0, 500.0, 640.0, 480.0, -0.1, 0.55)
RT = RadTanModel(800.0, 805.0, 320.0, 240.0, -0.05, 0.01, 0.001, -0.001, 0.0)


def _saved(tmp_path, model, size=(1280, 960), name="cam.intrinsics.json"):
    rec = IntrinsicsRecord.from_model(model, *size, stats=STATS)
    return str(write_intrinsics_record(rec, tmp_path / name))


def _kalibr(tmp_path, model, size, name="camchain.yaml"):
    path = tmp_path / name
    save_kalibr(model, str(path), *size)
    return str(path)


def test_mixed_assignments_read_back_right(tmp_path):
    saved = _saved(tmp_path, KB)
    chain = _kalibr(tmp_path, RT, (640, 480))
    out = tmp_path / "out"
    path = ls.resolve_lens_sources(
        [{"camera": 0, "kind": "saved", "path": saved},
         {"camera": 2, "kind": "file", "path": chain, "index": 0},
         {"camera": 1, "kind": "estimate"}],
        count=4, sizes={0: (1280, 960), 2: (640, 480)}, out_dir=out)
    assert path == out / ls.CAMERAS_FILE
    cams = _load_cameras(str(path))[0]
    assert sorted(cams) == [0, 2]                     # estimate cameras 1 and 3 are left out
    np.testing.assert_allclose(load_camera(str(path), 0).params, KB.params, rtol=1e-12)
    np.testing.assert_allclose(load_camera(str(path), 2).params, RT.params, rtol=1e-12)
    rec = json.loads((out / ls.SOURCES_FILE).read_text())
    assert rec["schema"] == ls.SOURCES_SCHEMA and rec["nb_camera"] == 4
    by_cam = {r["camera"]: r for r in rec["cameras"]}
    assert [by_cam[c]["kind"] for c in range(4)] == ["saved", "estimate", "file", "estimate"]
    assert by_cam[0]["sha256"] == sha256_file(saved) and by_cam[0]["model"] == "kb"
    assert by_cam[2]["sha256"] == sha256_file(chain) and by_cam[2]["index"] == 0
    assert "sha256" not in by_cam[1]


def test_file_index_picks_the_camera_in_file_order(tmp_path):
    out_a = tmp_path / "a"
    first = ls.resolve_lens_sources(
        [{"camera": 0, "kind": "saved", "path": _saved(tmp_path, KB)},
         {"camera": 1, "kind": "saved", "path": _saved(tmp_path, DS, name="ds.json")}],
        count=2, out_dir=out_a)
    path = ls.resolve_lens_sources(
        [{"camera": 0, "kind": "file", "path": str(first), "index": 1}], count=1,
        sizes=[(1280, 960)], out_dir=tmp_path / "b")
    np.testing.assert_allclose(load_camera(str(path), 0).params, DS.params, rtol=1e-12)
    with pytest.raises(ValueError, match="index 2 is out of range"):
        ls.resolve_lens_sources([{"camera": 0, "kind": "file", "path": str(first), "index": 2}],
                                count=1, out_dir=tmp_path / "c")


def test_image_size_mismatch_is_refused(tmp_path):
    saved = _saved(tmp_path, KB, size=(1280, 960))
    with pytest.raises(ValueError, match=r"camera 0: saved lens .* is for 1280x960 images, but "
                                         r"the camera images are 1600x1200"):
        ls.resolve_lens_sources([{"camera": 0, "kind": "saved", "path": saved}], count=1,
                                sizes={0: (1600, 1200)}, out_dir=tmp_path / "o")


@pytest.mark.parametrize("assignments,message", [
    ([{"camera": 0, "kind": "estimate"}, {"camera": 0, "kind": "estimate"}],
     "more than one lens assignment"),
    ([{"camera": 3, "kind": "estimate"}], "integer 0..1"),
    ([{"camera": True, "kind": "estimate"}], "integer 0..1"),
    ([{"camera": 0, "kind": "guess"}], "kind must be one of"),
    ([{"camera": 0, "kind": "saved"}], "needs a path"),
    ([{"camera": 0, "kind": "file", "path": "x", "index": -1}], "non-negative"),
    ([{"camera": 0, "kind": "saved", "path": "/no/such/file.json"}], "does not exist"),
])
def test_bad_assignments_are_refused(tmp_path, assignments, message):
    with pytest.raises(ValueError, match=message):
        ls.resolve_lens_sources(assignments, count=2, out_dir=tmp_path / "o")


def test_fix_intrinsic_with_an_estimate_camera_is_refused(tmp_path):
    saved = _saved(tmp_path, KB)
    one = [{"camera": 0, "kind": "saved", "path": saved}]
    with pytest.raises(ValueError, match=r"camera\(s\) 1 are set to estimate"):
        ls.check_fix_allowed(one, count=2, fix_intrinsic=True)
    with pytest.raises(ValueError, match="fix_intrinsic"):
        ls.resolve_lens_sources(one, count=2, out_dir=tmp_path / "o", fix_intrinsic=True)
    ls.check_fix_allowed(one, count=2, fix_intrinsic=False)
    ls.check_fix_allowed(one + [{"camera": 1, "kind": "saved", "path": saved}], count=2,
                         fix_intrinsic=True)


def test_an_unreadable_file_camera_is_refused_with_its_reason(tmp_path):
    bad = tmp_path / "bad.yml"
    bad.write_text("%YAML:1.0\nnb_camera: 1\ncamera_0:\n  img_width: 640\n")
    with pytest.raises(ValueError, match="cannot be read"):
        ls.resolve_lens_sources([{"camera": 0, "kind": "file", "path": str(bad)}], count=1,
                                out_dir=tmp_path / "o")


@pytest.mark.parametrize("text,message", [
    ("%YAML:1.0\nnb_camera: 1\ncamera_0:\n  img_width: 640\n", "no camera_matrix"),
    ("%YAML:1.0\nnb_camera: 1\ncamera_0: 5\n", "not a map"),
    ("%YAML:1.0\ncamera_0:\n  img_width: 640\n", "nb_camera"),
    ("%YAML:1.0\nnb_camera: 1\ncamera_0:\n  camera_matrix: !!opencv-matrix\n    rows: 2\n"
     "    cols: 2\n    dt: d\n    data: [ 1., 0., 0., 1. ]\n", "must be 3x3"),
    ("garbage: [\n", "not a readable OpenCV YAML file"),
])
def test_malformed_mccalib_camera_file_raises_value_error(tmp_path, text, message):
    path = tmp_path / "cams.yml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        _load_cameras(str(path))


def test_a_missing_camera_node_means_start_from_scratch(tmp_path):
    path = ls.resolve_lens_sources([{"camera": 1, "kind": "saved", "path": _saved(tmp_path, KB)}],
                                   count=3, out_dir=tmp_path / "o")
    assert sorted(_load_cameras(str(path))[0]) == [1]
    with pytest.raises(KeyError):
        load_camera(str(path), 0)


def test_nb_camera_must_cover_every_written_index(tmp_path):
    from types import SimpleNamespace

    from ds_msp.io.mccalib import save_mccalib_cameras
    rig = SimpleNamespace(cameras={2: KB}, img_size={2: (1280, 960)}, T_c_g={2: np.eye(4)})
    with pytest.raises(ValueError, match="nb_camera"):
        save_mccalib_cameras(rig, str(tmp_path / "c.yml"), nb_camera=2)


def _synthetic_capture(tmp_path):
    obj, obs, img_size, _ext, models = make_rig(
        n_cam=2, n_frame=12, noise_px=0.05, seed=5, multi_board=False,
        model_factory=lambda _c, _rng: DoubleSphereModel(500, 500, 640, 480, -0.1, 0.55))
    kp = tmp_path / "kp" / "detected_keypoints_data.yml"
    kp.parent.mkdir()
    save_mccalib_detected_keypoints(obs, obj, img_size, str(kp))
    return kp, img_size, models


def _run_rig(tmp_path, kp, cam_params, fix):
    cfg = tmp_path / "calib_param.yml"
    cfg.write_text(f'%YAML:1.0\nnumber_camera: 2\nnumber_board: 1\nnumber_x_square: 5\n'
                   f'number_y_square: 5\nsquare_size: 0.1\nkeypoints_path: "{kp}"\n'
                   f'camera_models: [ "ds", "ds" ]\ncam_params_path: "{cam_params}"\n'
                   f'fix_intrinsic: "{str(fix).lower()}"\n'
                   f'verbose: "false"\nwebviewer: "false"\n')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calibrate_from_config(str(cfg), {"save_path": str(tmp_path / "out") + os.sep})


def test_rig_holds_saved_lenses_fixed(tmp_path):
    kp, img_size, models = _synthetic_capture(tmp_path)
    cam_params = ls.resolve_lens_sources(
        [{"camera": c, "kind": "saved", "path": _saved(tmp_path, models[c], size=img_size[c],
                                                         name=f"c{c}.json")} for c in (0, 1)],
        count=2, sizes=img_size, out_dir=tmp_path / "lenses", fix_intrinsic=True)
    res = _run_rig(tmp_path, kp, cam_params, fix=True)
    for c in (0, 1):
        np.testing.assert_allclose(res["rig"].cameras[c].params, models[c].params, rtol=1e-12)
    assert res["metrics"]["max_rms_px"] < 0.2


def test_rig_runs_from_a_saved_lens_and_an_estimated_one(tmp_path, monkeypatch):
    """Camera 0 starts from its true lens saved as intrinsics.json, camera 1 is estimated: the
    solver receives camera 0's saved lens as its starting point and none for camera 1, and the
    run fits. (On a planar target DS focal length and xi trade off along a gauge direction, so
    the refined parameters themselves are not compared.)"""
    from ds_msp.rig import calib_param
    kp, img_size, models = _synthetic_capture(tmp_path)
    saved = _saved(tmp_path, models[0], size=img_size[0])
    cam_params = ls.resolve_lens_sources(
        [{"camera": 0, "kind": "saved", "path": saved}, {"camera": 1, "kind": "estimate"}],
        count=2, sizes=img_size, out_dir=tmp_path / "lenses")
    seen = {}
    real = calib_param.calibrate_scenario

    def _spy(scn, spec, **kw):
        seen.update(kw)
        return real(scn, spec, **kw)

    monkeypatch.setattr(calib_param, "calibrate_scenario", _spy)
    res = _run_rig(tmp_path, kp, cam_params, fix=False)
    assert sorted(seen["init_cameras"]) == [0]
    np.testing.assert_allclose(seen["init_cameras"][0].params, models[0].params, rtol=1e-12)
    assert sorted(res["rig"].cameras) == [0, 1]
    assert res["metrics"]["max_rms_px"] < 0.2


@pytest.mark.req("FR-RIG-045")
def test_a_lens_source_can_be_held_but_not_an_estimate(tmp_path):
    saved = _saved(tmp_path, KB)
    entries = [{"camera": 0, "kind": "saved", "path": saved, "hold": True},
               {"camera": 1, "kind": "estimate"},
               {"camera": 2, "kind": "saved", "path": saved}]
    norm = ls.normalize_assignments(entries, count=3)
    assert norm[0]["hold"] is True and "hold" not in norm[1] and "hold" not in norm[2]
    assert ls.held_cameras(entries, count=3) == [0]
    assert ls.fix_per_camera(entries, count=3) == [1, 0, 0]
    assert ls.fix_per_camera(entries[1:], count=3) == []
    with pytest.raises(ValueError, match="an estimated lens cannot be held"):
        ls.normalize_assignments([{"camera": 0, "kind": "estimate", "hold": True}], count=1)
    with pytest.raises(ValueError, match="hold must be true or false"):
        ls.normalize_assignments([{"camera": 0, "kind": "saved", "path": saved, "hold": "y"}],
                                 count=1)
    # holding some lenses is allowed with estimated cameras; fix_intrinsic (all) is not
    ls.check_fix_allowed(entries, count=3, fix_intrinsic=False)
    with pytest.raises(ValueError, match="fix_intrinsic"):
        ls.check_fix_allowed(entries, count=3, fix_intrinsic=True)
    out = tmp_path / "o"
    ls.resolve_lens_sources(entries, count=3, out_dir=out)
    rows = {r["camera"]: r for r in json.loads((out / ls.SOURCES_FILE).read_text())["cameras"]}
    assert rows[0]["hold"] is True and "hold" not in rows[2]


@pytest.mark.req("FR-RIG-045")
def test_rig_holds_one_saved_lens_and_refines_the_other_from_a_config(tmp_path):
    """fix_intrinsic_per_camera from a config: the held camera keeps its saved lens exactly,
    the other starts from its saved lens and is refined."""
    kp, img_size, models = _synthetic_capture(tmp_path)
    off = DoubleSphereModel.from_params(models[1].params * np.r_[1.01, 1.01, 1, 1, 1, 1])
    entries = [{"camera": 0, "kind": "saved", "hold": True,
                "path": _saved(tmp_path, models[0], size=img_size[0], name="c0.json")},
               {"camera": 1, "kind": "saved",
                "path": _saved(tmp_path, off, size=img_size[1], name="c1.json")}]
    cam_params = ls.resolve_lens_sources(entries, count=2, sizes=img_size,
                                         out_dir=tmp_path / "lenses")
    cfg = tmp_path / "calib_param.yml"
    per = ",".join(map(str, ls.fix_per_camera(entries, count=2)))
    cfg.write_text(f'%YAML:1.0\nnumber_camera: 2\nnumber_board: 1\nnumber_x_square: 5\n'
                   f'number_y_square: 5\nsquare_size: 0.1\nkeypoints_path: "{kp}"\n'
                   f'camera_models: [ "ds", "ds" ]\ncam_params_path: "{cam_params}"\n'
                   f'fix_intrinsic: "false"\nfix_intrinsic_per_camera: [ {per} ]\n'
                   f'verbose: "false"\nwebviewer: "false"\n')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = calibrate_from_config(str(cfg), {"save_path": str(tmp_path / "out") + os.sep})
    np.testing.assert_allclose(res["rig"].cameras[0].params, models[0].params, rtol=1e-12)
    assert not np.allclose(res["rig"].cameras[1].params, off.params, rtol=1e-6)   # refined
    assert res["acceptance"]["fixed_intrinsics"] == [0]
    assert res["metrics"]["max_rms_px"] < 0.2
