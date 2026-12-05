import json

import numpy as np
import pytest

from ds_msp.cli import run as run_root_cli
from ds_msp.data.observations import RigState
from ds_msp.io.kalibr import save_kalibr
from ds_msp.io.mccalib import save_mccalib_cameras
from ds_msp.isaac_sim.artifacts import load_calibration, model_from_params
from ds_msp.isaac_sim.cli import run as run_lut_cli
from ds_msp.models.registry import _BY_NAME


def test_named_and_ordered_parameter_construction():
    cls = _BY_NAME["ds"]
    ordered = model_from_params("ds", [700, 701, 640, 360, 0.1, 0.6])
    named = model_from_params(
        "double_sphere",
        ["alpha=0.6", "cy=360", "fx=700", "xi=0.1", "cx=640", "fy=701"],
    )
    assert isinstance(named, cls)
    assert np.array_equal(named.params, ordered.params)


@pytest.mark.parametrize("name", sorted(_BY_NAME))
def test_kalibr_artifacts_load_for_every_registered_model(name, tmp_path):
    model = _BY_NAME[name].sample()
    if name == "radtan":
        model.k3 = 0.0  # Kalibr's native RadTan dialect has no k3 field.
    path = tmp_path / f"{name}.yaml"
    save_kalibr(model, str(path), 640, 480)
    loaded = load_calibration(path)
    assert type(loaded.model) is type(model)
    assert np.allclose(loaded.model.params, model.params)
    assert loaded.resolution == (640, 480)


@pytest.mark.parametrize("name", sorted(_BY_NAME))
def test_mccalib_artifacts_load_for_every_registered_model(name, tmp_path):
    model = _BY_NAME[name].sample()
    rig = RigState(
        cameras={0: model}, T_c_g={0: np.eye(4)}, ref_cam_id=0,
        object_poses={}, objects={}, img_size={0: (800, 600)},
    )
    path = tmp_path / f"{name}.yml"
    save_mccalib_cameras(rig, str(path))
    loaded = load_calibration(path, camera="camera_0")
    assert type(loaded.model) is type(model)
    assert np.allclose(loaded.model.params, model.params, atol=1e-6)
    assert loaded.resolution == (800, 600)


def test_generic_model_json_loads_and_resolution_can_be_overridden(tmp_path):
    model = _BY_NAME["eucm"].sample()
    path = tmp_path / "camera.json"
    path.write_text(json.dumps({**model.to_dict(), "resolution": [100, 80]}))
    loaded = load_calibration(path, resolution=(640, 480))
    assert loaded.model.name == "eucm"
    assert loaded.resolution == (640, 480)


def test_dedicated_and_unified_cli_forms_generate_a_bundle(tmp_path):
    args = [
        "--model", "ds", "--resolution", "640", "480", "--params",
        "fx=300", "fy=301", "cx=320", "cy=240", "xi=0.1", "alpha=0.6",
        "--texture-size", "32", "24", "--output-dir", str(tmp_path / "dedicated"),
    ]
    assert run_lut_cli(args) == 0
    assert len(list((tmp_path / "dedicated").glob("*_isaac_lut.json"))) == 1

    root_args = [
        "--lut", *("--param" if item == "--params" else item for item in args[:-2]),
        "--output-dir", str(tmp_path / "root"),
    ]
    assert run_root_cli(root_args) == 0
    assert len(list((tmp_path / "root").glob("*_camera.usda"))) == 1


def test_cli_path_alias_loads_calibration_artifact(tmp_path):
    path = tmp_path / "camera.json"
    path.write_text(json.dumps({
        "model": "ucm", "resolution": [640, 480],
        "params": [300, 301, 320, 240, 0.6],
    }))
    output = tmp_path / "lut"
    assert run_lut_cli([
        "--path", str(path), "--texture-size", "24", "16", "--output-dir", str(output)
    ]) == 0
    assert next(output.glob("*_isaac_lut.json")).is_file()


pytestmark = pytest.mark.req("FR-INTEROP-003")


def test_cli_exports_every_camera_of_a_rig_result_by_default(tmp_path, capsys):
    cams = {0: _BY_NAME["ds"].sample(), 1: _BY_NAME["kb"].sample()}
    rig = RigState(
        cameras=cams, T_c_g={0: np.eye(4), 1: np.eye(4)}, ref_cam_id=0,
        object_poses={}, objects={},
        img_size={c: (int(round(2 * m.cx)), int(round(2 * m.cy))) for c, m in cams.items()},
    )
    sizes = [f"{w}x{h}" for w, h in rig.img_size.values()]
    path = tmp_path / "calibrated_cameras_data.yml"
    save_mccalib_cameras(rig, str(path))
    assert run_lut_cli(["--input", str(path), "--list-cameras"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"camera_0: ds {sizes[0]}", f"camera_1: kb {sizes[1]}"]
    small = ["--texture-size", "32", "24"]
    assert run_lut_cli(["--input", str(path), "--stem", "rig", *small]) == 0
    names = sorted(p.name for p in (tmp_path / "isaac_lut").glob("*_isaac_lut.json"))
    assert names == ["rig_camera_0_isaac_lut.json", "rig_camera_1_isaac_lut.json"]
    assert run_lut_cli(["--input", str(path), "--camera", "camera_1", "--output-dir",
                        str(tmp_path / "one"), *small]) == 0
    assert len(list((tmp_path / "one").glob("*_isaac_lut.json"))) == 1


def test_cli_reports_an_output_folder_it_cannot_create(tmp_path, capsys):
    blocker = tmp_path / "a_file"
    blocker.write_text("")
    args = [
        "--model", "ds", "--resolution", "64", "48", "--params",
        "30", "30", "32", "24", "0.1", "0.6", "--texture-size", "8", "6",
        "--output-dir", str(blocker / "lut"),
    ]
    with pytest.raises(SystemExit) as done:
        run_lut_cli(args)
    assert done.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Not a directory" in err and "Traceback" not in err
