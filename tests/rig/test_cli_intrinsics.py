"""The scenario CLI keeps supplied calibration independent from evaluation truth."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ds_msp.io.mccalib import CameraGT
from ds_msp.rig import cli


pytestmark = pytest.mark.req("FR-RIG-003")

def _scenario_cli(tmp_path, monkeypatch, cameras):
    result_dir = tmp_path / "Results"
    result_dir.mkdir()
    (result_dir / "calibrated_cameras_data.yml").touch()
    scenario = SimpleNamespace(
        name="native-lens", object=None, object_obs=[], cam_ids=[0], mccalib=cameras,
        # Different truth parameters ensure the evaluation source is never used.
        gt={0: CameraGT(K=np.diag([900., 900., 1.]), dist=np.zeros(5),
                        pose=np.eye(4), model_name="radtan")},
    )
    monkeypatch.setattr(cli, "load_scenario", lambda _: scenario)
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", str(tmp_path),
                                     "--fix-intrinsics", "--quiet"])
    return scenario


def test_scenario_cli_passes_exact_native_kb_intrinsics(tmp_path, monkeypatch):
    camera = CameraGT(
        K=np.array([[420., 0., 320.], [0., 421., 240.], [0., 0., 1.]]),
        dist=np.array([-.02, .004, -.001, .0003]), pose=np.eye(4), model_name="kb")
    scenario = _scenario_cli(tmp_path, monkeypatch, {0: camera})
    captured = {}

    class CalibrationReached(Exception):
        pass

    def calibrate(scn, spec, **kwargs):
        captured.update(scenario=scn, spec=spec, **kwargs)
        raise CalibrationReached

    monkeypatch.setattr(cli, "calibrate_scenario", calibrate)
    with pytest.raises(CalibrationReached):
        cli.main()

    assert captured["scenario"] is scenario
    assert captured["spec"] == {0: "kb"}
    assert captured["fix_intrinsics"] is True
    supplied = captured["init_cameras"][0]
    assert supplied.name == "kb"
    np.testing.assert_array_equal(supplied.params, [420., 421., 320., 240., *camera.dist])


def test_scenario_cli_rejects_missing_camera_intrinsics(tmp_path, monkeypatch, capsys):
    _scenario_cli(tmp_path, monkeypatch, {})
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "missing cameras: [0]" in capsys.readouterr().err


def test_scenario_cli_rejects_missing_calibrated_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", str(tmp_path), "--fix-intrinsics"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "needs Results/calibrated_cameras_data.yml" in capsys.readouterr().err


def _two_camera_cli(tmp_path, monkeypatch, cams_arg):
    lens = CameraGT(K=np.array([[420., 0., 320.], [0., 421., 240.], [0., 0., 1.]]),
                    dist=np.array([-.02, .004, -.001, .0003]), pose=np.eye(4), model_name="kb")
    scenario = SimpleNamespace(name="held", object=None, object_obs=[], cam_ids=[0, 1],
                               mccalib={1: lens}, gt={}, camera_names={0: "front", 1: "rear"})
    monkeypatch.setattr(cli, "load_scenario", lambda _: scenario)
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", str(tmp_path), "--quiet",
                                     "--fix-intrinsics-cams", cams_arg])
    captured = {}

    class CalibrationReached(Exception):
        pass

    def calibrate(scn, spec, **kwargs):
        captured.update(spec=spec, **kwargs)
        raise CalibrationReached

    monkeypatch.setattr(cli, "calibrate_scenario", calibrate)
    return captured, CalibrationReached


@pytest.mark.req("FR-RIG-045")
@pytest.mark.parametrize("cams_arg", ["rear", "REAR", "1"])
def test_scenario_cli_holds_only_the_named_cameras(tmp_path, monkeypatch, cams_arg):
    captured, reached = _two_camera_cli(tmp_path, monkeypatch, cams_arg)
    with pytest.raises(reached):
        cli.main()
    assert captured["fix_intrinsics"] == [1]
    assert set(captured["init_cameras"]) == {1}
    assert captured["spec"] == {0: "radtan", 1: "kb"}       # estimated camera keeps --model
    np.testing.assert_array_equal(captured["init_cameras"][1].params,
                                  [420., 421., 320., 240., -.02, .004, -.001, .0003])


@pytest.mark.req("FR-RIG-045")
@pytest.mark.parametrize("cams_arg, message", [
    ("side", "no camera is called 'side' (cameras: front, rear)"),
    ("front", "for every held camera; missing: front"),
])
def test_scenario_cli_refuses_a_bad_held_camera(tmp_path, monkeypatch, capsys, cams_arg, message):
    _two_camera_cli(tmp_path, monkeypatch, cams_arg)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


@pytest.mark.req("FR-RIG-045")
def test_fix_intrinsics_and_fix_intrinsics_cams_are_exclusive(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", str(tmp_path), "--fix-intrinsics",
                                     "--fix-intrinsics-cams", "0"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.req("FR-RIG-045")
def test_config_cli_turns_named_cameras_into_the_per_camera_list(tmp_path):
    cfg = tmp_path / "calib_param.yml"
    cfg.write_text('%YAML:1.0\nnumber_camera: 3\ncamera_names: [ "a", "b", "c" ]\n')
    assert cli._per_camera_set(str(cfg), [], "c,a", None) == "fix_intrinsic_per_camera=1,0,1"
    assert cli._per_camera_set(str(cfg), ["camera_names=x,y,z"], "y", None) == \
        "fix_intrinsic_per_camera=0,1,0"


@pytest.mark.req("FR-RIG-045")
def test_scenario_cli_records_a_partial_hold_in_replay_and_manifest(tmp_path, monkeypatch):
    """A real run: the manifest names the held cameras and its replay command repeats the
    option; ``fix_intrinsics`` stays the all-or-none bool."""
    import json

    from ds_msp.io.mccalib import Scenario
    from ds_msp.models.radtan import RadTanModel

    from ._synth import make_rig

    def fac(cam, rng):
        return RadTanModel(800., 800., 640., 480., 0., 0., 0., 0., 0.)

    obj, obs, img, _ext, gtm = make_rig(n_cam=2, n_frame=8, noise_px=.1, seed=2,
                                        model_factory=fac)
    scn = Scenario(name="held", object=obj, object_obs=obs, cam_ids=[0, 1], img_size=img,
                   gt={}, mccalib={1: CameraGT(K=gtm[1].K, dist=np.zeros(5), pose=np.eye(4),
                                               model_name="radtan")}, mccalib_rms={})
    monkeypatch.setattr(cli, "load_scenario", lambda _: scn)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", str(tmp_path), "--quiet",
                                     "--fix-intrinsics-cams", "1", "--save-dir", str(out),
                                     "--report", ""])
    with pytest.raises(SystemExit):
        cli.main()
    manifest = json.loads((out / "calibration_manifest.json").read_text())
    conf = manifest["configuration"]
    assert conf["fix_intrinsics"] is False and conf["fixed_intrinsics"] == ["Cam_002"]
    argv = manifest["invocation"]["replay_argv"]
    assert argv[argv.index("--fix-intrinsics-cams") + 1] == "1"
    acc = json.loads((out / "calibration_acceptance.json").read_text())
    assert acc["fixed_intrinsics"] == [1]
