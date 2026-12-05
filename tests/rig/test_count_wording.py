"""Counts in the rig CLI output agree with their number: "1 camera", "2 cameras"."""

from types import SimpleNamespace

import numpy as np
import pytest

from ds_msp.rig import calib_param, cli
from ds_msp.rig.calibrate import calibrate_rig
from ds_msp.rig.evaluation import render_evaluation


class _Stop(Exception):
    pass


class _StopAtModels(dict):
    def __getitem__(self, key):
        if key == "models":
            raise _Stop
        return super().__getitem__(key)


@pytest.mark.req("FR-RIG-016")
@pytest.mark.parametrize("n_cam, n_board, words", [
    (1, 1, "1 camera, 1 board, 1 calibrated"),
    (2, 3, "2 cameras, 3 boards, 2 calibrated"),
])
def test_config_run_header_counts(monkeypatch, capsys, n_cam, n_board, words):
    res = _StopAtModels(
        config=SimpleNamespace(number_camera=n_cam, number_board=n_board),
        rig=SimpleNamespace(cameras=dict.fromkeys(range(n_cam))))
    monkeypatch.setattr(calib_param, "calibrate_from_config", lambda *a, **k: res)
    with pytest.raises(_Stop):
        cli._run_config("calib_param.yml", [], pass_px=1.0, warn_px=2.0, report_path="")
    assert capsys.readouterr().out.strip() == f"=== calib_param.yml: {words} ==="


@pytest.mark.req("FR-RIG-016")
def test_scenario_run_header_counts_one_camera(tmp_path, monkeypatch, capsys):
    (tmp_path / "Results").mkdir()
    (tmp_path / "Results" / "calibrated_cameras_data.yml").touch()
    scn = SimpleNamespace(name="one", object=None, object_obs=[None], cam_ids=[0], mccalib={})
    monkeypatch.setattr(cli, "load_scenario", lambda _: scn)
    monkeypatch.setattr(cli, "calibrate_scenario", lambda *a, **k: (_ for _ in ()).throw(_Stop))
    monkeypatch.setattr("sys.argv", ["ds-msp-calibrate-rig", str(tmp_path), "--quiet"])
    with pytest.raises(_Stop):
        cli.main()
    assert "=== one: 1 camera, 1 object-obs ===" in capsys.readouterr().out


@pytest.mark.req("FR-RIG-016")
def test_front_end_line_counts_one_camera(capsys):
    obs = [SimpleNamespace(cam_id=0)]
    with pytest.raises(ValueError, match="bridge_graph"):
        calibrate_rig(SimpleNamespace(object_id=0), obs, {0: (64, 48)}, verbose=True,
                      front_end=lambda *a: {0: None}, bridge_graph="neither")
    assert "[front-end] calibrated 1 camera\n" in capsys.readouterr().out


@pytest.mark.req("FR-RIG-042")
def test_evaluation_counts_one_camera_besides_the_reference():
    rep = {"capture": {"ref_cam_id": 0},
           "extrinsics": [{"cam_id": 0, "T_ref_c": np.eye(4).tolist()},
                          {"cam_id": 1, "T_ref_c": np.eye(4).tolist()}],
           "per_camera_errors_px": {"0": {"median": 0.4}, "1": {"median": 0.5}},
           "overall_errors_px": {"median": 0.5, "p95": 1.6},
           "decision": {"decision": "PROCEED", "exit_code": 0,
                        "cameras": {"0": "ok", "1": "ok"}, "reasons": []},
           "metrics": {"accuracy": {"ground_truth": {"status": "NOT_EVALUATED"}}}}
    page = render_evaluation(rep, None, None)
    assert "(1 camera besides the reference: 1 ok, 0 to check, 0 to fix)" in page
