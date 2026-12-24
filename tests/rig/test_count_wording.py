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
@pytest.mark.parametrize("n_cam, n_board", [(1, 1), (2, 3)])
def test_config_run_header_counts(monkeypatch, capsys, n_cam, n_board):
    res = _StopAtModels(
        config=SimpleNamespace(number_camera=n_cam, number_board=n_board),
        rig=SimpleNamespace(cameras=dict.fromkeys(range(n_cam))))
    monkeypatch.setattr(calib_param, "calibrate_from_config", lambda *a, **k: res)
    monkeypatch.setattr(cli, "_before_run", lambda *a, **k: (None, None))  # no config file here
    with pytest.raises(_Stop):
        cli._run_config("calib_param.yml", [], pass_px=1.0, warn_px=2.0, report_path="")
    out = capsys.readouterr().out
    assert "Capture: calib_param.yml" in out
    assert f"Cameras: {n_cam} calibrated / {n_cam} configured" in out
    assert f"Boards:  {n_board}" in out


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


@pytest.mark.req("FR-RIG-002")
@pytest.mark.parametrize("n_board, words", [(1, "9 x 7 squares, 1 board)"),
                                            (2, "9 x 7, 9 x 7 squares, 2 boards)")])
def test_board_not_found_message_counts_boards(n_board, words):
    cfg = SimpleNamespace(boards=[SimpleNamespace(n_x=9, n_y=7)] * n_board, number_board=n_board,
                          keypoints_path="", root_path="Images", cam_prefix="Cam_")
    message = calib_param._no_board_message(cfg)
    assert words in message
    assert "(s)" not in message
    assert "DICT_6X6_1000 markers" in message            # the default dictionary, by name


@pytest.mark.req("FR-RIG-034")
@pytest.mark.parametrize("left_out, words", [
    ("1:4", "[exclude] left out 1 view or board: rear:#4"),
    ("1:4,0:2", "[exclude] left out 2 views or boards: front:#2, rear:#4"),
])
def test_exclude_line_counts_views(monkeypatch, capsys, left_out, words):
    obs = [SimpleNamespace(cam_id=c, frame_id=f, object_id=0) for c in (0, 1) for f in range(6)]
    cfg = SimpleNamespace(exclude_views=left_out.split(","), number_board=1, boards=[None],
                          verbose=True, number_camera=2, cam_prefix="Cam_", save_path="",
                          display_names=["front", "rear"])
    monkeypatch.setattr(calib_param, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(calib_param, "single_board_object", lambda _b: SimpleNamespace(object_id=0))
    monkeypatch.setattr(calib_param, "_detect_obs", lambda *a, **k: (obs, {0: (64, 48)}))
    from ds_msp.rig import exclude

    def drop(object_obs, _objects, unmatched):
        keys = {(c, f) for c, f, _ in unmatched}
        return [o for o in object_obs if (o.cam_id, o.frame_id) not in keys], set(unmatched)

    monkeypatch.setattr(exclude, "drop_object_obs", drop)

    class _StopAtScene:
        def bind_scene(self, *_a):
            raise _Stop

    monkeypatch.setattr("ds_msp.rig.progress.NullProgress", _StopAtScene)
    with pytest.raises(_Stop):
        calib_param.calibrate_from_config("calib_param.yml", progress_path=None)
    assert words + "\n" in capsys.readouterr().out
