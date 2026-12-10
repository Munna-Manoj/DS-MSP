"""The one-page evaluation (FR-RIG-042): where each camera is, how sure that is, and what to do."""

import json
import math

import numpy as np
import pytest

from ds_msp.core.lie import so3_exp
from ds_msp.rig.evaluation import EVALUATION_NAME, evaluate_result_dir, render_evaluation

pytestmark = pytest.mark.req("FR-RIG-042")


def _T(rv, t):
    T = np.eye(4)
    T[:3, :3] = so3_exp(np.asarray(rv, float))
    T[:3, 3] = t
    return T.tolist()


def _report(validation=True):
    ext = [{"cam_id": 0, "T_ref_c": np.eye(4).tolist()},
           {"cam_id": 1, "T_ref_c": _T([0, math.radians(30), 0], [1.2, 0.0, 0.4])},
           {"cam_id": 2, "T_ref_c": _T([0, 0, 0], [-0.3, 0.0, 0.0])}]
    rep = {
        "scenario": "demo", "capture": {"ref_cam_id": 0},
        "extrinsics": ext,
        "per_camera_errors_px": {"0": {"median": 0.4}, "1": {"median": 0.5}, "2": {"median": 0.9}},
        "overall_errors_px": {"median": 0.5, "p95": 1.6},
        "decision": {
            "decision": "DO_NOT_USE", "exit_code": 3,
            "cameras": {"0": "ok", "1": "ok", "2": "block"},
            "reasons": [
                {"level": "caution", "cams": [1], "what": "camera 1's lens is loose at the edges",
                 "fix": "add views near the image corners"},
                {"level": "block", "cams": [2], "what": "camera 2: pose differs between the two "
                 "captures. Worst: camera 2 by 0.3 deg", "fix": "check the mount of camera 2"},
                {"level": "info", "cams": [], "what": "an info note", "fix": ""}]},
        "metrics": {"accuracy": {"ground_truth": {"status": "NOT_EVALUATED"}}},
    }
    if validation:
        rep["validation"] = {"cameras": [
            {"cam": 1, "rotation_deg": 0.02, "centre": 0.0006, "status": "pass"},
            {"cam": 2, "rotation_deg": 0.30, "centre": 0.0015, "status": "fail"}]}
    return rep


_ACCEPTANCE = {"extrinsic_uncertainty": {"pairs": {
    "0-1": {"rotation_sigma_deg_t": 0.065, "centre_sigma_t": 0.0009},
    "0-2": {"rotation_sigma_deg_t": 0.084, "centre_sigma_t": 0.0009}}}}


def _row(page, cam):
    return next(line.split() for line in page.splitlines() if line.split()[:1] == [str(cam)])


def test_page_states_the_decision_the_cameras_to_fix_and_poses_in_millimetres():
    page = render_evaluation(_report(), _ACCEPTANCE, "m")
    assert "RESULT: DO NOT USE" in page and "1 ok, 0 to check, 1 to fix" in page
    assert "do not use cameras 2 until fixed" in page
    assert "lengths in mm" in page
    r1 = _row(page, 1)
    assert r1[1] == "ok" and r1[2:5] == ["1200", "0", "400"] and r1[6] == "30.0"
    assert r1[8:10] == ["0.9", "0.065"]                     # precision: 1-sigma in mm / deg
    assert r1[11:14] == ["0.6", "0.020", "pass"]            # repeatability: second capture
    assert _row(page, 2)[1] == "FIX" and _row(page, 2)[13] == "fail"
    assert "camera 2 moved 0.300 deg / 1.5 mm between captures" in page
    assert "1 of 2 cameras agree, within 0.6 mm / 0.020 deg" in page


def test_what_to_do_lists_must_fix_first_and_leaves_out_info():
    page = render_evaluation(_report(), _ACCEPTANCE, "m")
    todo = page.split("\nWhat to do\n")[1].splitlines()
    todo.insert(0, "What to do")
    assert todo[1].startswith("  1. [must fix] camera 2: pose differs between the two captures")
    assert "Worst" not in todo[1] and todo[2].strip() == "-> check the mount of camera 2"
    assert todo[3].startswith("  2. [check]") and "info note" not in page


def test_page_says_what_was_not_checked():
    page = render_evaluation(_report(validation=False), None, None)
    assert "lengths in board units" in page
    assert "repeatability: not checked (name a second capture in validate_config)" in page
    assert "precision: not computed" in page and "against independent truth: not supplied" in page
    assert "2nd pos" not in page


def test_a_clean_rig_says_nothing_to_do():
    rep = _report()
    rep["decision"] = {"decision": "PROCEED", "exit_code": 0,
                       "cameras": {"0": "ok", "1": "ok", "2": "ok"}, "reasons": []}
    rep["validation"]["cameras"][1]["status"] = "pass"
    page = render_evaluation(rep, _ACCEPTANCE, "mm")
    assert "RESULT: PROCEED " in page and "until fixed" not in page
    assert "nothing: the calibration can be used as it is" in page
    assert _row(page, 1)[2] == "1"                           # mm stays mm


def test_evaluate_reads_a_saved_result_folder_and_exits_with_its_decision(tmp_path, capsys,
                                                                          monkeypatch):
    rep = _report()
    rep["length_unit"] = "m"
    (tmp_path / "calibration_report.json").write_text(json.dumps(rep))
    (tmp_path / "calibration_acceptance.json").write_text(json.dumps(_ACCEPTANCE))
    assert "lengths in mm" in evaluate_result_dir(str(tmp_path))
    from ds_msp.rig import cli
    monkeypatch.setattr("sys.argv", ["ds-msp-calibrate-rig", "--evaluate", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 3 and "RESULT: DO NOT USE" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        evaluate_result_dir(str(tmp_path / "missing"))
    assert EVALUATION_NAME == "evaluation.txt"


def test_length_unit_config_key_is_checked(tmp_path):
    from ds_msp.rig.calib_param import _length_unit_field
    assert _length_unit_field({"length_unit": "M"}, None) == "m"
    with pytest.raises(ValueError):
        _length_unit_field({"length_unit": "feet"}, None)


def test_cameras_without_a_pose_are_counted_with_the_cameras_to_fix():
    # Two cameras found no board (camera_no_data): they have a decision status but no pose.
    # The summary count has to include them, or it reads "4 ok, 0 to fix" under DO NOT USE.
    rep = _report(validation=False)
    rep["decision"]["cameras"] = {"0": "ok", "1": "ok", "2": "ok", "3": "block", "4": "block"}
    rep["decision"]["reasons"] = [
        {"level": "block", "cams": [c], "what": f"camera {c} found the board in none of its "
         "images and is missing from the result", "fix": f"check camera {c}'s images"}
        for c in (3, 4)]
    page = render_evaluation(rep, _ACCEPTANCE, "m")
    assert "(4 cameras besides the reference: 2 ok, 0 to check, 2 to fix)" in page
    assert "do not use cameras 3, 4 until fixed" in page
    assert _row(page, 3)[:3] == ["3", "FIX", "-"]


def test_what_to_do_keeps_the_whole_reason_and_wraps_long_lines():
    # A link_uncertain reason carries "; limit ..." inside its parenthesis: it was cut at the
    # "; " to "(1-sigma" with no limit and no closing bracket. The full text must survive,
    # wrapped rather than clipped.
    what = ("camera 1's pose is known to 0.030 deg / 0.0005168 (1-sigma; limit 0.02 deg / "
            "0.0005)")
    fix = ("capture about 19 more frames where camera 1 and camera 0/2 both see the board; vary "
           "the board distance (near and far) in the shared views; tilt the board 20-40 degrees "
           "about both of its axes")
    rep = _report(validation=False)
    rep["decision"].update(decision="PROCEED_WITH_CAUTION", cameras={"0": "ok", "1": "caution",
                                                                     "2": "ok"})
    rep["decision"]["reasons"] = [{"level": "caution", "cams": [1], "what": what, "fix": fix}]
    page = render_evaluation(rep, _ACCEPTANCE, "m")
    todo = page.split("\nWhat to do\n")[1].split("\n\n")[0].splitlines()
    assert all(len(line) <= 100 for line in todo)
    joined = " ".join(line.strip() for line in todo)
    assert f"1. [check] {what} -> {fix}" == joined


@pytest.mark.parametrize("gate, words", [
    ("warn", "precision: not applicable (one camera, no pose relative to another camera)"),
    ("off", "precision: not applicable (one camera, no pose relative to another camera)"),
])
def test_one_camera_precision_line_does_not_blame_the_gate(gate, words):
    # uncertainty_gate defaults to warn; a one-camera run has no camera pair to give a
    # 1-sigma for, which is not the same as the gate being off.
    rep = _report(validation=False)
    rep["extrinsics"] = rep["extrinsics"][:1]
    rep["decision"].update(decision="PROCEED", cameras={"0": "ok"}, reasons=[])
    acc = {"uncertainty_gate": gate, "extrinsic_uncertainty": {"pairs": {}}}
    page = render_evaluation(rep, acc, "m")
    assert words in page and "uncertainty_gate off" not in page


@pytest.mark.parametrize("gate, words", [
    ("off", "precision: not computed (uncertainty_gate off)"),
    ("warn", "precision: not computed (no camera-pair uncertainty in the result)"),
])
def test_multi_camera_precision_line_names_the_gate_only_when_it_is_off(gate, words):
    rep = _report(validation=False)
    page = render_evaluation(rep, {"uncertainty_gate": gate}, "m")
    assert words in page


def test_narrow_terminal_keeps_pose_and_uncertainty_without_wrapping_table():
    page = render_evaluation(_report(), _ACCEPTANCE, 'm', width=60)
    assert all(len(line) <= 60 for line in page.splitlines())
    assert 'Camera 1' in page and '1200' in page
    assert '0.065' in page and '0.020' in page
    assert 'DO NOT USE' in page and 'check the mount of camera 2' in page


def test_terminal_puts_next_actions_before_detailed_camera_numbers():
    page = render_evaluation(_report(), _ACCEPTANCE, 'm', width=80)
    assert page.index('What to do') < page.index('Where each camera is')


def test_missing_decision_does_not_claim_calibration_is_usable():
    rep = _report()
    rep.pop('decision')
    assert 'can be used as it is' not in render_evaluation(rep)
