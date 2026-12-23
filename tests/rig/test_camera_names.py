"""Cameras are numbers inside a run and the user's names on everything a person reads."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ds_msp.rig.camera_names import (
    LINEUP_FILE,
    check_names,
    file_stems,
    frame_labels,
    is_default,
    label_text,
    label_tree,
    resolve_names,
)

pytestmark = pytest.mark.req("FR-RIG-043")

NAMES = {0: "front_left", 1: "rear", 2: "side unit B-7", 3: "cam7"}


@pytest.mark.parametrize("text, want", [
    ("camera 1 does not fit: median 3.20 px", "camera rear does not fit: median 3.20 px"),
    ("cameras 0, 1 and 3: some corners", "cameras front_left, rear and cam7: some corners"),
    ("cameras 0, 2: their poses", "cameras front_left, side unit B-7: their poses"),
    ("cam3: intrinsic combination", "camera cam7: intrinsic combination"),
    ("cam 2: 40", "camera side unit B-7: 40"),
    ("reference camera 0 is weakly observed", "reference camera front_left is weakly observed"),
    ("where camera 1 and camera 0/2 see the board",
     "where camera rear and camera front_left/side unit B-7 see the board"),
    ("cameras [1, 3] unreachable", "cameras [rear, cam7] unreachable"),
    ("Camera 3: kb", "Camera cam7: kb"),
    ("camera 1's lens", "camera rear's lens"),
    # numbers that are not camera numbers stay
    ("3 cameras, 1 board", "3 cameras, 1 board"),
    ("camera 0.5 px", "camera 0.5 px"),
    ("camera 2 45% of 30 frames", "camera side unit B-7 45% of 30 frames"),
    ("camera 12 is unknown", "camera 12 is unknown"),
    # a list that ends a sentence is translated whole
    ("Look at cameras 0 and 1.", "Look at cameras front_left and rear."),
])
def test_camera_numbers_become_names(text, want):
    assert label_text(text, NAMES) == want


def test_a_name_with_digits_is_never_translated_twice():
    # 'cam7' is camera 3's name; a second pass must not read it as camera 7
    once = label_text("cameras 0 and 3", NAMES)
    assert once == "cameras front_left and cam7"
    assert label_text("camera 3 then cam 3", NAMES) == "camera cam7 then camera cam7"


def test_frames_are_named_in_the_same_single_pass():
    frames = {12: "1700000000000000000 (#12)", 3: "0004 (#3)"}
    text = "in frame 12 (6 of 14), frames 3 and 12; capture 10 frames where camera 1 sees it"
    assert label_text(text, NAMES, frames) == (
        "in frame 1700000000000000000 (#12) (6 of 14), frames 0004 (#3) and "
        "1700000000000000000 (#12); capture 10 frames where camera rear sees it")


def test_label_tree_changes_texts_not_keys_or_numbers():
    decision = {"decision": "PROCEED_WITH_CAUTION", "headline": "camera 1 fits loosely",
                "cameras": {"0": "ok", "1": "caution"},
                "reasons": [{"code": "camera_fit_weak", "cams": [1], "what": "camera 1 fits loosely",
                             "fix": "calibrate camera 1's lens", "details": [{"what": "cam1: x"}]}]}
    out = label_tree(decision, NAMES)
    assert out["headline"] == "camera rear fits loosely"
    assert out["reasons"][0]["cams"] == [1] and out["cameras"] == {"0": "ok", "1": "caution"}
    assert out["reasons"][0]["fix"] == "calibrate camera rear's lens"
    assert out["reasons"][0]["details"][0]["what"] == "camera rear: x"
    assert decision["headline"] == "camera 1 fits loosely"        # the input is not changed


def test_names_come_from_config_then_lineup_then_folders(tmp_path):
    assert resolve_names(2, root_path=str(tmp_path)) == ["Cam_001", "Cam_002"]
    (tmp_path / LINEUP_FILE).write_text(json.dumps(
        {"root": "/data/rig", "cameras": [{"camera": "Cam_001", "folder": "left"},
                                         {"camera": "Cam_002", "folder": "right"}]}))
    assert resolve_names(2, root_path=str(tmp_path)) == ["left", "right"]
    assert resolve_names(2, explicit=["a", "b"], root_path=str(tmp_path)) == ["a", "b"]
    assert is_default({0: "Cam_001", 1: "Cam_002"}) and not is_default({0: "left"})


@pytest.mark.parametrize("names, problem", [
    (["a"], "1 names for 2 cameras"), (["a", ""], "empty name"), (["a", "A"], "cameras 0 and 1"),
])
def test_bad_names_are_refused(names, problem):
    with pytest.raises(ValueError, match=problem):
        check_names(names, 2)


def test_file_stems_are_safe_and_unique():
    assert file_stems({0: "side unit B-7", 1: "a/b", 2: "a_b"}) == {
        0: "side_unit_B-7", 1: "a_b", 2: "a_b_2"}


def test_frame_labels_use_the_recorded_key_else_the_file_name(tmp_path):
    obs = [SimpleNamespace(cam_id=1, frame_id=0, image_path="/x/Cam_002/000005.png"),
           SimpleNamespace(cam_id=0, frame_id=0, image_path="/x/Cam_001/000005.png"),
           SimpleNamespace(cam_id=0, frame_id=2, image_path="/x/Cam_001/000007.png")]
    (tmp_path / LINEUP_FILE).write_text(json.dumps(
        {"root": "/r", "cameras": [], "frame_labels": {"5": "1700000000000000000"}}))
    assert frame_labels(obs, str(tmp_path)) == {0: "1700000000000000000 (#0)", 2: "000007 (#2)"}
    plain = [SimpleNamespace(cam_id=0, frame_id=3, image_path="/x/Cam_001/3.png")]
    assert frame_labels(plain) == {}                     # the label would repeat the number


def test_frame_lists_that_end_a_sentence_are_translated_whole():
    frames = {6: "shot_0412", 13: "shot_0419"}
    assert label_text("Camera 0: corners more than 5 px off in frames 6, 13. Look there.",
                      NAMES, frames) == ("Camera front_left: corners more than 5 px off in frames "
                                         "shot_0412, shot_0419. Look there.")
    assert label_text("frame 6.5 s", NAMES, frames) == "frame 6.5 s"
    assert label_text("frames 6, 13 and 1 more; cameras 0 and 2 more", NAMES, frames) == \
        "frames shot_0412, shot_0419 and 1 more; cameras front_left and 2 more"


def test_reused_corners_name_their_frames_from_the_result_they_came_from(tmp_path):
    """Corners from a keypoints file keep frame ids, not photos, and detection numbers frames
    from the first one with a board, so a frame cannot be named from the capture's photos.
    Its names come from beside the keypoints file: Studio's copy (frame_names.json), else the
    report of the result folder it sits in; none there, no names."""
    from ds_msp.rig.camera_names import FRAME_NAMES_FILE, recorded_frame_names

    kp = tmp_path / "reused" / "detected_keypoints_data.yml"
    kp.parent.mkdir()
    kp.write_text("%YAML:1.0\n")
    assert recorded_frame_names(str(kp)) == {} and recorded_frame_names(None) == {}
    (kp.parent / "calibration_report.json").write_text(json.dumps(
        {"frame_names": {"5": "000006 (#5)"}}))
    assert recorded_frame_names(str(kp)) == {5: "000006 (#5)"}
    (kp.parent / FRAME_NAMES_FILE).write_text(json.dumps({"frame_names": {"5": "shot_06 (#5)"}}))
    assert recorded_frame_names(str(kp)) == {5: "shot_06 (#5)"}


def test_the_camera_file_carries_the_names_and_loads_by_them(tmp_path):
    """calibrated_cameras_data.yml gains a camera_name per camera; a camera loads by that name
    or by its number, and a file without names (MC-Calib's own) loads as before."""
    import numpy as np

    from ds_msp.data.observations import RigState
    from ds_msp.io.camera_file import load_calibration
    from ds_msp.io.mccalib import camera_names_in, load_camera, save_mccalib_cameras
    from ds_msp.models.registry import _BY_NAME

    lenses = {0: _BY_NAME["ds"].sample(), 1: _BY_NAME["kb"].sample()}
    rig = RigState(cameras=lenses, T_c_g={0: np.eye(4), 1: np.eye(4)}, ref_cam_id=0,
                   object_poses={}, objects={}, img_size={0: (1280, 800), 1: (640, 480)})
    named, plain = tmp_path / "named.yml", tmp_path / "plain.yml"
    save_mccalib_cameras(rig, str(named), camera_names={0: "front left", 1: "rear"})
    save_mccalib_cameras(rig, str(plain))
    assert camera_names_in(str(named)) == {0: "front left", 1: "rear"}
    assert camera_names_in(str(plain)) == {} and camera_names_in(str(tmp_path / "none.yml")) == {}
    for path in (named, plain):
        for cam in (0, 1):
            np.testing.assert_array_equal(load_camera(str(path), cam).params, lenses[cam].params)
    by_name = load_calibration(named, camera="rear")
    by_number = load_calibration(plain, camera="camera_1")
    np.testing.assert_array_equal(by_name.model.params, by_number.model.params)
    assert by_name.resolution == (640, 480)
    # what ldc, lut and export print and record for the camera: its name, else its key
    assert load_calibration(named, camera=1).camera == by_name.camera == "rear"
    assert by_number.camera == "camera_1"


def test_cameras_are_listed_and_exported_by_their_names(tmp_path, capsys):
    """Every list of a result's cameras (ldc and lut --list-cameras, Studio's export page) and
    the ldc file names use the recorded names; a name is made safe for a file name."""
    import numpy as np

    from ds_msp.data.observations import RigState
    from ds_msp.io.camera_file import file_stems, list_cameras
    from ds_msp.io.mccalib import save_mccalib_cameras
    from ds_msp.isaac_sim.cli import run as run_lut_cli
    from ds_msp.ldc_cli import run as run_ldc_cli
    from ds_msp.models.registry import _BY_NAME

    rig = RigState(cameras={0: _BY_NAME["ds"].sample(), 1: _BY_NAME["kb"].sample()},
                   T_c_g={0: np.eye(4), 1: np.eye(4)}, ref_cam_id=0, object_poses={},
                   objects={}, img_size={0: (640, 400), 1: (640, 480)})
    path = tmp_path / "calibrated_cameras_data.yml"
    save_mccalib_cameras(rig, str(path), camera_names={0: "front/left", 1: "rear"})
    assert [c.camera for c in list_cameras(path)] == ["front/left", "rear"]
    assert run_ldc_cli(["--input", str(path), "--list-cameras"]) == 0
    assert capsys.readouterr().out.splitlines() == ["front/left: ds 640x400", "rear: kb 640x480"]
    assert run_lut_cli(["--input", str(path), "--list-cameras"]) == 0
    assert capsys.readouterr().out.splitlines() == ["front/left: ds 640x400", "rear: kb 640x480"]
    assert run_ldc_cli(["--input", str(path), "--output-dir", str(tmp_path / "ldc"),
                        "--output-size", "320", "200"]) == 0
    assert sorted(p.name for p in (tmp_path / "ldc").glob("*_ldc.json")) == [
        "front_left_ldc.json", "rear_ldc.json"]
    import json
    assert json.loads((tmp_path / "ldc" / "rear_ldc.json").read_text())["source"]["camera"] == "rear"
    capsys.readouterr()
    assert run_lut_cli(["--input", str(path), "--camera", "rear", "--output-dir",
                        str(tmp_path / "lut"), "--texture-size", "64", "48"]) == 0
    assert "(mccalib:rear from " in capsys.readouterr().out
    assert file_stems(["a b", "a_b", "..", "cam0"]) == ["a_b", "a_b_1", "camera_2", "cam0"]
    studio = pytest.importorskip("ds_msp.studio.exporting")
    listed = studio.list_source({"kind": "file", "path": str(path)}, lambda p: Path(p),
                                lambda r: tmp_path)
    assert [r["camera"] for r in listed["cameras"]] == ["front/left", "rear"]
