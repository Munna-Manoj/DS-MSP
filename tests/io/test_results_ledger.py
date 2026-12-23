"""A result is never replaced, and photos already calibrated are shown, not calibrated again
(ds_msp.io.results_ledger, ADR-0050)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ds_msp.io import results_ledger as ledger

pytestmark = pytest.mark.req("FR-RIG-044")


@pytest.fixture
def led(tmp_path, monkeypatch):
    """A ledger of this test's own (the test run turns the user's off)."""
    monkeypatch.setenv(ledger.ENV, str(tmp_path / "ledger"))
    return tmp_path / "ledger"


# -- the output folder ------------------------------------------------------------------------
def test_a_folder_with_only_inputs_is_free_and_one_with_a_result_is_refused(tmp_path):
    out = tmp_path / "out"
    ledger.check_free(None, "rig")
    ledger.check_free(out, "rig")                                  # does not exist yet
    out.mkdir()
    (out / "calib_param.yml").write_text("number_camera: 1\n")    # inputs only
    (out / "reused_detections").mkdir()
    ledger.check_free(out, "rig")
    (out / "calibration_report.json").write_text("{}")
    with pytest.raises(ledger.ResultExists) as got:
        ledger.check_free(out, "rig")
    assert got.value.free == str(out) + "-2" and "never replaced" in str(got.value)
    (tmp_path / "out-2").mkdir()
    (tmp_path / "out-2" / "calibrated_cameras_data.yml").write_text("")
    assert ledger.free_folder(out, "rig") == str(out) + "-3"
    ledger.check_free(out, "camera")                               # no camera result in it
    (out / "camchain.yaml").write_text("")
    with pytest.raises(ledger.ResultExists):
        ledger.check_free(out, "camera")


def _photos(root: Path, names=("a.png", "b.png")) -> dict:
    for cam in ("0", "1"):
        for i, name in enumerate(names):
            p = root / cam / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"{cam}-{i}".encode())
    return {cam: sorted(str(p) for p in (root / cam).iterdir()) for cam in ("0", "1")}


def test_the_key_follows_the_photos_content_and_names_not_their_folder(tmp_path):
    lens = tmp_path / "lens.yml"
    lens.write_text("fx: 1\n")
    settings = {"model": "kb", "lens": str(lens), "save_path": "/a", "verbose": True}
    drop = ("save_path", "verbose")
    key = ledger.capture_key("rig", _photos(tmp_path / "one"), settings, drop=drop, version="1")
    copy = tmp_path / "elsewhere" / "lens.yml"
    copy.parent.mkdir()
    copy.write_text("fx: 1\n")
    same = {**settings, "lens": str(copy), "save_path": "/b", "verbose": False}
    assert ledger.capture_key("rig", _photos(tmp_path / "two"), same, drop=drop, version="1") == key
    photos = _photos(tmp_path / "three")
    Path(photos["1"][0]).write_bytes(b"changed")
    assert ledger.capture_key("rig", photos, settings, drop=drop, version="1") != key
    renamed = _photos(tmp_path / "four", names=("a.png", "c.png"))
    assert ledger.capture_key("rig", renamed, settings, drop=drop, version="1") != key
    for other in ({**settings, "model": "ds"}, settings):
        for version in ("1", "2"):
            if (other, version) == (settings, "1"):
                continue
            assert ledger.capture_key("rig", _photos(tmp_path / "one"), other, drop=drop,
                                      version=version) != key
    lens.write_text("fx: 2\n")                                   # an input file changed
    assert ledger.capture_key("rig", _photos(tmp_path / "one"), settings, drop=drop,
                              version="1") != key


def test_a_recorded_result_is_found_until_its_folder_no_longer_holds_it(tmp_path, led):
    out = tmp_path / "out"
    out.mkdir()
    (out / "calibration_report.json").write_text("{}")
    assert ledger.lookup("k" * 64) is None
    entry = ledger.record("k" * 64, out, "rig", 2)
    assert entry["decision"] == "PROCEED WITH CAUTION"
    assert json.loads((out / ledger.KEY_FILE).read_text())["key"] == "k" * 64
    assert ledger.lookup("k" * 64)["folder"] == str(out)
    (out / ledger.KEY_FILE).write_text(json.dumps({"key": "x"}))   # overwritten by hand
    assert ledger.lookup("k" * 64) is None
    ledger.record("k" * 64, out, "rig", 2)
    shutil.move(str(out), str(tmp_path / "moved"))
    assert ledger.lookup("k" * 64) is None
    assert not any(tmp_path.glob("*/*.png"))                    # no photo folder was written


def test_the_ledger_can_be_moved_and_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv(ledger.ENV, "off")
    assert ledger.ledger_dir() is None and ledger.lookup("k" * 64) is None
    monkeypatch.setenv(ledger.ENV, str(tmp_path / "x"))
    assert ledger.ledger_dir() == tmp_path / "x"


# -- the rig command, end to end --------------------------------------------------------------
def _board_photos(root: Path, cams=(1, 2), n=8):
    board = cv2.aruco.CharucoBoard((6, 5), 0.04, 0.03,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000))
    flat = board.generateImage((600, 500), marginSize=30)
    src = np.float32([[0, 0], [600, 0], [600, 500], [0, 500]])
    for c in cams:
        for k in range(n):
            rng = np.random.default_rng(10 * c + k)
            dst = src * 0.8 + 60 + rng.uniform(-40, 40, (4, 2)).astype(np.float32)
            img = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (720, 620),
                                      borderValue=255)
            path = root / f"Cam_{c:03d}" / f"shot_{k:02d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img)


def _rig_config(path: Path, root: str) -> Path:
    path.write_text(f"""%YAML:1.0
number_x_square: 6
number_y_square: 5
length_square: 0.04
length_marker: 0.03
number_board: 1
square_size: 0.04
number_camera: 2
camera_models: ["radtan"]
cam_prefix: "Cam_"
root_path: "{root}"
save_path: "out"
""")
    return path


def _rig(monkeypatch, *args) -> int:
    from ds_msp.rig import cli
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", *args])
    with pytest.raises(SystemExit) as got:
        cli.main()
    return int(got.value.code or 0)


def test_the_rig_command_never_replaces_and_shows_what_was_calibrated(tmp_path, led, monkeypatch,
                                                                     capsys):
    _board_photos(tmp_path / "cap")
    cfg = str(_rig_config(tmp_path / "calib_param.yml", "cap"))
    first = _rig(monkeypatch, "--config", cfg, "--quiet")
    out = tmp_path / "out"
    cameras = (out / "calibrated_cameras_data.yml").read_bytes()
    assert first in (0, 2, 3) and ledger.lookup(json.loads((out / ledger.KEY_FILE).read_text())["key"])
    capsys.readouterr()

    assert _rig(monkeypatch, "--config", cfg, "--quiet") == 1             # same folder
    assert f"{out} already holds a result" in capsys.readouterr().err
    assert (out / "calibrated_cameras_data.yml").read_bytes() == cameras

    # the same photos copied elsewhere, into a new folder: the earlier result, nothing run
    shutil.copytree(tmp_path / "cap", tmp_path / "copy")
    cfg2 = str(_rig_config(tmp_path / "copy.yml", "copy"))
    code = _rig(monkeypatch, "--config", cfg2, "--quiet", "--set", f"save_path={tmp_path / 'new'}")
    text = capsys.readouterr().out
    assert code == first and "Already calibrated" in text and str(out) in text
    assert not (tmp_path / "new").exists()

    # another setting: calibrated
    other = _rig(monkeypatch, "--config", cfg2, "--quiet", "--set", f"save_path={tmp_path / 'ds'}",
                 "--set", "camera_models=ds")
    assert other in (0, 2, 3) and (tmp_path / "ds" / "calibrated_cameras_data.yml").is_file()

    # --again: calibrated, the same result
    again = _rig(monkeypatch, "--config", cfg2, "--quiet", "--again",
                 "--set", f"save_path={tmp_path / 'again'}")
    assert again == first
    assert (tmp_path / "again" / "calibrated_cameras_data.yml").read_bytes() == cameras


def test_studio_shows_the_earlier_result_instead_of_starting(tmp_path, led, monkeypatch):
    from ds_msp.studio.jobs import AlreadyCalibrated, JobManager

    _board_photos(tmp_path / "cap")
    cfg = _rig_config(tmp_path / "calib_param.yml", str(tmp_path / "cap"))
    assert _rig(monkeypatch, "--config", str(cfg), "--quiet") in (0, 2, 3)
    manager = JobManager([tmp_path])
    values = {"root_path": str(tmp_path / "cap"), "number_x_square": 6, "number_y_square": 5,
              "length_square": 0.04, "length_marker": 0.03, "number_board": 1,
              "square_size": 0.04, "number_camera": 2, "camera_models": ["radtan"],
              "cam_prefix": "Cam_"}
    with pytest.raises(AlreadyCalibrated) as got:
        manager.submit(0, "second", values)
    assert got.value.already["folder"] == str(tmp_path / "out")
    assert got.value.already["id"] == "0:out"
    assert not (tmp_path / "second").exists()                     # nothing was created
    job = manager.submit(0, "second", values, again=True)
    assert "--again" in job.command
    manager.cancel(job.id)


# -- the camera command -----------------------------------------------------------------------
def _checker_photos(folder: Path, n=8):
    sq = 50
    flat = np.full((7 * sq + 80, 8 * sq + 80), 255, np.uint8)
    for r in range(7):
        for c in range(8):
            if (r + c) % 2 == 0:
                flat[40 + r * sq:40 + (r + 1) * sq, 40 + c * sq:40 + (c + 1) * sq] = 0
    h, w = flat.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    folder.mkdir(parents=True)
    for k in range(n):
        rng = np.random.default_rng(k)
        dst = src * 0.8 + 50 + rng.uniform(-40, 40, (4, 2)).astype(np.float32)
        img = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (w + 60, h + 60),
                                  borderValue=255)
        cv2.imwrite(str(folder / f"view_{k:02d}.png"), img)


def _camera(monkeypatch, *args) -> int:
    from ds_msp.calib import cli
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate", *args])
    with pytest.raises(SystemExit) as got:
        cli.main()
    code = got.value.code
    return code if isinstance(code, int) else 1


@pytest.mark.req("FR-RIG-044", "FR-CALIB-007")
def test_the_camera_command_never_replaces_and_shows_what_was_calibrated(tmp_path, led,
                                                                         monkeypatch, capsys):
    _checker_photos(tmp_path / "imgs")
    flags = [str(tmp_path / "imgs"), "--board", "checkerboard", "--rows", "6", "--cols", "7",
             "--square-size", "0.05", "--model", "radtan", "--quiet"]
    first = _camera(monkeypatch, *flags, "--save-dir", str(tmp_path / "out"))
    record = (tmp_path / "out" / "camchain.yaml").read_bytes()
    capsys.readouterr()
    assert _camera(monkeypatch, *flags, "--save-dir", str(tmp_path / "out")) == 1
    assert (tmp_path / "out" / "camchain.yaml").read_bytes() == record
    assert _camera(monkeypatch, *flags, "--save-dir", str(tmp_path / "new")) == first
    assert "Already calibrated" in capsys.readouterr().out and not (tmp_path / "new").exists()
    from ds_msp.calib.cli import earlier_result
    assert earlier_result([*flags, "--save-dir", str(tmp_path / "x")])["folder"] == str(tmp_path / "out")
    assert _camera(monkeypatch, *flags, "--again", "--save-dir", str(tmp_path / "again")) == first
    assert (tmp_path / "again" / "camchain.yaml").read_bytes() == record
