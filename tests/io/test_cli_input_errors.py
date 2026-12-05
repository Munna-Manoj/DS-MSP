"""The ldc, lut and export commands print a reader error in full, and name a wrong input file."""

from __future__ import annotations

import numpy as np
import pytest

from ds_msp.data.observations import RigState
from ds_msp.export_cli import run as run_export
from ds_msp.io.camera_file import list_cameras
from ds_msp.io.mccalib import save_mccalib_cameras
from ds_msp.isaac_sim.cli import run as run_lut
from ds_msp.ldc_cli import run as run_ldc
from ds_msp.models.registry import _BY_NAME

pytestmark = pytest.mark.req("FR-IO-005")

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


def _commands(tmp_path):
    return {
        "ldc": lambda extra: run_ldc([*extra, "--output-dir", str(tmp_path / "ldc")]),
        "lut": lambda extra: run_lut([*extra, "--output-dir", str(tmp_path / "lut")]),
        "export": lambda extra: run_export(
            [*extra, "--ldc", "--output-dir", str(tmp_path / "exports")]),
    }


def _error(capsys, command, extra) -> str:
    with pytest.raises(SystemExit) as stop:
        command(extra)
    assert stop.value.code == 2
    return capsys.readouterr().err.strip().splitlines()[-1]


def _rig_result(tmp_path):
    path = tmp_path / "calibrated_cameras_data.yml"
    rig = RigState(
        cameras={0: _BY_NAME["kb"].sample()}, T_c_g={0: np.eye(4)}, ref_cam_id=0,
        object_poses={}, objects={}, img_size={0: (640, 480)},
    )
    save_mccalib_cameras(rig, str(path))
    return path


@pytest.mark.parametrize("name", ["ldc", "lut", "export"])
def test_a_bad_camera_name_keeps_its_closing_quote(name, tmp_path, capsys):
    path = _rig_result(tmp_path)
    err = _error(capsys, _commands(tmp_path)[name], ["--input", str(path), "--camera", "nosuch"])
    assert err.endswith("got 'nosuch'")


@pytest.mark.parametrize("name", ["ldc", "lut", "export"])
def test_a_missing_camera_is_named_without_stray_quotes(name, tmp_path, capsys):
    path = _rig_result(tmp_path)
    err = _error(capsys, _commands(tmp_path)[name], ["--input", str(path), "--camera", "camera_7"])
    assert err.endswith(f"error: no camera_7 in {path}")


@pytest.mark.parametrize("name", ["ldc", "lut", "export"])
def test_a_photo_as_input_says_it_is_not_a_calibration_file(name, tmp_path, capsys):
    photo = tmp_path / "calib_0000.png"
    photo.write_bytes(PNG_BYTES)
    err = _error(capsys, _commands(tmp_path)[name], ["--input", str(photo)])
    assert "codec" not in err
    assert "calib_0000.png is not a calibration file" in err
    assert "calibrated_cameras_data.yml" in err


@pytest.mark.parametrize("name", ["ldc", "lut", "export"])
def test_broken_yaml_as_input_is_a_plain_error_not_a_traceback(name, tmp_path, capsys):
    broken = tmp_path / "notes.yml"
    broken.write_text("a: [1, 2\nb: 3\n")
    err = _error(capsys, _commands(tmp_path)[name], ["--input", str(broken)])
    assert "notes.yml is not a calibration file" in err
    assert "calibrated_cameras_data.yml" in err


def test_listing_a_photo_names_the_expected_file(tmp_path):
    photo = tmp_path / "calib_0000.png"
    photo.write_bytes(PNG_BYTES)
    with pytest.raises(ValueError, match="calib_0000.png is not a calibration file"):
        list_cameras(photo)
