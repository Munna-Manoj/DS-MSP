"""Mirrored test for docs_src/rig/read_report/read_poses.py (tutorial 05)."""
import json

import numpy as np
import pytest

from docs_src.rig.read_report import read_poses
from ds_msp.core.lie import so3_exp
from ds_msp.data.observations import RigState
from ds_msp.io.mccalib import save_mccalib_cameras
from ds_msp.models import KannalaBrandtModel
from ds_msp.rig.report import _extrinsics_data

pytestmark = pytest.mark.req("NFR-DOCS-002")


def _results(tmp_path, names=None):
    T_c_ref = np.eye(4)  # camera 1, reference -> camera
    T_c_ref[:3, :3], T_c_ref[:3, 3] = so3_exp([0.0, 0.6, 0.1]), [-0.3, 0.0, 0.05]
    rig = RigState(cameras={0: KannalaBrandtModel.sample(), 1: KannalaBrandtModel.sample()},
                   T_c_g={0: np.eye(4), 1: T_c_ref}, ref_cam_id=0, object_poses={}, objects={},
                   img_size={0: (640, 480), 1: (640, 480)})
    save_mccalib_cameras(rig, str(tmp_path / "calibrated_cameras_data.yml"))
    rows = _extrinsics_data(rig, None)
    report = {"extrinsics": rows, **({"camera_names": names} if names else {})}
    (tmp_path / "calibration_report.json").write_text(json.dumps(report, default=list))
    return str(tmp_path)


def test_report_and_yaml_poses_agree(tmp_path, capsys):
    read_poses.main(_results(tmp_path))
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("cam 0: centre [+0.0000 +0.0000 +0.0000]  rot 0.00 deg  same as YAML: True")
    assert lines[1].startswith("cam 1:") and lines[1].endswith("same as YAML: True")


def test_names_each_camera_when_the_report_has_names(tmp_path, capsys):
    read_poses.main(_results(tmp_path, {"0": "front", "1": "rear"}))
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("front: centre [+0.0000 +0.0000 +0.0000]")
    assert lines[1].startswith("rear:") and lines[1].endswith("same as YAML: True")
