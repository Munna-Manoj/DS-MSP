"""Mirrored test for docs_src/rig/export/load_camera.py (tutorial 08)."""
import numpy as np
import pytest

from docs_src.rig.export import load_camera
from ds_msp.data.observations import RigState
from ds_msp.io.mccalib import save_mccalib_cameras
from ds_msp.models import KannalaBrandtModel

pytestmark = pytest.mark.req("NFR-DOCS-002")


def test_on_axis_point_lands_on_the_principal_point(tmp_path, capsys):
    cam = KannalaBrandtModel(fx=900.0, fy=900.0, cx=960.0, cy=540.0, k1=0.01, k2=-0.02, k3=0.0, k4=0.0)
    rig = RigState(cameras={0: cam, 1: cam}, T_c_g={0: np.eye(4), 1: np.eye(4)}, ref_cam_id=0,
                   object_poses={}, objects={}, img_size={0: (1920, 1080), 1: (1920, 1080)})
    save_mccalib_cameras(rig, str(tmp_path / "calibrated_cameras_data.yml"))
    load_camera.main(str(tmp_path))
    out = capsys.readouterr().out
    assert "KannalaBrandtModel(fx=900.000" in out
    assert "[0.0, 0.0, 2.0] -> (960.00, 540.00) px  valid=True" in out
