"""'Measure my lenses' on rendered 25-camera rigs whose lens types are known.

The rigs mix standard lenses 106 to 109 degrees wide with Kannala-Brandt, Double Sphere, UCM and
EUCM fisheyes. Picking Fisheye for every lens 100 degrees or wider moved the worst camera of a rig
by 1.4 to 10.1 mm against 0.23 to 0.67 mm with the true types (S1b to S4). Set ``DSMSP_RIG25_DIR`` to the folder
that holds the scene folders (``S1b``, ``S3_moving_nonoverlap``) to run this.
"""
import os
from pathlib import Path

import pytest

from ds_msp.studio.advisor import lens_advice

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-UI-011")]

ROOT = Path(os.environ.get("DSMSP_RIG25_DIR", ""))
BOARDS = {"S1b": dict(number_x_square=6, number_y_square=6, number_board=5),
          "S3_moving_nonoverlap": dict(number_x_square=10, number_y_square=8, number_board=10)}
# (scene, camera, true lens type, type the camera has when Measure is pressed)
CASES = [("S3_moving_nonoverlap", 0, "radtan", "radtan"), ("S3_moving_nonoverlap", 21, "radtan", "radtan"),
         ("S1b", 4, "radtan", "radtan"), ("S1b", 4, "radtan", "kb"), ("S1b", 0, "kb", "radtan"),
         ("S1b", 1, "ds", "radtan"), ("S1b", 2, "ucm", "radtan"), ("S1b", 3, "eucm", "radtan")]


@pytest.mark.parametrize("scene,cam,true,start", CASES)
def test_wide_standard_lenses_are_told_from_fisheyes(scene, cam, true, start):
    folder = ROOT / scene
    if not os.environ.get("DSMSP_RIG25_DIR") or not folder.is_dir():
        pytest.skip("rendered 25-camera rigs not present (set DSMSP_RIG25_DIR)")
    values = dict(root_path=str(folder), square_size=0.2, camera_models=[start] * 25,
                  **BOARDS[scene])
    out = lens_advice(values, cam, choose=True)
    assert out["fov_h_deg"] is not None and out["fov_h_deg"] >= 100, out
    # a fisheye type keeps the extrinsics on these rigs; only a standard lens needs the standard type
    assert out["pick"] == ("radtan" if true == "radtan" else "kb"), out
