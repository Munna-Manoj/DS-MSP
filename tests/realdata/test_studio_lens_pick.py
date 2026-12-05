"""'Measure my lenses' on rendered 25-camera rigs whose lens types are known.

The rigs mix standard lenses 106 to 109 degrees wide with Kannala-Brandt, Double Sphere, UCM and
EUCM fisheyes. Picking Fisheye for every lens 100 degrees or wider moved the worst camera of a rig
by 1.3 to 10 mm against 0.2 to 0.7 mm with the true types. Set ``DSMSP_RIG25_DIR`` to the folder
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
# (scene, camera, true lens type)
CASES = [("S3_moving_nonoverlap", 0, "radtan"), ("S3_moving_nonoverlap", 21, "radtan"),
         ("S1b", 4, "radtan"), ("S1b", 0, "kb"), ("S1b", 1, "ds"), ("S1b", 2, "ucm"),
         ("S1b", 3, "eucm")]


@pytest.mark.parametrize("scene,cam,true", CASES)
def test_wide_standard_lenses_are_told_from_fisheyes(scene, cam, true):
    folder = ROOT / scene
    if not os.environ.get("DSMSP_RIG25_DIR") or not folder.is_dir():
        pytest.skip("rendered 25-camera rigs not present (set DSMSP_RIG25_DIR)")
    values = dict(root_path=str(folder), square_size=0.2, camera_models=["radtan"] * 25,
                  **BOARDS[scene])
    out = lens_advice(values, cam)
    assert out["fov_h_deg"] is not None and out["fov_h_deg"] >= 100, out
    # a fisheye type keeps the extrinsics on these rigs; only a standard lens needs the standard type
    assert out["pick"] == ("radtan" if true == "radtan" else "kb"), out
