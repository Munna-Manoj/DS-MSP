"""MC-Calib's Blender ground truth is read in the OpenCV camera convention (FR-RIG-024).

``GroundTruth.yml`` ``P_i`` maps world points into the Blender camera frame (y up, looking down
-z). Read without the axis flip, the truth disagreed with MC-Calib's own calibration by 60 deg
(Scenario_2) and 180 deg (Scenario_3, Scenario_5), and the rig report printed rotation errors of
30-120 deg for a correct calibration.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from ds_msp.io.mccalib import _load_cameras, _load_groundtruth

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-RIG-024")]


def _root():
    env = os.environ.get("DSMSP_BLENDER_DIR")
    if env and os.path.isdir(env):
        return env
    repo = Path(__file__).resolve().parents[2] / "Blender_Images"
    return str(repo) if repo.is_dir() else None


def _deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


@pytest.mark.parametrize("scn", [f"Scenario_{i}" for i in range(1, 6)])
def test_ground_truth_agrees_with_mccalib_results(scn):
    root = _root()
    if root is None:
        pytest.skip("set DSMSP_BLENDER_DIR to MC-Calib's Blender_Images")
    d = Path(root) / scn
    gt = _load_groundtruth(str(d / "GroundTruth.yml"))                 # world -> camera
    mc = _load_cameras(str(d / "Results" / "calibrated_cameras_data.yml"))[0]  # camera -> world
    for c in gt:
        if c == 0:
            continue
        rel_gt = gt[c].pose @ np.linalg.inv(gt[0].pose)                # camera 0 -> camera c
        rel_mc = np.linalg.inv(mc[c].pose) @ mc[0].pose
        assert _deg(rel_gt[:3, :3].T @ rel_mc[:3, :3]) < 0.1, (scn, c)
        assert np.linalg.norm(rel_gt[:3, 3] - rel_mc[:3, 3]) < 0.01, (scn, c)
