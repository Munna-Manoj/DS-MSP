"""Real-data check that each rig camera is seeded with its true lens (FR-CALIB-010, FR-RIG-001).

The MC-Calib Blender ``Scenario_2`` rig (also the Studio guides' 5-camera sample) has five
radial-tangential cameras with non-square pixels (``fx`` about 1579, ``fy`` about 2105, so
``fy / fx = 1.33``) and a horizontal field of view of about 60 degrees. The radial seed assumes
square pixels (Tsai 1987). On some subsets of these views it settled in a lens of 31 to 49 degrees
at a 0.17 to 0.61 px median, which the 5 px seed check passed, so it was kept although the pinhole
seed reaches about 0.04 px. The seed with the lower median on the same views is now kept.

The subsets below are the ones where the radial seed alone was measured wrong (with OpenCV
5.0 detection); the assertion is on the kept seed only, so it does not depend on which subsets
trip the radial seed with another detector build.

Dataset-gated: set ``DSMSP_BLENDER_DIR`` to MC-Calib's ``Blender_Images`` directory, or place
one at the repo root. Skipped when absent.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from ds_msp.calib.camera_seed import fit_camera
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig.calib_param import _reconstruct, load_config
from ds_msp.rig.calibrate import _board_views, _fit_one_camera

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-CALIB-010", "FR-RIG-001")]

_CFG = """%YAML:1.0
number_x_square: 5
number_y_square: 5
square_size: 0.192
number_camera: 5
camera_models: [ "radtan", "radtan", "radtan", "radtan", "radtan" ]
root_path: "{root}"
verbose: "false"
"""
#: ``(camera, views, first view)``: every ``len // views``-th board view from ``first``, where
#: the radial seed alone gave 45, 36, 46, 45 and 31 degrees.
SUBSETS = [(0, 4, 0), (1, 4, 1), (2, 8, 2), (3, 4, 0), (4, 4, 2)]
FOV_DEG = 60.0
#: Four views with little tilt pin the focal down to a few percent (62.5 degrees measured for
#: camera 4); the wrong lenses were 11 degrees or more off.
FEW_VIEWS_TOL_DEG = 4.0


def _images():
    env = os.environ.get("DSMSP_BLENDER_DIR")
    root = Path(env) if env else Path(__file__).resolve().parents[2] / "Blender_Images"
    images = root / "Scenario_2" / "Images"
    return images if (images / "Cam_001").is_dir() else None


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    images = _images()
    if images is None:
        pytest.skip("Blender_Images/Scenario_2 not present (set DSMSP_BLENDER_DIR)")
    cfg_path = tmp_path_factory.mktemp("rig_seed") / "calib_param.yml"
    cfg_path.write_text(_CFG.format(root=images))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        objects, obs, img_size = _reconstruct(load_config(str(cfg_path)))
    return {o.object_id: o for o in objects}, obs, img_size


def _hfov_deg(model, w, h):
    rays, _ = model.unproject(np.array([[0.0, (h - 1) / 2.0], [w - 1.0, (h - 1) / 2.0]]))
    rays = np.asarray(rays, float)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip(rays[0] @ rays[1], -1.0, 1.0))))


@pytest.mark.parametrize("cam", range(5))
def test_rig_camera_seed_is_its_lens(rig, cam):
    objs, obs, img_size = rig
    w, h = img_size[cam]
    res = _fit_one_camera(RadTanModel, objs, [o for o in obs if o.cam_id == cam], w, h, None,
                          "soft_l1", 1.0, 150)
    assert res["fit"]["fallback"] is None
    assert abs(_hfov_deg(res["model"], w, h) - FOV_DEG) < 1.5, res["model"].params
    assert res["fit"]["rms_px"] < 0.1, res["fit"]


@pytest.mark.parametrize("cam,views,first", SUBSETS)
def test_rig_camera_seed_on_few_views_is_its_lens(rig, cam, views, first):
    objs, obs, img_size = rig
    w, h = img_size[cam]
    points, pixels, _ = _board_views(objs, [o for o in obs if o.cam_id == cam])
    pick = list(range(first, len(points), max(1, len(points) // views)))[:views]
    res = fit_camera(RadTanModel, [points[i] for i in pick], [pixels[i] for i in pick], None, w, h)
    assert abs(_hfov_deg(res["model"], w, h) - FOV_DEG) < FEW_VIEWS_TOL_DEG, (res["model"].params,
                                                                            res["fit"])
    scores = res["fit"].get("seed_median_px") or {}
    assert min(scores.values(), default=res["fit"]["rms_px"]) < 0.1, res["fit"]
