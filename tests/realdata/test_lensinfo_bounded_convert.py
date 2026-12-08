"""Real-data check that a lensinfo conversion reaches the bounded optimum (FR-ADAPT-003).

Converting the docs' one-camera Kannala-Brandt lens to EUCM leaves EUCM's valid range (the
unbounded solve takes ``alpha`` to about 3), so the converter re-solves with bounds. The
Jacobian-scaled bounded solve stopped 0.28% above the bounded optimum, with ``alpha`` held at 1,
even at 3000 evaluations. The reference here is the solve on the active face itself: ``alpha``
pinned at its bound and every other parameter free, on the converter's own objective.

Dataset-gated: skipped when the MC-Calib sample is absent (``DSMSP_MCCALIB_DIR``, expecting
``calibration_images_0/*.png``; 7x7 legacy ChArUco, 0.1 m squares).
"""

import glob
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.optimize import least_squares

import ds_msp.adapt.lensinfo as convert_mod
from ds_msp.calib.config import BoardConfig, CalibConfig, build_board
from ds_msp.calib.single_camera import calibrate_camera
from ds_msp.io.lensinfo import build_lensinfo
from ds_msp.models.eucm import EUCMModel

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-ADAPT-003")]


def _mccalib_images():
    env = os.environ.get("DSMSP_MCCALIB_DIR")
    root = Path(env) if env else Path(__file__).resolve().parents[2] / "2026_06_26_MC-Calib"
    return sorted(glob.glob(str(root / "calibration_images_0" / "*.png")))


class _Detected:
    def __init__(self, obs):
        self._obs = obs

    def detect(self, image_paths, progress_cb=None):
        return self._obs


def test_kb_to_eucm_reaches_the_bounded_optimum(monkeypatch):
    files = _mccalib_images()
    if not files:
        pytest.skip("MC-Calib imagery not present (set DSMSP_MCCALIB_DIR)")
    board = build_board(CalibConfig(board=BoardConfig(
        type="charuco", rows=6, cols=6, square_size=0.1, legacy=True)))
    obs = board.detect(files)
    h, w = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE).shape
    res = calibrate_camera(_Detected(obs), files, "kb", w, h)
    blob = build_lensinfo(res["model"], res["X_world_list"], res["visibility_list"],
                          res["poses"], w, h)

    calls = []
    real = convert_mod.least_squares

    def spy(fun, x0, **kw):
        out = real(fun, x0, **kw)
        calls.append((fun, x0, kw, out))
        return out

    monkeypatch.setattr(convert_mod, "least_squares", spy)
    _model, stats = convert_mod.convert_from_lensinfo(blob, "eucm")
    monkeypatch.setattr(convert_mod, "least_squares", real)

    fun, _x0, kw, unbounded = calls[0]
    assert "bounds" not in kw
    lb, ub = EUCMModel.param_bounds()
    npi = len(lb)
    x = unbounded.x.copy()
    assert x[4] > ub[4], "the unbounded solve no longer leaves EUCM's range; test needs a new case"
    pinned = {i: float(np.clip(x[i], lb[i], ub[i])) for i in range(npi)
              if not lb[i] <= x[i] <= ub[i]}
    free = [i for i in range(len(x)) if i not in pinned]

    def on_face(y):
        z = x.copy()
        z[free] = y
        for i, v in pinned.items():
            z[i] = v
        return fun(z)

    face = least_squares(on_face, x[free], jac_sparsity=kw["jac_sparsity"].tocsc()[:, free],
                         method="trf", x_scale="jac", max_nfev=200)
    z = x.copy()
    z[free] = face.x
    for i, v in pinned.items():
        z[i] = v
    assert np.all(z[:npi] >= lb) and np.all(z[:npi] <= ub)
    best_bounded = min(c[3].cost for c in calls if "bounds" in c[2])
    assert best_bounded <= face.cost * (1 + 1e-4), (best_bounded, face.cost)
    assert stats["at_bounds"] and stats["at_bounds"][0]["param"] == "alpha"
