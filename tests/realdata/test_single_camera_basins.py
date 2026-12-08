"""Real-data check that single-camera calibration lands in the right basin (FR-CALIB-001).

``calibrate_camera`` used to seed from a pinhole ``K`` that is degenerate on one planar board
(``f = W``). On the MC-Calib fisheye camera 0 with tuned ChArUco detection, Kannala-Brandt then
refined to a median of 10.4 px with ``k4 = -1`` on its bound. Seeded like a rig camera, it
reaches 0.29 px.

Dataset-gated: skipped when the MC-Calib sample is absent (``DSMSP_MCCALIB_DIR``, expecting
``calibration_images_0/*.png``; 7x7 legacy ChArUco, 0.1 m squares, 0.075 m markers).
"""

import glob
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from ds_msp.calib.config import BoardConfig, CalibConfig, build_board
from ds_msp.calib.single_camera import calibrate_camera

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-CALIB-001")]


def _mccalib_images():
    env = os.environ.get("DSMSP_MCCALIB_DIR")
    root = Path(env) if env else Path(__file__).resolve().parents[2] / "2026_06_26_MC-Calib"
    return sorted(glob.glob(str(root / "calibration_images_0" / "*.png")))


class _Detected:
    """A board whose detections were computed once, so each model refits the same corners."""

    def __init__(self, obs):
        self._obs = obs

    def detect(self, image_paths, progress_cb=None):
        return self._obs


@pytest.fixture(scope="module")
def tuned_detections():
    files = _mccalib_images()
    if not files:
        pytest.skip("MC-Calib imagery not present (set DSMSP_MCCALIB_DIR)")
    board = build_board(CalibConfig(board=BoardConfig(
        type="charuco", rows=6, cols=6, square_size=0.1, length_marker=0.075,
        legacy=True, tuned=True)))
    obs = board.detect(files)
    h, w = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE).shape
    return "mccalib", _Detected(obs), files, w, h


def test_kb_tuned_detection_does_not_diverge(tuned_detections):
    name, board, files, w, h = tuned_detections
    res = calibrate_camera(board, files, "kb", w, h)
    k = np.asarray(res["model"].params)[4:]
    assert res["median_px"] < 0.5, (name, res["median_px"])
    assert res["mean_px"] < 0.7, (name, res["mean_px"])
    assert np.all(np.abs(k) < 0.9), (name, k)


def test_ds_never_worse_than_the_ucm_it_contains(tuned_detections):
    """Double Sphere with ``xi = 0`` is UCM, so a DS fit in the right basin is no worse than UCM."""
    name, board, files, w, h = tuned_detections
    ds = calibrate_camera(board, files, "ds", w, h)
    ucm = calibrate_camera(board, files, "ucm", w, h)
    assert ds["median_px"] <= ucm["median_px"] + 0.02, (name, ds["median_px"], ucm["median_px"])
    assert ds["mean_px"] <= ucm["mean_px"] + 0.02, (name, ds["mean_px"], ucm["mean_px"])


@pytest.fixture(scope="module")
def docs_detections():
    """The docs' one-camera config: refined ChArUco detector (the default), legacy board."""
    files = _mccalib_images()
    if not files:
        pytest.skip("MC-Calib imagery not present (set DSMSP_MCCALIB_DIR)")
    board = build_board(CalibConfig(board=BoardConfig(
        type="charuco", rows=6, cols=6, square_size=0.1, legacy=True)))
    obs = board.detect(files)
    h, w = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE).shape
    return _Detected(obs), files, w, h


#: ``ds-msp-calibrate``'s bundle-adjustment settings from the shipped config template.
_CLI_DEFAULTS = dict(robust="cauchy", robust_scale="auto", gnc=False, multi_start=True,
                     n_restarts=4, seed=0, max_nfev=200)


def test_cli_multistart_keeps_the_lower_cost_kb_fit(docs_detections):
    """With the CLI's multi-start, a restart used to win the screen on its median alone: KB
    median 0.264 px but mean 0.547 px and RMS 1.29 px, against 0.287 / 0.371 / 0.506 px for the
    fit the robust cost prefers. The screen now ranks by that cost."""
    board, files, w, h = docs_detections
    res = calibrate_camera(board, files, "kb", w, h, **_CLI_DEFAULTS)
    assert res["n_obs"] == 1954, res["n_obs"]
    assert res["rms_px"] < 0.6, (res["median_px"], res["mean_px"], res["rms_px"])
    assert res["mean_px"] < 0.45, (res["median_px"], res["mean_px"], res["rms_px"])
    assert res["median_px"] < 0.35, res["median_px"]


def test_cli_multistart_ds_never_worse_than_ucm(docs_detections):
    """Double Sphere at ``xi = 0`` is UCM, so with the CLI's settings its fit must be no worse
    than UCM's in RMS and mean (it was 7.93 px RMS against UCM's 7.51 px when the screen ranked
    restarts by median)."""
    board, files, w, h = docs_detections
    ds = calibrate_camera(board, files, "ds", w, h, **_CLI_DEFAULTS)
    ucm = calibrate_camera(board, files, "ucm", w, h, **_CLI_DEFAULTS)
    assert ds["rms_px"] <= ucm["rms_px"] + 0.02, (ds["rms_px"], ucm["rms_px"])
    assert ds["mean_px"] <= ucm["mean_px"] + 0.02, (ds["mean_px"], ucm["mean_px"])
