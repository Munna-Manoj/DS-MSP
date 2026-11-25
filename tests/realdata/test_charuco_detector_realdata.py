"""Real-data checks of the ChArUco detector settings (FR-CALIB-012).

**edge recall.**
On the MC-Calib fisheye sample (three 2592x1800 fisheye cameras, 7x7 ChArUco board), the
board corners that should be visible in each frame are predicted from the dataset's published
OpenCV-fisheye calibration and a pose fitted to the detected corners. Recall is the share of
predicted corners that a detector found within 5 px. Near the image edge
(radius >= 0.8 of the largest principal-point-to-image-corner distance) the measurement on
2026-11-25 over cameras 0, 2, 4 was 12/50 = 0.24 for ``standard`` and 43/50 = 0.86 for
``edge``; at radius >= 0.6 it was 790/1021 = 0.77 and 991/1021 = 0.97. The thresholds
below keep a margin under those numbers.

**refined costs no accuracy.** Each camera is calibrated (KB, generic start) from the
``standard`` and the ``refined`` detections. Measured 2026-11-26 on cameras 0, 2, 4: corners
1949/2147/2212 -> 1954/2154/2212, RMS 1.432/0.327/0.612 -> 1.348/0.328/0.615 px, median
0.261/0.223/0.185 -> 0.260/0.223/0.184 px. ``refined`` must find more corners in total and
leave each camera's RMS within 0.05 px and median within 0.02 px of ``standard``.

Dataset-gated like ``test_mccalib_calibration.py``: set
``DSMSP_MCCALIB_DIR=/path/to/2026_06_26_MC-Calib``; skips when the imagery is absent.
"""
import glob
import os
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from ds_msp.calib import calibrate
from ds_msp.detect.charuco import BoardSpec, detect_image, make_detectors
from ds_msp.models.kb import KannalaBrandtModel

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-CALIB-012")]

CAMERAS = (0, 2, 4)
_SPEC = BoardSpec(n_x=7, n_y=7, length_square=0.1, length_marker=0.075, square_size=0.1)
_NCX = _SPEC.n_x - 1
_IDS = np.arange(_NCX * (_SPEC.n_y - 1))
_X = np.column_stack([(_IDS % _NCX) * _SPEC.square_size, (_IDS // _NCX) * _SPEC.square_size,
                      np.zeros(len(_IDS))]).astype(float)


def _dataset_root():
    env = os.environ.get("DSMSP_MCCALIB_DIR")
    root = Path(env) if env else Path(__file__).resolve().parents[2] / "2026_06_26_MC-Calib"
    return root if (root / "calibration_images_0").is_dir() else None


def _reference(cam_dir):
    r = ET.parse(cam_dir / "calibration.xml").getroot()
    cm = r.find("camera_matrix")
    fx, fy, cx, cy = (float(cm.find(t).text) for t in ("fx", "fy", "ppx", "ppy"))
    D = np.array([float(r.find(f"distortion_coefficients/coeff_{i}").text) for i in range(4)])
    W, H = int(r.find("image_size/width").text), int(r.find("image_size/height").text)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), D, W, H


def _corners(detectors, gray):
    out = {}
    for board_id, ids, pts in detect_image(detectors, gray, min_corners=4):
        if board_id == 0:
            out.update({int(i): np.asarray(p, float) for i, p in zip(ids, pts)})
    return out


def _counts(cam_dir, radii):
    """``{radius: {tuned: (hits, predicted)}}`` over every usable frame of one camera."""
    K, D, W, H = _reference(cam_dir)
    dets = {t: make_detectors([_SPEC], legacy=True, detector="edge" if t else "standard")
            for t in (False, True)}
    rmax = max(np.hypot(x - K[0, 2], y - K[1, 2]) for x in (0, W) for y in (0, H))
    out = {r: {False: [0, 0], True: [0, 0]} for r in radii}
    for f in sorted(glob.glob(str(cam_dir / "*.png"))):
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:                       # a few frames in this set are truncated PNGs
            continue
        found = {t: _corners(dets[t], gray) for t in (False, True)}
        ids = sorted(set(found[False]) | set(found[True]))
        if len(ids) < 8:
            continue
        uv = np.array([found[True].get(i, found[False].get(i)) for i in ids])
        n = cv2.fisheye.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        ok, rv, tv = cv2.solvePnP(_X[ids], n, np.eye(3), None)
        if not ok:
            continue
        proj = cv2.fisheye.projectPoints(_X.reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2)
        if np.median(np.linalg.norm(proj[ids] - uv, axis=1)) > 2.0:
            continue                           # pose fit not trustworthy: skip the frame
        z = (_X @ cv2.Rodrigues(rv)[0].T + tv.ravel())[:, 2]
        inside = (z > 0) & (proj[:, 0] >= 0) & (proj[:, 0] < W) & \
            (proj[:, 1] >= 0) & (proj[:, 1] < H)
        rr = np.hypot(proj[:, 0] - K[0, 2], proj[:, 1] - K[1, 2]) / rmax
        for r in radii:
            sel = np.flatnonzero(inside & (rr >= r))
            for t in (False, True):
                out[r][t][1] += len(sel)
                out[r][t][0] += sum(1 for i in sel if i in found[t]
                                    and np.linalg.norm(found[t][i] - proj[i]) < 5.0)
    return out


@pytest.fixture(scope="module")
def recall():
    root = _dataset_root()
    if root is None:
        pytest.skip("MC-Calib imagery not present (set DSMSP_MCCALIB_DIR)")
    radii = (0.6, 0.8)
    total = {r: {False: [0, 0], True: [0, 0]} for r in radii}
    for cam in CAMERAS:
        c = _counts(root / f"calibration_images_{cam}", radii)
        for r in radii:
            for t in (False, True):
                total[r][t][0] += c[r][t][0]
                total[r][t][1] += c[r][t][1]
    return {r: {t: h / n for t, (h, n) in v.items()} | {"n": v[True][1]}
            for r, v in total.items()}


def test_edge_detector_recovers_border_corners(recall):
    edge = recall[0.8]
    assert edge["n"] >= 40, edge                 # 50 predicted edge corners when measured
    assert edge[True] >= 0.75, edge              # measured 0.86
    assert edge[False] <= 0.45, edge             # measured 0.24
    assert edge[True] - edge[False] >= 0.4, edge


def test_edge_detector_recall_over_the_outer_field(recall):
    outer = recall[0.6]
    assert outer[True] >= 0.93, outer            # measured 0.97
    assert outer[True] > outer[False], outer     # measured 0.77


def _fit(cam_dir, level):
    dets = make_detectors([_SPEC], legacy=True, detector=level)
    Xs, kps, vis, size = [], [], [], None
    for f in sorted(glob.glob(str(cam_dir / "*.png"))):
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]
        for board_id, ids, pts in detect_image(dets, gray, min_corners=6):
            if board_id == 0:
                Xs.append(_X[ids])
                kps.append(np.asarray(pts, float))
                vis.append(np.ones(len(ids), bool))
    W, H = size
    f0 = W / np.pi
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = calibrate(KannalaBrandtModel(f0, f0, W / 2, H / 2, 0, 0, 0, 0), Xs, kps, vis,
                      max_nfev=200)
    return sum(len(x) for x in Xs), r["rms_px"], r["median_px"]


def test_refined_detector_adds_corners_without_hurting_the_fit():
    root = _dataset_root()
    if root is None:
        pytest.skip("MC-Calib imagery not present (set DSMSP_MCCALIB_DIR)")
    total = {"standard": 0, "refined": 0}
    for cam in CAMERAS:
        fits = {lv: _fit(root / f"calibration_images_{cam}", lv) for lv in total}
        for lv, (n, _rms, _med) in fits.items():
            total[lv] += n
        (n_s, rms_s, med_s), (n_r, rms_r, med_r) = fits["standard"], fits["refined"]
        assert n_r >= n_s, (cam, fits)
        assert rms_r <= rms_s + 0.05, (cam, fits)             # measured at most +0.003 px
        assert med_r <= med_s + 0.02, (cam, fits)             # measured at most +0.0003 px
    assert total["refined"] > total["standard"], total        # measured 6320 vs 6308
