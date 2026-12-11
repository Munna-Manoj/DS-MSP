"""A checked native calibration handoff keeps model estimates and diagnostics explicit."""

from dataclasses import FrozenInstanceError

import cv2
import numpy as np
import pytest

import ds_msp.opencv_calibration as interop
from ds_msp.models.kb import KannalaBrandtModel

pytestmark = pytest.mark.req("FR-INTEROP-006")


def _case():
    camera = KannalaBrandtModel(340.0, 345.0, 319.5, 239.5, 0.02, -0.003, 0.0002, 0.0)
    xy = np.mgrid[:5, :6].reshape(2, -1).T * 0.08 - 0.16
    board = np.c_[xy, np.zeros(len(xy))]
    poses = [
        (np.array([0.1, -0.15, 0.04]), np.array([-0.2, 0.1, 1.3])),
        (np.array([-0.2, 0.25, -0.07]), np.array([0.25, -0.1, 1.1])),
        (np.array([0.3, 0.1, 0.1]), np.array([-0.1, -0.2, 1.5])),
    ]
    objects = [board.copy() for _ in poses]
    images = [camera.project(board @ cv2.Rodrigues(r)[0].T + t)[0] for r, t in poses]
    return camera, objects, images, poses


def _stub_seed(monkeypatch, camera, **fit_changes):
    fit = dict(status="CONVERGED", excluded=0, fallback=None, rms_px=0.0, seed="radial_boards")
    fit.update(fit_changes)
    monkeypatch.setattr(interop, "fit_camera", lambda *a, **k: {"model": camera, "fit": fit})


def _stub_native(monkeypatch, camera, poses, images, objects, **changes):
    def native(obj, img, size, K, D, *, flags, criteria):
        assert flags == interop._native_flags()
        assert all(x.shape[0] == 1 for x in obj + img)
        assert criteria == (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-9)
        np.testing.assert_allclose(K, camera.K)
        np.testing.assert_allclose(D.ravel(), camera.distortion)
        errors = [
            camera.project(x @ cv2.Rodrigues(r)[0].T + t)[0] - u
            for x, u, (r, t) in zip(objects, images, poses)
        ]
        rms = np.sqrt(np.mean(np.sum(np.vstack(errors) ** 2, axis=1)))
        result = dict(
            rms=rms,
            K=camera.K,
            D=camera.distortion,
            rvecs=tuple(r.reshape(3, 1) for r, _ in poses),
            tvecs=tuple(t.reshape(3, 1) for _, t in poses),
        )
        result.update(changes)
        K[:] = 0  # A native output buffer may mutate without changing the seed model.
        return tuple(result[k] for k in ("rms", "K", "D", "rvecs", "tvecs"))

    monkeypatch.setattr(interop.cv2.fisheye, "calibrate", native)


def test_typed_result_checked_counts_and_mutable_opencv_copies(monkeypatch):
    camera, X, U, poses = _case()
    saved = camera.params.copy()
    _stub_seed(monkeypatch, camera)
    _stub_native(monkeypatch, camera, poses, U, X)
    result = interop.calibrateFisheye([x[None] for x in X], [u[:, None] for u in U], (640, 480))
    assert isinstance(result, interop.FisheyeCalibration)
    assert result.seed.status == "CONVERGED"
    assert result.seed.views == 3 and result.seed.points == 90
    assert result.seed.max_error < 1e-3 and result.rms < 1e-9
    assert len(result.rvecs) == len(result.tvecs) == 3
    assert all(v.shape == (3, 1) for v in result.rvecs + result.tvecs)
    with pytest.raises(FrozenInstanceError):
        result.rms = 3
    with pytest.raises(ValueError):
        result.K[0, 0] = 0
    rms, K, D, rvecs, tvecs = result.as_opencv()
    K[:] = D[:] = 0
    rvecs[0][:] = tvecs[0][:] = 0
    assert rms == result.rms and result.K[0, 0] == saved[0]
    np.testing.assert_array_equal(camera.params, saved)
    assert not np.array_equal(rvecs[0], result.rvecs[0])


@pytest.mark.parametrize(
    "change,match",
    [
        ({"status": "NO_CONVERGENCE"}, "NO_CONVERGENCE"),
        ({"excluded": 1}, "excluded"),
        ({"fallback": "focal_collapse"}, "fallback"),
        ({"rms_px": float("nan")}, "finite"),
    ],
)
def test_seed_failure_is_explicit_and_never_calls_native(monkeypatch, change, match):
    camera, X, U, _ = _case()
    _stub_seed(monkeypatch, camera, **change)
    monkeypatch.setattr(
        interop.cv2.fisheye, "calibrate", lambda *a, **k: pytest.fail("native called")
    )
    with pytest.raises(interop.FisheyeCalibrationError, match=match) as exc:
        interop.calibrateFisheye(X, U, (640, 480))
    assert exc.value.stage == "seed"


@pytest.mark.parametrize("fault", ["poses", "nonfinite", "negative_focal", "wrong_rms", "behind"])
def test_invalid_native_results_are_not_returned(monkeypatch, fault):
    camera, X, U, poses = _case()
    _stub_seed(monkeypatch, camera)
    change = {}
    if fault == "poses":
        change["rvecs"] = (np.zeros((3, 1)),)
    elif fault == "nonfinite":
        change["D"] = np.full(4, np.nan)
    elif fault == "negative_focal":
        K = camera.K.copy()
        K[0, 0] = -1
        change["K"] = K
    elif fault == "wrong_rms":
        change["rms"] = 42.0
    else:
        change["tvecs"] = tuple(np.array([0.0, 0.0, -3.0]).reshape(3, 1) for _ in poses)
    _stub_native(monkeypatch, camera, poses, U, X, **change)
    with pytest.raises(interop.FisheyeCalibrationError) as exc:
        interop.calibrateFisheye(X, U, (640, 480))
    assert exc.value.stage == "validation"


def test_native_exception_keeps_cause(monkeypatch):
    camera, X, U, _ = _case()
    _stub_seed(monkeypatch, camera)

    def fail(*a, **k):
        raise cv2.error("test native calibration failure")

    monkeypatch.setattr(interop.cv2.fisheye, "calibrate", fail)
    with pytest.raises(interop.FisheyeCalibrationError, match="Native") as exc:
        interop.calibrateFisheye(X, U, (640, 480))
    assert exc.value.stage == "native" and isinstance(exc.value.__cause__, cv2.error)


@pytest.mark.parametrize(
    "fault", ["empty", "count", "few", "nonfinite", "line", "size", "iterations", "epsilon"]
)
def test_bad_inputs_fail_before_fitting(monkeypatch, fault):
    _, X, U, _ = _case()
    size = (640, 480)
    opts = {}
    if fault == "empty":
        X, U = [], []
    elif fault == "count":
        U = U[:-1]
    elif fault == "few":
        X[0], U[0] = X[0][:5], U[0][:5]
    elif fault == "nonfinite":
        U[0][0, 0] = np.nan
    elif fault == "line":
        X[0][:, 1:] = 0
    elif fault == "size":
        size = (640.5, 480)
    elif fault == "iterations":
        opts["max_iterations"] = 0
    else:
        opts["epsilon"] = np.inf
    monkeypatch.setattr(interop, "fit_camera", lambda *a, **k: pytest.fail("fitter called"))
    with pytest.raises(ValueError):
        interop.calibrateFisheye(X, U, size, **opts)


@pytest.mark.parametrize(
    "angle,distortion", [(95.0, [0.0, 0.0, 0.0, 0.0]), (80.0, [0.2, 0.0, 0.0, 0.0])]
)
def test_unsupported_inverse_domain_is_rejected(monkeypatch, angle, distortion):
    camera, X, U, _ = _case()
    camera = KannalaBrandtModel(340.0, 345.0, 319.5, 239.5, *distortion)
    ray = np.array([[np.sin(np.deg2rad(angle)), 0.0, np.cos(np.deg2rad(angle))]])
    U[0][0] = camera.project(ray)[0][0]
    _stub_seed(monkeypatch, camera)
    monkeypatch.setattr(
        interop.cv2.fisheye, "calibrate", lambda *a, **k: pytest.fail("native called")
    )
    with pytest.raises(interop.FisheyeCalibrationError, match="domain") as exc:
        interop.calibrateFisheye(X, U, (640, 480))
    assert exc.value.stage == "domain"


def _wide_fixture():
    """Deterministic wide-angle lens and board views for blind calibration."""
    rng = np.random.default_rng(17)
    half = np.deg2rad(85.0)
    D = [0.01, -0.003, 0.0005, -0.00002]
    radius = half * (1 + sum(k * half ** (2 * i + 2) for i, k in enumerate(D)))
    camera = KannalaBrandtModel(500 / radius, 505 / radius, 511.5, 511.5, *D)
    xx, yy = np.meshgrid(np.linspace(-0.18, 0.18, 9), np.linspace(-0.13, 0.13, 7))
    board = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)]
    X, U = [], []
    for fraction in np.linspace(0, 0.98, 18):
        theta = fraction * half
        az = rng.uniform(-np.pi, np.pi)
        direction = np.array(
            [np.sin(theta) * np.cos(az), np.sin(theta) * np.sin(az), np.cos(theta)]
        )
        e1 = np.cross([0, 1, 0], direction)
        e1 /= np.linalg.norm(e1)
        rotation = (
            np.column_stack([e1, np.cross(direction, e1), direction])
            @ cv2.Rodrigues(rng.uniform(-0.25, 0.25, 3))[0]
        )
        pc = board @ rotation.T + direction * rng.uniform(0.9, 1.2)
        pixels, valid = camera.project(pc)
        angles = np.arctan2(np.linalg.norm(pc[:, :2], axis=1), pc[:, 2])
        keep = valid & (angles <= half) & (pixels >= 0).all(axis=1) & (pixels < 1024).all(axis=1)
        X.append(board[keep])
        U.append(pixels[keep])
    return camera, X, U


@pytest.mark.integration
def test_blind_wide_angle_handoff_recovers_manufactured_lens():
    truth, X, U = _wide_fixture()
    result = interop.calibrateFisheye(X, U, (1024, 1024))
    assert result.seed.points == sum(map(len, X))
    assert len(result.rvecs) == len(X)
    assert result.rms < 1e-4
    np.testing.assert_allclose(np.diag(result.K)[:2], np.diag(truth.K)[:2], rtol=1e-5)
    np.testing.assert_allclose(result.D.ravel(), truth.distortion, atol=1e-5)


def test_six_corner_views_are_preserved(monkeypatch):
    camera, X, U, poses = _case()
    keep = [0, 1, 6, 7, 12, 13]
    X, U = [x[keep] for x in X], [u[keep] for u in U]
    _stub_seed(monkeypatch, camera)
    _stub_native(monkeypatch, camera, poses, U, X)
    result = interop.calibrateFisheye(X, U, (640, 480))
    assert result.seed.views == 3 and result.seed.points == 18
    assert len(result.rvecs) == 3


@pytest.mark.parametrize("size", [None, 640, "640x480", (640,), [[640, 480]], (True, 480)])
def test_image_size_error_is_actionable(size):
    _, X, U, _ = _case()
    with pytest.raises(ValueError, match="image_size"):
        interop.calibrateFisheye(X, U, size)
