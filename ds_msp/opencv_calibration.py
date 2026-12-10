"""Checked intrinsic initialization for native OpenCV fisheye calibration.

This interface fits a KB lens with DS-MSP, then supplies its intrinsics to
``cv2.fisheye.calibrate``. OpenCV still estimates its own board poses. It does
not replace a native pose initializer or extend OpenCV's projection domain.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Sequence

import cv2
import numpy as np

from .calib.camera_seed import fit_camera
from .models.kb import KannalaBrandtModel
from .ops.pose import solve_pnp


class FisheyeCalibrationError(RuntimeError):
    """A seed, domain, native solve, or output validation failed.

    Attributes
    ----------
    stage : str
        ``seed``, ``domain``, ``native``, or ``validation``.
    seed_status : str or None
        The shared DS-MSP fitter's status, when available. A failed status is
        never replaced with a successful one based only on a small residual.
    """

    def __init__(self, message: str, *, stage: str, seed_status: str | None = None):
        super().__init__(message)
        self.stage = stage
        self.seed_status = seed_status


@dataclass(frozen=True)
class FisheyeSeedDiagnostics:
    """Diagnostics of the learned lens on every supplied board view.

    The shared fitter may use a subset during candidate selection. These pixel
    errors are independently recomputed over all input points after posing each
    view with the learned lens. No points are dropped. They describe training
    consistency, not physical calibration accuracy.
    """

    status: str
    strategy: str
    rms: float
    mean_error: float
    median_error: float
    max_error: float
    views: int
    points: int


@dataclass(frozen=True)
class FisheyeCalibration:
    """Native calibration outputs together with DS-MSP seed diagnostics.

    Attributes
    ----------
    rms : float
        Native training reprojection RMS, independently checked in pixels.
    K : ndarray, shape (3,3)
        Native zero-skew intrinsic matrix; an owned read-only copy.
    D : ndarray, shape (4,1)
        Native fisheye coefficients ``[k1,k2,k3,k4]``; read-only.
    rvecs, tvecs : tuple of ndarray, each shape (3,1)
        Read-only object-to-camera poses, one per input view. Rotation vectors
        use radians; translation uses the object-point length unit.
    seed : FisheyeSeedDiagnostics
        Checked status and all-point residuals of the DS-MSP initialization.

    Notes
    -----
    A returned result passed numerical and domain checks. Its RMS, coverage,
    and performance on independent observations still need assessment. This
    record does not certify that a physical lens has been calibrated accurately.
    """

    rms: float
    K: np.ndarray
    D: np.ndarray
    rvecs: tuple[np.ndarray, ...]
    tvecs: tuple[np.ndarray, ...]
    seed: FisheyeSeedDiagnostics

    def as_opencv(
        self,
    ) -> tuple[float, np.ndarray, np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Return ``rms, K, D, rvecs, tvecs`` with independent writable arrays."""
        return (
            self.rms,
            self.K.copy(),
            self.D.copy(),
            tuple(v.copy() for v in self.rvecs),
            tuple(v.copy() for v in self.tvecs),
        )


def _points(value, dimension: int) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 3 and a.shape[-1] == dimension and (a.shape[0] == 1 or a.shape[1] == 1):
        a = a.reshape(-1, dimension)
    if a.ndim != 2 or a.shape[1] != dimension or not np.isfinite(a).all():
        raise ValueError(
            f"Points must be finite (N,{dimension}), (N,1,{dimension}) or (1,N,{dimension}) arrays"
        )
    return np.array(a, dtype=np.float64, order="C", copy=True)


def _size(size: Sequence[int]) -> tuple[int, int]:
    if not isinstance(size, (tuple, list, np.ndarray)) or np.ndim(size) != 1:
        raise ValueError("image_size must be two positive integers (width, height)")
    if len(size) != 2 or any(
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, Real)
        or not np.isfinite(float(v))
        or v <= 0
        or not float(v).is_integer()
        for v in size
    ):
        raise ValueError("image_size must be two positive integers (width, height)")
    return int(size[0]), int(size[1])


def _native_flags() -> int:
    # OpenCV 5 moved the fisheye flag constants to the top-level namespace.
    ns = cv2.fisheye if hasattr(cv2.fisheye, "CALIB_FIX_SKEW") else cv2
    return (
        ns.CALIB_USE_INTRINSIC_GUESS
        | ns.CALIB_FIX_SKEW
        | ns.CALIB_RECOMPUTE_EXTRINSIC
        | ns.CALIB_CHECK_COND
    )


def _model(K, D, *, stage: str, seed_status: str) -> KannalaBrandtModel:
    K, D = np.asarray(K, dtype=float), np.asarray(D, dtype=float).reshape(-1)
    if (
        K.shape != (3, 3)
        or D.shape != (4,)
        or not np.isfinite(K).all()
        or not np.isfinite(D).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
    ):
        raise FisheyeCalibrationError(
            "Calibration must have finite positive focal lengths "
            "and four finite fisheye coefficients",
            stage=stage,
            seed_status=seed_status,
        )
    expected = np.array([[K[0, 0], 0.0, K[0, 2]], [0.0, K[1, 1], K[1, 2]], [0.0, 0.0, 1.0]])
    if not np.array_equal(K, expected):
        raise FisheyeCalibrationError(
            "Calibration must have canonical zero-skew K", stage=stage, seed_status=seed_status
        )
    return KannalaBrandtModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], *D)


def _native_domain(
    model: KannalaBrandtModel, pixels: np.ndarray, *, stage: str, seed_status: str
) -> None:
    rays, valid = model.unproject(pixels)
    radius = np.linalg.norm((pixels - model.K[:2, 2]) / np.diag(model.K)[:2], axis=1)
    # Native inverse clips distorted radius at pi/2 before solving the polynomial.
    # Its normalized perspective plane also cannot retain rays behind the camera.
    if (
        not np.all(valid)
        or not np.isfinite(rays).all()
        or np.any(rays[:, 2] <= 1e-12)
        or np.any(radius > np.pi / 2)
    ):
        raise FisheyeCalibrationError(
            "Pixels exceed the native fisheye inverse domain; "
            "use DS-MSP model-aware calibration for these rays",
            stage=stage,
            seed_status=seed_status,
        )
    try:
        native = cv2.fisheye.undistortPoints(
            pixels.reshape(-1, 1, 2), model.K, model.distortion
        ).reshape(-1, 2)
    except cv2.error as exc:
        raise FisheyeCalibrationError(
            "Native fisheye inverse domain check failed", stage=stage, seed_status=seed_status
        ) from exc
    expected = rays[:, :2] / rays[:, 2:]
    if not np.isfinite(native).all() or not np.allclose(native, expected, rtol=1e-6, atol=1e-7):
        raise FisheyeCalibrationError(
            "Native inverse disagrees with the KB inverse domain",
            stage=stage,
            seed_status=seed_status,
        )


def _project(
    model: KannalaBrandtModel,
    points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    *,
    stage: str,
    seed_status: str,
) -> np.ndarray:
    if (
        rvec.shape != (3, 1)
        or tvec.shape != (3, 1)
        or not np.isfinite(rvec).all()
        or not np.isfinite(tvec).all()
    ):
        raise FisheyeCalibrationError(
            "Calibration returned an invalid pose", stage=stage, seed_status=seed_status
        )
    camera_points = points @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
    pixels, valid = model.project(camera_points)
    if not np.all(valid) or not np.isfinite(pixels).all() or np.any(camera_points[:, 2] <= 0):
        raise FisheyeCalibrationError(
            "Calibration pose leaves the native forward domain",
            stage=stage,
            seed_status=seed_status,
        )
    return pixels


def _readonly(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True).reshape(shape)
    result.setflags(write=False)
    return result


def calibrateFisheye(
    objectPoints: Sequence[np.ndarray],
    imagePoints: Sequence[np.ndarray],
    image_size: Sequence[int],
    *,
    max_iterations: int = 100,
    epsilon: float = 1e-9,
) -> FisheyeCalibration:
    """Estimate KB intrinsics with DS-MSP, then refine them in native OpenCV.

    Parameters
    ----------
    objectPoints : sequence of ndarray
        One planar calibration board per view, at least three views and six
        non-collinear points per view. Each array may be (N,3), (N,1,3), or
        (1,N,3). Points use a consistent length unit.
    imagePoints : sequence of ndarray
        Corresponding finite pixel arrays with the same view and point counts,
        shaped (N,2), (N,1,2), or (1,N,2). No points are silently filtered.
    image_size : pair of int
        Image width and height. No prior intrinsics, poses, or FOV are required.
    max_iterations : int, default=100
        Positive native OpenCV iteration limit. Does not change the DS-MSP
        shared fitter's configuration, which retains its tested defaults.
    epsilon : float, default=1e-9
        Positive finite native termination tolerance.

    Returns
    -------
    result : FisheyeCalibration
        Checked native outputs and the learned seed's diagnostics. Call
        ``result.as_opencv()`` for writable copies of the usual five outputs.

    Raises
    ------
    ValueError
        The inputs or iteration controls are invalid.
    FisheyeCalibrationError
        The shared fit did not converge, excluded observations, selected a
        fallback, could not cover every input view, exceeded native domain
        limits, or produced inconsistent native output. Native errors are
        preserved as the exception cause.

    Notes
    -----
    The shared DS-MSP stage fits intrinsics and poses; it is not a cheap focal
    guess. Native flags are deliberately fixed to USE_INTRINSIC_GUESS,
    FIX_SKEW, RECOMPUTE_EXTRINSIC, and CHECK_COND. Caller-fixed intrinsics and
    pose injection are not supported. Condition checks are never disabled.
    Native projection/inversion limitations remain: this is not a general
    full-sphere calibration backend. Neither this wrapper nor a small training
    residual establishes physical accuracy on a real camera.
    """
    width, height = _size(image_size)
    if (
        isinstance(max_iterations, (bool, np.bool_))
        or not isinstance(max_iterations, Integral)
        or max_iterations <= 0
    ):
        raise ValueError("max_iterations must be a positive integer")
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, Real)
        or not np.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("epsilon must be positive and finite")
    X, U = [_points(x, 3) for x in objectPoints], [_points(u, 2) for u in imagePoints]
    if len(X) < 3 or len(X) != len(U):
        raise ValueError("Provide matching object/image points for at least three views")
    for x, u in zip(X, U):
        if len(x) < 6 or len(x) != len(u):
            raise ValueError("Each view needs at least six matching object/image points")
        if np.linalg.matrix_rank(x - x.mean(axis=0)) != 2:
            raise ValueError("Each view must contain non-collinear planar board points")
    try:
        seed = fit_camera(KannalaBrandtModel, X, U, None, width, height)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        raise FisheyeCalibrationError("DS-MSP intrinsic seed failed", stage="seed") from exc
    fit = seed["fit"]
    status = fit.get("status")
    if status != "CONVERGED":
        raise FisheyeCalibrationError(
            f"DS-MSP intrinsic seed status is {status}", stage="seed", seed_status=status
        )
    if fit.get("excluded") != 0:
        raise FisheyeCalibrationError(
            "DS-MSP intrinsic seed excluded observations", stage="seed", seed_status=status
        )
    if fit.get("fallback") is not None:
        raise FisheyeCalibrationError(
            "DS-MSP intrinsic seed selected a fallback", stage="seed", seed_status=status
        )
    if fit.get("rms_px") is None or not np.isfinite(fit["rms_px"]) or fit["rms_px"] < 0:
        raise FisheyeCalibrationError(
            "DS-MSP intrinsic seed has no finite error statistic", stage="seed", seed_status=status
        )
    camera = seed["model"]
    if type(camera) is not KannalaBrandtModel:
        raise FisheyeCalibrationError(
            "DS-MSP seed did not return a native KB model", stage="seed", seed_status=status
        )
    camera = _model(camera.K, camera.distortion, stage="seed", seed_status=status)
    errors = []
    for x, u in zip(X, U):
        _native_domain(camera, u, stage="domain", seed_status=status)
        try:
            success, rv, tv = solve_pnp(camera, x, u)
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            raise FisheyeCalibrationError(
                "DS-MSP seed could not pose every view", stage="seed", seed_status=status
            ) from exc
        if not success:
            raise FisheyeCalibrationError(
                "DS-MSP seed could not pose every view", stage="seed", seed_status=status
            )
        pred = _project(
            camera,
            x,
            np.asarray(rv).reshape(3, 1),
            np.asarray(tv).reshape(3, 1),
            stage="domain",
            seed_status=status,
        )
        errors.extend(np.linalg.norm(pred - u, axis=1))
    errors = np.asarray(errors)
    if not np.isfinite(errors).all() or not np.isfinite(np.mean(errors**2)):
        raise FisheyeCalibrationError(
            "DS-MSP seed has nonfinite all-point residuals", stage="seed", seed_status=status
        )
    diagnostics = FisheyeSeedDiagnostics(
        status,
        fit.get("seed", "unknown"),
        float(np.sqrt(np.mean(errors**2))),
        float(errors.mean()),
        float(np.median(errors)),
        float(errors.max()),
        len(X),
        len(errors),
    )
    try:
        rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            [x.reshape(1, -1, 3) for x in X],
            [u.reshape(1, -1, 2) for u in U],
            (width, height),
            camera.K.copy(),
            camera.distortion.copy(),
            flags=_native_flags(),
            criteria=(
                cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                int(max_iterations),
                float(epsilon),
            ),
        )
    except cv2.error as exc:
        raise FisheyeCalibrationError(
            "Native OpenCV fisheye calibration failed", stage="native", seed_status=status
        ) from exc
    if not np.isfinite(rms) or rms < 0 or len(rvecs) != len(X) or len(tvecs) != len(X):
        raise FisheyeCalibrationError(
            "Native calibration returned incomplete or nonfinite results",
            stage="validation",
            seed_status=status,
        )
    camera = _model(K, D, stage="validation", seed_status=status)
    errors = []
    out_rvecs, out_tvecs = [], []
    for x, u, rv, tv in zip(X, U, rvecs, tvecs):
        rv, tv = np.asarray(rv), np.asarray(tv)
        if rv.size != 3 or tv.size != 3:
            raise FisheyeCalibrationError(
                "Native calibration returned an invalid pose",
                stage="validation",
                seed_status=status,
            )
        rv, tv = rv.reshape(3, 1), tv.reshape(3, 1)
        _native_domain(camera, u, stage="validation", seed_status=status)
        pred = _project(camera, x, rv, tv, stage="validation", seed_status=status)
        native = cv2.fisheye.projectPoints(x.reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2)
        if not np.isfinite(native).all() or not np.allclose(pred, native, rtol=1e-9, atol=1e-6):
            raise FisheyeCalibrationError(
                "Native projection disagrees with the checked KB model",
                stage="validation",
                seed_status=status,
            )
        errors.extend(np.linalg.norm(pred - u, axis=1))
        out_rvecs.append(_readonly(rv, (3, 1)))
        out_tvecs.append(_readonly(tv, (3, 1)))
    actual_rms = float(np.sqrt(np.mean(np.asarray(errors) ** 2)))
    if not np.isfinite(actual_rms) or not np.isclose(rms, actual_rms, rtol=1e-6, atol=1e-7):
        raise FisheyeCalibrationError(
            "Native RMS disagrees with all-point reprojection error",
            stage="validation",
            seed_status=status,
        )
    return FisheyeCalibration(
        float(rms),
        _readonly(K, (3, 3)),
        _readonly(D, (4, 1)),
        tuple(out_rvecs),
        tuple(out_tvecs),
        diagnostics,
    )
