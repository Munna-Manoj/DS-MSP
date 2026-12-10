"""OpenCV-shaped operations for any DS-MSP camera model.

Pass ``model=your_camera`` to use the camera's projection and unprojection
contract. Existing positional ``K, D`` calls retain their Double Sphere meaning:
``D=[xi, alpha]``. These coefficients must not be passed to native OpenCV as
fisheye or RadTan distortion. See the [interoperability guide](../reference/cv.md)
for supported operations, data conventions, and compatibility limits.
"""
from __future__ import annotations

from typing import Literal, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from .core.contracts import CameraModel
from .core.pinhole import balanced_pinhole_K
from .models.double_sphere import DoubleSphereModel
from .ops.pose import solve_pnp
from .opencv_calibration import (
    FisheyeCalibration as FisheyeCalibration,
    FisheyeCalibrationError as FisheyeCalibrationError,
    FisheyeSeedDiagnostics as FisheyeSeedDiagnostics,
    calibrateFisheye as calibrateFisheye,
)


OpenCVFamily = Literal["fisheye", "pinhole"]


class OpenCVParameters(NamedTuple):
    """Native calibration and its required distortion-family label.

    ``K`` and ``D`` are independent array copies. Tuple unpacking is also
    supported: ``K, D, family = toOpenCV(model)``.
    """

    K: np.ndarray
    D: np.ndarray
    family: OpenCVFamily


def _camera(K, D, model):
    if model is not None:
        if K is not None or D is not None:
            raise ValueError("Pass model or legacy K and D, not both")
        return model
    if K is None or D is None:
        raise ValueError("Pass model=CameraModel or legacy Double Sphere K and D")
    K, D = np.asarray(K, float), np.asarray(D, float).ravel()
    if K.shape != (3, 3) or D.size < 2:
        raise ValueError("Legacy Double Sphere calls need K (3,3) and D=[xi, alpha]")
    if not np.isfinite(K).all() or not np.isfinite(D[:2]).all():
        raise ValueError("Legacy K and Double Sphere coefficients must be finite")
    return DoubleSphereModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], D[0], D[1])


def _points(value, dim):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 1 and value.shape == (dim,):
        return value.reshape(1, dim)
    if value.ndim == 2 and value.shape[1] == dim:
        return value
    if value.ndim == 3 and value.shape[2] == dim and (
            value.shape[0] == 1 or value.shape[1] == 1):
        return value.reshape(-1, dim)
    raise ValueError(f"Expected (N,{dim}), (N,1,{dim}), or (1,N,{dim}) points")


def _matrix(value, default=None):
    value = np.asarray(default if value is None else value, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError("Expected a finite (3,3) matrix")
    return value


def _projection_matrix(value, default=None):
    """OpenCV uses only the leading three columns of a rectification P."""
    value = np.asarray(default if value is None else value, dtype=np.float64)
    if value.shape not in ((3, 3), (3, 4)) or not np.isfinite(value).all():
        raise ValueError("P must be a finite (3,3) or (3,4) matrix")
    return value[:, :3]


def _vector(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape not in ((3,), (3, 1), (1, 3)) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite three-element vector")
    return value.reshape(3)


def _size(value):
    value = np.asarray(value)
    if value.shape != (2,) or not np.issubdtype(value.dtype, np.number):
        raise ValueError("Provide size=(width, height)")
    w, h = value
    if not np.isfinite(value).all() or w <= 0 or h <= 0 or int(w) != w or int(h) != h:
        raise ValueError("Image width and height must be positive integers")
    return int(w), int(h)


def _pixels(uv, valid, explicit_model):
    uv = np.array(uv, dtype=np.float64, copy=True)
    if explicit_model:
        good = np.asarray(valid, bool) & np.isfinite(uv).all(axis=-1)
        uv[~good] = np.nan
    return uv.reshape(-1, 1, 2)


def projectPoints(objectPoints: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
                  K: Optional[np.ndarray] = None, D: Optional[np.ndarray] = None,
                  alpha: float = 0.0, jacobian: Optional[np.ndarray] = None,
                  *, model: Optional[CameraModel] = None
                  ) -> Tuple[np.ndarray, None]:
    """Transform object points and project them through the supplied camera.

    Parameters
    ----------
    objectPoints : ndarray, shape (N,3), (N,1,3), or (1,N,3)
        Object-frame positions in consistent length units.
    rvec : ndarray, shape (3,) or (3,1)
        Object-to-camera Rodrigues rotation vector, radians.
    tvec : ndarray, shape (3,) or (3,1)
        Object-to-camera translation: ``X_camera = R @ X_object + t``.
    K, D : ndarray, optional
        Legacy Double Sphere intrinsics and ``[xi, alpha]``; omit with ``model``.
    alpha : float, default=0.0
        Legacy skew argument. Ignored for legacy calls; nonzero values with
        ``model`` are rejected because skew belongs to the camera contract.
    jacobian : ndarray, optional
        Legacy output argument. No OpenCV-layout Jacobian is computed.
        With ``model``, a supplied output buffer is rejected.
    model : CameraModel, optional
        Any camera implementing ``project``; no registry lookup is performed.

    Returns
    -------
    imagePoints : ndarray, shape (N,1,2)
        Pixel coordinates. With ``model``, invalid rows are NaN. Legacy calls
        retain the model's zero fallback. Check finite rows before OpenCV use.
    jacobian : None
        Use ``model.project_jacobian`` for DS-MSP's documented derivative layout.
    """
    camera = _camera(K, D, model)
    if model is not None and (alpha != 0 or jacobian is not None):
        raise ValueError("model projection does not support alpha skew or a jacobian buffer")
    points = _points(objectPoints, 3)
    rotation = cv2.Rodrigues(_vector(rvec, "rvec"))[0]
    transformed = points @ rotation.T + _vector(tvec, "tvec")
    uv, valid = camera.project(transformed)
    return _pixels(uv, valid, model is not None), None


def undistortPoints(distorted: np.ndarray, K: Optional[np.ndarray] = None,
                    D: Optional[np.ndarray] = None, R: Optional[np.ndarray] = None,
                    P: Optional[np.ndarray] = None, *, model: Optional[CameraModel] = None
                    ) -> np.ndarray:
    """Convert camera pixels to a rectified pinhole plane.

    Parameters
    ----------
    distorted : ndarray, shape (N,2), (N,1,2), or (1,N,2)
        Source pixels. A pixel gives a ray, not a 3D position or depth.
    K, D : ndarray, optional
        Legacy Double Sphere intrinsics and ``[xi, alpha]``; omit with ``model``.
    R : ndarray, shape (3,3), optional
        Source-to-rectified rotation; identity by default.
    P : ndarray, shape (3,3) or (3,4), optional
        Rectified camera matrix. Omit for normalized ``(x/z,y/z)`` coordinates.
        A fourth column is ignored, as in OpenCV; pixel rays have no depth.
    model : CameraModel, optional
        Source camera implementing ``unproject``.

    Returns
    -------
    points : ndarray, shape (N,1,2)
        Normalized coordinates, or pixels through ``P``. With ``model``, failed
        inverse rows and rays at/behind the rectified plane (z <= 1e-12) become
        NaN. Use ``model.unproject`` to retain full-sphere bearings and masks.
        Legacy calls retain their unmasked normalized-plane behavior.
    """
    camera = _camera(K, D, model)
    rays, valid = camera.unproject(_points(distorted, 2))
    rays = rays @ _matrix(R, np.eye(3)).T
    if model is None:
        normalized = rays / (rays[:, 2:3] + 1e-10)
        uv = normalized[:, :2]
        if P is not None:
            P = _projection_matrix(P)
            uv = uv * np.diag(P)[:2] + P[:2, 2]
    else:
        valid = valid & np.isfinite(rays).all(axis=-1) & (rays[:, 2] > 1e-12)
        mapped = rays @ _projection_matrix(P, np.eye(3)).T
        valid &= np.isfinite(mapped).all(axis=-1) & (np.abs(mapped[:, 2]) > 1e-12)
        uv = np.zeros((len(rays), 2))
        np.divide(mapped[:, :2], mapped[:, 2:3], out=uv, where=valid[:, None])
    return _pixels(uv, valid, model is not None)


def distortPoints(undistorted: np.ndarray, K: Optional[np.ndarray] = None,
                  D: Optional[np.ndarray] = None, alpha: float = 0.0,
                  *, model: Optional[CameraModel] = None) -> np.ndarray:
    """Project normalized pinhole coordinates through a camera model.

    Parameters
    ----------
    undistorted : ndarray, shape (N,2), (N,1,2), or (1,N,2)
        Normalized ``(x,y)`` coordinates, lifted to rays ``(x,y,1)``. These
        are not pixel coordinates from an arbitrary rectified image.
    K, D : ndarray, optional
        Legacy Double Sphere intrinsics and ``[xi, alpha]``; omit with ``model``.
    alpha : float, default=0.0
        Ignored for legacy calls; nonzero skew is rejected with ``model``.
    model : CameraModel, optional
        Destination camera implementing ``project``.

    Returns
    -------
    pixels : ndarray, shape (N,1,2)
        Distorted pixels. Invalid rows are NaN with ``model``; legacy calls
        retain the zero fallback.
    """
    camera = _camera(K, D, model)
    if model is not None and alpha != 0:
        raise ValueError("model projection does not support alpha skew")
    points = _points(undistorted, 2)
    uv, valid = camera.project(np.column_stack([points, np.ones(len(points))]))
    return _pixels(uv, valid, model is not None)


def initUndistortRectifyMap(K: Optional[np.ndarray] = None, D: Optional[np.ndarray] = None,
                            R: Optional[np.ndarray] = None, P: Optional[np.ndarray] = None,
                            size: Optional[Tuple[int, int]] = None,
                            m1type: int = cv2.CV_32FC1, *, model: Optional[CameraModel] = None
                            ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build backward maps consumable by ``cv2.remap``.

    Parameters
    ----------
    K, D : ndarray, optional
        Legacy Double Sphere source intrinsics and ``[xi, alpha]``.
    R : ndarray, shape (3,3), optional
        Source-to-rectified rotation; identity by default.
    P : ndarray, shape (3,3) or (3,4), optional
        Destination pinhole matrix; defaults to the source camera's ``K``.
        A fourth column is ignored, as in OpenCV.
    size : tuple of (int, int)
        Required output ``(width,height)``.
    m1type : int, default=cv2.CV_32FC1
        Separate float maps, ``CV_32FC2`` combined float map, or ``CV_16SC2``
        fixed-point map pair. With ``model``, other types raise ValueError.
    model : CameraModel, optional
        Source camera implementing ``project`` and ``K``. Each output pixel
        is lifted through ``P``, mapped through the inverse of ``R``, and
        projected by this model (for a rotation, the inverse is ``R.T``).

    Returns
    -------
    map1, map2 : tuple
        Maps in the requested OpenCV format. With ``model``, invalid source
        projections use ``(-1,-1)`` for constant-border remapping. Valid model
        projections outside the source image also follow the remap border rule.
        With ``model`` and ``CV_32FC2``, ``map2`` is None. Legacy K,D calls
        retain separate float maps for every type except ``CV_16SC2``.
    """
    camera = _camera(K, D, model)
    w, h = _size(size)
    target = _projection_matrix(P, camera.K)
    rotation = _matrix(R, np.eye(3))
    if model is None:
        # Preserve the legacy diagonal-P and float32-grid convention.
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        rays = np.stack([(x - target[0, 2]) / target[0, 0],
                         (y - target[1, 2]) / target[1, 1], np.ones_like(x)], axis=-1)
        source_rays = np.einsum("ij,hwj->hwi", rotation.T, rays)
    else:
        x, y = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        rays = np.stack([x, y, np.ones_like(x)], axis=-1)
        try:
            source_rays = rays @ np.linalg.inv(target @ rotation).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("P and R must be invertible to build a rectification map") from exc
    uv, valid = camera.project(source_rays)
    uv = np.array(uv, dtype=np.float32, copy=True)
    if model is not None:
        valid = valid & np.isfinite(uv).all(axis=-1)
        uv[~valid] = -1
    mx, my = uv[..., 0].copy(), uv[..., 1].copy()
    if m1type == cv2.CV_16SC2:
        return cv2.convertMaps(mx, my, m1type)
    if model is not None and m1type == cv2.CV_32FC2:
        return uv, None
    if model is not None and m1type != cv2.CV_32FC1:
        raise ValueError("m1type must be CV_32FC1, CV_32FC2, or CV_16SC2")
    return mx, my


def undistortImage(distorted: np.ndarray, K: Optional[np.ndarray] = None,
                   D: Optional[np.ndarray] = None, Knew: Optional[np.ndarray] = None,
                   new_size: Optional[Tuple[int, int]] = None,
                   *, model: Optional[CameraModel] = None) -> np.ndarray:
    """Resample a camera image into a pinhole image with ``cv2.remap``.

    Parameters
    ----------
    distorted : ndarray, shape (H,W,...)
        Source image in an OpenCV-supported dtype; channels are not reordered.
    K, D : ndarray, optional
        Legacy Double Sphere intrinsics and ``[xi, alpha]``; omit with ``model``.
    Knew : ndarray, shape (3,3), optional
        Output pinhole matrix; defaults to the source camera's ``K``.
    new_size : tuple of (int, int), optional
        Output ``(width,height)``; defaults to the input image dimensions.
    model : CameraModel, optional
        Source camera implementing ``project`` and ``K``.

    Returns
    -------
    image : ndarray
        Resampled image, with linear interpolation and zero border fill.
        A pinhole view cannot preserve every direction of a full-sphere image.
    """
    h, w = distorted.shape[:2]
    size = (w, h) if new_size is None else new_size
    mx, my = initUndistortRectifyMap(K, D, P=Knew, size=size, model=model)
    assert my is not None  # The default CV_32FC1 format always supplies two maps.
    return cv2.remap(distorted, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def estimateNewCameraMatrixForUndistortRectify(
        K: Optional[np.ndarray] = None, D: Optional[np.ndarray] = None,
        image_size: Optional[Tuple[int, int]] = None, R: Optional[np.ndarray] = None,
        balance: float = 0.0, new_size: Optional[Tuple[int, int]] = None,
        fov_scale: float = 1.0, *, model: Optional[CameraModel] = None) -> np.ndarray:
    """Choose a pinhole matrix using DS-MSP's focal-length heuristic.

    This is not OpenCV's field-of-view optimizer. The new focal is
    ``(fx+fy)/2 * (0.4+0.4*balance)``: increasing balance crops more tightly.
    Lens distortion and valid image coverage do not enter this heuristic.

    Parameters
    ----------
    K, D : ndarray, optional
        Legacy input matrix and unused distortion vector; omit with ``model``.
    image_size : tuple of (int, int)
        Required input ``(width,height)``; used as the default output size.
    R : ndarray, shape (3,3), optional
        Ignored for legacy calls. With ``model``, only identity is accepted;
        choose ``P`` yourself for a rotated view.
    balance : float, default=0.0
        Heuristic crop control from 0 (wider) to 1 (narrower).
    new_size : tuple of (int, int), optional
        Output size; the principal point is placed at its center.
    fov_scale : float, default=1.0
        Ignored for legacy calls; with ``model``, divides the output focal.
    model : CameraModel, optional
        Source camera exposing ``K``.

    Returns
    -------
    K_new : ndarray, shape (3,3)
        Pinhole intrinsics. Inspect the resulting image for cropping and borders.
    """
    _size(image_size)
    out_w, out_h = _size(image_size if new_size is None else new_size)
    if model is not None:
        camera = _camera(K, D, model)
        K = _matrix(camera.K)
        if R is not None and not np.allclose(_matrix(R), np.eye(3), rtol=0, atol=1e-12):
            raise ValueError("The focal heuristic does not support a nonidentity R; supply P")
        if not np.isfinite(fov_scale) or fov_scale <= 0:
            raise ValueError("fov_scale must be positive and finite")
        if not np.isfinite(balance) or not 0 <= balance <= 1:
            raise ValueError("balance must be in [0,1]")
    else:
        K = _matrix(K)
    result = balanced_pinhole_K(K[0, 0], K[1, 1], out_w, out_h, balance)
    if model is not None:
        result[0, 0] /= fov_scale
        result[1, 1] /= fov_scale
    return result


def solvePnP(objectPoints: np.ndarray, imagePoints: np.ndarray,
             K: Optional[np.ndarray] = None, D: Optional[np.ndarray] = None,
             rvec: Optional[np.ndarray] = None, tvec: Optional[np.ndarray] = None,
             useExtrinsicGuess: bool = False, flags: int = cv2.SOLVEPNP_ITERATIVE,
             *, model: Optional[CameraModel] = None) -> Tuple[bool, np.ndarray, np.ndarray]:
    """Estimate object-to-camera pose using the shared camera-aware PnP solver.

    Parameters
    ----------
    objectPoints : ndarray, shape (N,3), (N,1,3), or (1,N,3)
        Object-frame points in consistent units.
    imagePoints : ndarray, shape (N,2), (N,1,2), or (1,N,2)
        Corresponding pixels in the source camera.
    K, D : ndarray, optional
        Legacy Double Sphere intrinsics and ``[xi, alpha]``; omit with ``model``.
    rvec, tvec : ndarray, optional
        Legacy output/guess arguments; not mutated or used. Supplying either
        argument with ``model`` is rejected.
    useExtrinsicGuess : bool, default=False
        Ignored for legacy calls. True is rejected with ``model``; the shared
        solver has no warm-start interface.
    flags : int, default=cv2.SOLVEPNP_ITERATIVE
        OpenCV method for the forward normalized-plane path. Full-sphere
        bearing paths use their own DLT/homography method and ignore this flag.
    model : CameraModel, optional
        Camera implementing ``unproject``. Invalid rows are excluded.

    Returns
    -------
    success : bool
        Whether pose estimation succeeded. Use the robust pose API when
        correspondences may include mismatches.
    rvec, tvec : ndarray, shape (3,1)
        Object-to-camera rotation (radians) and translation (object-point units).
        Both are zero when the shared solver reports failure. No input arrays
        are mutated. OpenCV exceptions from an unsupported method or point
        configuration propagate, as they do in native ``cv2.solvePnP``.
    """
    camera = _camera(K, D, model)
    if model is not None and useExtrinsicGuess:
        raise ValueError("useExtrinsicGuess is not supported; solvePnP solves from scratch")
    if model is not None and (rvec is not None or tvec is not None):
        raise ValueError("model solvePnP does not support rvec/tvec output or guess buffers")
    objects, pixels = _points(objectPoints, 3), _points(imagePoints, 2)
    if len(objects) != len(pixels):
        raise ValueError("objectPoints and imagePoints must have equal lengths")
    finite = np.isfinite(objects).all(axis=1) & np.isfinite(pixels).all(axis=1)
    if not finite.all():
        objects, pixels = objects[finite], pixels[finite]
    success, rotation, translation = solve_pnp(camera, objects, pixels, method=flags)
    if not success or rotation is None or translation is None:
        return False, np.zeros((3, 1)), np.zeros((3, 1))
    return True, rotation.reshape(3, 1), translation.reshape(3, 1)


def fromOpenCV(K: np.ndarray, D: Optional[np.ndarray], *,
               family: OpenCVFamily) -> CameraModel:
    """Import native OpenCV intrinsics without fitting another camera model.

    Parameters
    ----------
    K : ndarray, shape (3,3)
        Zero-skew intrinsic matrix with positive focal lengths and last row
        ``[0,0,1]``. Image dimensions are separate from the camera model.
    D : ndarray
        ``family='fisheye'``: exactly four coefficients ``[k1,k2,k3,k4]``.
        ``family='pinhole'``: four or five coefficients
        ``[k1,k2,p1,p2[,k3]]``. None or empty means zero pinhole distortion.
        Rational, thin-prism, and tilted-sensor extensions are not supported.
    family : str
        Required ``'fisheye'`` or ``'pinhole'``. Four coefficients alone cannot
        identify the distortion family; no automatic inference is attempted.

    Returns
    -------
    camera : CameraModel
        A KannalaBrandtModel or RadTanModel containing copies of the parameters.
        The supported formulas agree on their shared forward-facing domain;
        this does not extend native OpenCV to full-sphere geometry.
    """
    from .models.kb import KannalaBrandtModel
    from .models.radtan import RadTanModel

    K = _matrix(K)
    expected = np.array([[K[0, 0], 0., K[0, 2]],
                         [0., K[1, 1], K[1, 2]], [0., 0., 1.]])
    if not np.array_equal(K, expected) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must have positive focal lengths, zero skew and last row [0,0,1]")
    distortion = np.asarray([] if D is None else D, dtype=float)
    if distortion.ndim != 1 and not (distortion.ndim == 2 and 1 in distortion.shape):
        raise ValueError("D must be a coefficient vector, row, or column")
    distortion = distortion.ravel()
    if not np.isfinite(distortion).all():
        raise ValueError("D must contain finite coefficients")
    focal = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
    if family == "fisheye":
        if distortion.size != 4:
            raise ValueError("OpenCV fisheye needs exactly four coefficients")
        return KannalaBrandtModel(*focal, *distortion)
    if family == "pinhole":
        if distortion.size not in (0, 4, 5):
            raise ValueError("Only zero, four or five pinhole coefficients are supported")
        distortion = np.pad(distortion, (0, 5 - distortion.size))
        return RadTanModel(*focal, *distortion)
    raise ValueError("family must be 'fisheye' or 'pinhole'")


def toOpenCV(model: CameraModel) -> OpenCVParameters:
    """Export an exactly representable native OpenCV calibration.

    Parameters
    ----------
    model : CameraModel
        A built-in KannalaBrandtModel or RadTanModel. Other camera types raise
        ValueError: their distortion vectors do not have native OpenCV semantics.
        Use the model-aware wrappers or explicitly fit a conversion and inspect
        its residuals before exporting a different model.

    Returns
    -------
    K : ndarray, shape (3,3)
        Independent copy of the intrinsic matrix.
    D : ndarray, shape (4,) or (5,)
        Independent copy in the native OpenCV coefficient order.
    family : str
        ``'fisheye'`` selects ``cv2.fisheye``; ``'pinhole'`` selects the
        corresponding ``cv2`` projection/calibration functions. This label
        must travel with K and D to avoid confusing their distortion meanings.
    """
    from .models.kb import KannalaBrandtModel
    from .models.radtan import RadTanModel

    family: OpenCVFamily
    if type(model) is KannalaBrandtModel:
        family = "fisheye"
    elif type(model) is RadTanModel:
        family = "pinhole"
    else:
        raise ValueError("This model has no exact native OpenCV representation; "
                         "use model-aware operations or explicitly convert and validate")
    K, D = np.array(model.K, copy=True), np.array(model.distortion, copy=True)
    fromOpenCV(K, D, family=family)  # Validate the exact interchange contract.
    return OpenCVParameters(K, D, family)
