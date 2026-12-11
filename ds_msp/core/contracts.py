"""Camera-model interface and array conventions.

Models implement this protocol without inheriting from it. Services use the
protocol to exchange NumPy arrays independently of the concrete camera class.

| Name | Shape | Meaning |
|---|---|---|
| `Points3D` | `(N, 3)` | Camera-frame points; +X right, +Y down, +Z forward. Use consistent length units. |
| `Pixels` | `(N, 2)` | `(u, v)` image coordinates; integer pixel centres, origin at top left. |
| `Rays` | `(N, 3)` | Unit viewing directions; no distance information. |
| `Valid` | `(N,)` | Boolean validity flag for each row. |
| `Params` | `(P,)` | Parameters in `param_names` order. |
| `J_point` | `(N, 2, 3)` | Pixel derivatives with respect to point coordinates. |
| `J_param` | `(N, 2, P)` | Pixel derivatives with respect to model parameters. |

Numerical arrays use `float64`; masks use `bool`. Leading batch dimensions are
preserved: `(..., 3)` points and `(..., 2)` pixels are accepted. Invalid rows are
zeroed; always apply the mask before using their values. Validity is a model-domain
check, not an image-bound or physical calibration check."""

from __future__ import annotations

from typing import ClassVar, Protocol, Tuple, runtime_checkable

import numpy as np

# Type aliases. All are ``np.ndarray`` at runtime; the names document intent and
# the shapes/dtypes promised by the table above.
Points3D = np.ndarray
Pixels = np.ndarray
Rays = np.ndarray
Valid = np.ndarray
Params = np.ndarray

__all__ = [
    "CameraModel",
    "Points3D",
    "Pixels",
    "Rays",
    "Valid",
    "Params",
]


@runtime_checkable
class CameraModel(Protocol):
    """Structural interface every camera model satisfies.

    Models satisfy this by **shape** (duck typing) — they need not inherit from
    it — which keeps concrete models decoupled from ``core`` at runtime while
    static checkers still verify conformance. Services and the converter accept
    ``CameraModel`` and therefore work with any model interchangeably.
    """

    #: Short model identifier, e.g. ``"ds"`` or ``"kb"``.
    name: ClassVar[str]
    #: Parameter names in canonical order, e.g. ``("fx","fy","cx","cy","xi","alpha")``.
    param_names: ClassVar[Tuple[str, ...]]

    # -- parameter access -------------------------------------------------
    @property
    def params(self) -> Params:
        """Flat parameter vector ``(P,)`` in ``param_names`` order."""

    @property
    def K(self) -> np.ndarray:
        """3x3 pinhole intrinsic matrix ``[[fx,0,cx],[0,fy,cy],[0,0,1]]``."""

    @property
    def distortion(self) -> np.ndarray:
        """Model-specific distortion tail (the params after fx,fy,cx,cy)."""

    # -- core math (closed form, vectorized) ------------------------------
    def project(self, P: Points3D) -> Tuple[Pixels, Valid]:
        """Project camera-frame points ``(...,3)`` to pixels ``(...,2)`` + valid mask."""

    def unproject(self, uv: Pixels) -> Tuple[Rays, Valid]:
        """Unproject pixels ``(...,2)`` to unit rays ``(...,3)`` + valid mask."""

    # -- analytic Jacobians (no autodiff) ---------------------------------
    def project_jacobian(
        self, P: Points3D
    ) -> Tuple[Pixels, np.ndarray, np.ndarray, Valid]:
        """Return ``(uv, J_point, J_param, valid)`` with analytic derivatives.

        ``J_point`` is ``(N,2,3)`` = d(u,v)/d(x,y,z);
        ``J_param`` is ``(N,2,P)`` = d(u,v)/d(params).
        """

    # -- construction / bounds -------------------------------------------
    @classmethod
    def from_params(cls, p: Params) -> "CameraModel":
        """Build a model from a flat parameter vector in ``param_names`` order."""

    @classmethod
    def param_bounds(cls) -> Tuple[np.ndarray, np.ndarray]:
        """Lower/upper optimizer bounds ``(lb, ub)`` aligned with ``param_names``."""

    # -- conversion hook --------------------------------------------------
    def initialize_from_correspondences(
        self, K_seed: np.ndarray, rays: Rays, pixels: Pixels
    ) -> None:
        """Seed parameters (closed-form/linear) from ray<->pixel correspondences."""

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict:
        """Serialize to a plain dict (``name`` + named parameters)."""

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        """Reconstruct from `to_dict` output."""
