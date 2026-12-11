"""Multi-view geometry using unit viewing directions.

Unproject matched pixels through their calibrated camera models before calling
these functions. Corresponding rows must represent the same scene point.
The central-camera constraint ``f2ᵀ E f1 = 0`` supports essential-matrix fitting,
relative-pose recovery, and triangulation across camera-model families.

Two-view translation is recovered only up to scale. Check geometric degeneracy,
match quality, and valid rays before interpreting reconstructed points.
"""

from .bundle import (
    angular_reprojection_error,
    estimate_relative_pose,
    refine_two_view,
)
from .ransac import ransac_relative_pose, sampson_residual
from .two_view import (
    decompose_essential,
    epipolar_residual,
    essential_from_rays,
    recover_pose,
    relative_pose,
    triangulate_rays,
)

__all__ = [
    "essential_from_rays",
    "decompose_essential",
    "triangulate_rays",
    "recover_pose",
    "relative_pose",
    "epipolar_residual",
    "ransac_relative_pose",
    "sampson_residual",
    "refine_two_view",
    "estimate_relative_pose",
    "angular_reprojection_error",
]
