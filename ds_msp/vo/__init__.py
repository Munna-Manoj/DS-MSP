"""Estimate trajectories from tracked pixel correspondences.

The trajectory estimator combines relative poses from calibrated rays. Evaluation
helpers provide similarity alignment, absolute trajectory error (ATE), and
relative pose error (RPE). Monocular trajectories retain an unknown global scale.
"""

from .metrics import align_sim3, apply_sim3, ate_rmse, rpe_rmse
from .odometry import VOResult, estimate_trajectory

__all__ = [
    "estimate_trajectory",
    "VOResult",
    "align_sim3",
    "apply_sim3",
    "ate_rmse",
    "rpe_rmse",
]
