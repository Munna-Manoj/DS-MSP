"""Estimate stereo depth and rectify calibrated views.

Sphere sweep compares candidate distances directly through camera projection and
unprojection. Its validity mask indicates usable hypotheses, not depth confidence.
"""

from .rectify import rectify_image, rectify_maps, rectifying_rotation
from .sphere_sweep import inverse_depth_samples, sphere_sweep, sweep_to_points

__all__ = [
    "sphere_sweep", "inverse_depth_samples", "sweep_to_points",
    "rectifying_rotation", "rectify_maps", "rectify_image",
]
