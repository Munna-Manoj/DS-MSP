"""Model conversion ("adapter"): convert calibrated params between models."""

from .autoselect import convert_best, default_ladder
from .convert import convert
from .evaluate import reprojection_report
from .lensinfo import convert_from_lensinfo
from .sampling import coverage_fov_deg, incidence_deg, sample_image_grid, sample_incidence_rings

__all__ = ["convert", "convert_best", "convert_from_lensinfo", "coverage_fov_deg",
           "default_ladder", "incidence_deg", "reprojection_report",
           "sample_image_grid", "sample_incidence_rings"]
