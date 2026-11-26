"""Periphery coverage is measured in viewing angle, so a circular-image fisheye can pass it."""
import numpy as np
import pytest

from ds_msp.core.observability import radial_occupancy
from ds_msp.models.kb import KannalaBrandtModel
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig.audit import _field_coverage

pytestmark = pytest.mark.req("FR-RIG-021")


def _corners_at(model, angles_deg, n_az=24):
    th = np.radians(np.repeat(angles_deg, n_az))
    az = np.tile(np.linspace(0.0, 2 * np.pi, n_az, endpoint=False), len(angles_deg))
    rays = np.c_[np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)]
    uv, ok = model.project(rays)
    return uv[ok]


def test_circular_fisheye_edge_corners_count_as_periphery():
    # a ~190 deg fisheye whose image circle overflows only the short sensor edge
    W, H = 1600, 1200
    m = KannalaBrandtModel(380.0, 380.0, W / 2, H / 2, 0.09, -0.01, -0.01, 0.002)
    uv = _corners_at(m, [10, 30, 50, 60, 66, 70, 74, 78])
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
    occ, frac, ref_deg = _field_coverage(m, uv, (W, H))
    # the sensor half-diagonal radius puts the outer band beyond the image circle: 0 %
    R_diag = float(np.hypot(W / 2, H / 2))
    assert radial_occupancy(uv, np.array([W / 2, H / 2]), R=R_diag)[1] == 0.0
    assert ref_deg is not None and 60.0 < ref_deg < 95.0
    assert frac > 0.2
    assert occ[-1] > 0.0


def test_central_only_capture_still_has_no_periphery():
    W, H = 1600, 1200
    m = KannalaBrandtModel(380.0, 380.0, W / 2, H / 2, 0.09, -0.01, -0.01, 0.002)
    _occ, frac, _ref = _field_coverage(m, _corners_at(m, [5, 15, 25, 35]), (W, H))
    assert frac == 0.0


def test_pinhole_reference_is_the_edge_angle():
    W, H = 1280, 960
    m = RadTanModel(800.0, 800.0, W / 2, H / 2, 0.0, 0.0, 0.0, 0.0)
    _occ, _frac, ref_deg = _field_coverage(m, _corners_at(m, [5, 15, 25]), (W, H))
    assert ref_deg == pytest.approx(np.degrees(np.arctan((H / 2) / 800.0)), abs=0.05)
