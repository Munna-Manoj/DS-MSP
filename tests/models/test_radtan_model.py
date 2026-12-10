"""RadTan unit tests: exact agreement with cv2.projectPoints (external oracle)."""

import warnings

import numpy as np
import cv2
import pytest

from ds_msp.models.radtan import RadTanModel
from ds_msp.testing import sample_forward_points


def test_radtan_matches_opencv_projectpoints():
    m = RadTanModel.sample()
    P = sample_forward_points()
    uv, _ = m.project(P)
    cv_uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                 m.K, m.distortion)
    assert np.allclose(uv, cv_uv.reshape(-1, 2), atol=1e-9)


def test_radtan_distortion_is_opencv_order():
    m = RadTanModel(600, 600, 320, 240, k1=0.1, k2=0.2, p1=0.01, p2=0.02, k3=0.3)
    assert np.allclose(m.distortion, [0.1, 0.2, 0.01, 0.02, 0.3])  # k1,k2,p1,p2,k3


def test_radtan_rejects_behind_camera():
    m = RadTanModel.sample()
    P = np.array([[0.1, 0.0, -1.0]])  # behind the camera
    _, valid = m.project(P)
    assert not valid[0]


@pytest.mark.req("NFR-NUM-014")
def test_unproject_past_the_fold_is_invalid_without_warnings():
    # k1 = -1: x(1 - x^2) never exceeds 0.385, so x' = 1 has no ray. The first iterate
    # x = 1 makes the radial factor exactly 0, which used to divide by zero.
    m = RadTanModel(500.0, 500.0, 640.0, 480.0, -1.0, 0.0, 0.0, 0.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rays, valid = m.unproject(np.array([[640.0 + 500.0, 480.0], [700.0, 480.0]]))
    assert valid.tolist() == [False, True]
    assert np.isfinite(rays).all()


@pytest.mark.req("NFR-NUM-014")
def test_unproject_converges_near_the_fold():
    """A fisheye converted to RadTan (the public site's sample lens, 2592 x 1800): its left edge
    pixel has a ray about 64 deg off axis on the one-to-one branch, but the fixed-point inverse
    contracts by ~0.64 per step there and still missed by ~1e-4 after 20 steps, so the pixel was
    reported invalid. The corner pixel lies past the fold (distorted radius 1.541 > 1.481) and
    has no ray at all."""
    m = RadTanModel(1003.81, 1003.72, 1275.74, 874.867,
                    -0.144045, 0.0154911, 1.7222e-05, 6.21285e-05, -0.000640838)
    uv = np.array([[0.0, 874.867], [2592.0, 874.867], [1275.74, 0.0], [0.0, 0.0]])
    rays, valid = m.unproject(uv)
    assert valid.tolist() == [True, True, True, False]
    theta = np.degrees(np.arctan2(np.hypot(rays[:3, 0], rays[:3, 1]), rays[:3, 2]))
    # the radial terms alone put these rays at 63.92, 65.85 and 45.04 deg; p1, p2 move them
    # by a few hundredths. The round trip below is the exact check.
    assert theta == pytest.approx([63.92, 65.85, 45.04], abs=0.1)
    back, ok = m.project(rays[:3])
    assert ok.all() and np.hypot(*(back - uv[:3]).T).max() < 1e-6
    # every valid pixel of the image sits on the one-to-one branch: its ray projects back to it
    gu, gv = np.meshgrid(np.linspace(0, 2592, 65), np.linspace(0, 1800, 46))
    g = np.stack([gu.ravel(), gv.ravel()], 1)
    gr, gok = m.unproject(g)
    pb, pok = m.project(gr[gok])
    assert pok.all() and np.hypot(*(pb - g[gok]).T).max() < 1e-6
    assert np.isfinite(gr).all() and (gr[~gok] == 0).all()
