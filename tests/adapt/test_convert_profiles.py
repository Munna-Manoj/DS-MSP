"""``convert(profile=...)``: the default ``"calibration"`` profile fits the source lens where a
calibration board is seen (the disk of radius ``max(width, height) / 2``); ``"fca"`` fits the
forward hemisphere over the whole image with plain least squares."""
import numpy as np
import pytest

from ds_msp.adapt import convert
from ds_msp.models.double_sphere import DoubleSphereModel
from ds_msp.models.kb import KannalaBrandtModel

pytestmark = pytest.mark.req("FR-ADAPT-001")

W, H = 1280, 960


def _lens(fov_deg):
    f = np.hypot(W, H) / 2 / np.radians(fov_deg / 2)
    return KannalaBrandtModel(f, f, W / 2 + 3, H / 2 - 2, 0.02, -0.01, 0.003, -0.0005)


def _rays(fov_deg):
    th = np.radians(np.linspace(1, fov_deg / 2 - 1, 60))
    ph = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    T, P = np.meshgrid(th, ph)
    return np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(),
                 np.cos(T).ravel()]


def _rms(src, dst, rays, keep):
    uv, ok = src.project(rays)
    uv2, ok2 = dst.project(rays)
    s = keep(uv) & np.asarray(ok, bool) & np.asarray(ok2, bool)
    return float(np.sqrt(np.mean(np.sum((uv2[s] - uv[s]) ** 2, 1))))


def _in_disk(src):
    cx, cy = src.params[2], src.params[3]
    return lambda uv: np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) <= max(W, H) / 2


def _in_image(uv):
    return (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)


@pytest.mark.parametrize("fov", [120, 200])
def test_default_profile_fits_the_disk_better_than_fca(fov):
    src, rays = _lens(fov), _rays(fov)
    cal, rep = convert(src, DoubleSphereModel, width=W, height=H)
    fca, _ = convert(src, DoubleSphereModel, width=W, height=H, profile="fca")
    assert rep["profile"] == "calibration"
    assert _rms(src, cal, rays, _in_disk(src)) < _rms(src, fca, rays, _in_disk(src))


def test_fca_fits_the_whole_image_at_least_as_well():
    src, rays = _lens(200), _rays(200)
    cal, _ = convert(src, DoubleSphereModel, width=W, height=H)
    fca, rep = convert(src, DoubleSphereModel, width=W, height=H, profile="fca")
    assert rep["profile"] == "fca"
    fwd = rays[rays[:, 2] > 0]
    assert _rms(src, fca, fwd, _in_image) <= _rms(src, cal, fwd, _in_image) * 1.001


def test_unknown_profile_is_refused():
    with pytest.raises(ValueError, match="profile must be one of"):
        convert(_lens(120), DoubleSphereModel, width=W, height=H, profile="whole")
