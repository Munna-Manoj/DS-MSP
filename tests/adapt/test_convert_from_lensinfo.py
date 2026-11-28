"""``convert_from_lensinfo``: a model derived from the 1 KB export fits the calibration data
as well as (within 1%) calibrating that model directly on it — including a >180 deg lens."""

import json

import numpy as np
import pytest
from scipy.optimize import least_squares

from ds_msp.adapt import convert_from_lensinfo
from ds_msp.adapt import convert
from ds_msp.calib.bundle import calibrate
from ds_msp.io.lensinfo import build_lensinfo, read_lensinfo, rodrigues, write_lensinfo
from ds_msp.models.kb import KannalaBrandtModel
from ds_msp.models.registry import model_class

pytestmark = [pytest.mark.req("FR-ADAPT-003"), pytest.mark.req("FR-IO-006")]

W, H = 1280, 960


def _synthetic(fov_deg, n_views=45, seed=0, noise=0.3):
    tmax = np.radians(fov_deg / 2)
    f = np.hypot(W, H) / 2 / tmax
    truth = KannalaBrandtModel(f, f, W / 2 + 3.1, H / 2 - 2.4, 0.02, -0.01, 0.003, -0.0005)
    rng = np.random.default_rng(seed)
    g = np.mgrid[0:6, 0:8].reshape(2, -1).T * 0.06
    Xb = np.c_[g, np.zeros(len(g))]
    Xb0 = Xb - Xb.mean(0)
    XS, US, VS = [], [], []
    while len(XS) < n_views:
        th = np.arccos(1 - rng.uniform() * (1 - np.cos(tmax * 0.97)))
        ph = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(0.35, 0.9)
        c = d * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        z = -c / np.linalg.norm(c)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.c_[x, y, z] @ rodrigues(rng.normal(size=3) * np.radians(20))
        uv, v = truth.project(Xb0 @ R.T + c)
        v = np.asarray(v, bool) & np.all(np.isfinite(uv), 1)
        v &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if v.sum() >= 10:
            XS.append(Xb.copy())
            US.append(np.where(v[:, None], uv + rng.normal(0, noise, uv.shape), 0.0))
            VS.append(v)
    return XS, US, VS, truth


def _calibrate(target, XS, US, VS, truth):
    """Direct calibration of ``target`` on the views, started in its best basin (the lens-only
    conversion of the true lens), so the 1% comparison is against the strongest reference."""
    m0, _ = convert(truth, model_class(target), width=W, height=H)
    res = calibrate(m0, XS, US, VS)
    res["X_world_list"], res["visibility_list"], res["keypoints_list"] = XS, VS, US
    return res


def _rms_on_data(model, XS, US, VS, poses):
    """Reprojection RMS with each view's pose re-solved for ``model`` (how a calibration is judged)."""
    e = []
    for X, U, V, (r, t) in zip(XS, US, VS, poses):
        X, U = X[V], U[V]

        def f(p):
            uv, _ = model.project(X @ rodrigues(p[:3]).T + p[3:])
            d = uv - U
            return np.where(np.isfinite(d), d, 1e3).ravel()

        s = least_squares(f, np.r_[np.ravel(r), np.ravel(t)], method="lm", max_nfev=200)
        e.append(np.linalg.norm(s.fun.reshape(-1, 2), axis=1))
    return float(np.sqrt(np.mean(np.concatenate(e) ** 2)))


@pytest.fixture(scope="module")
def fisheye_200():
    XS, US, VS, truth = _synthetic(200.0)
    src = _calibrate("kb", XS, US, VS, truth)
    blob = build_lensinfo(
        src["model"], src["X_world_list"], src["visibility_list"], src["poses"], W, H
    )
    return XS, US, VS, src, blob, truth


@pytest.mark.parametrize("target", ["ds", "eucm", "ucm"])
def test_within_one_percent_of_direct_calibration(fisheye_200, target):
    XS, US, VS, src, blob, truth = fisheye_200
    direct = _calibrate(target, XS, US, VS, truth)["model"]
    converted, report = convert_from_lensinfo(blob, target)
    ref = _rms_on_data(direct, XS, US, VS, src["poses"])
    got = _rms_on_data(converted, XS, US, VS, src["poses"])
    assert got <= ref * 1.01, (target, got, ref)
    assert report["n_views"] > 10 and report["lensinfo_bytes"] == len(blob)


def test_cli_convert_writes_json(fisheye_200, tmp_path):
    from ds_msp.cli import run

    *_, blob, _ = fisheye_200
    path = write_lensinfo(tmp_path / "lensinfo.dsl", blob)
    out = tmp_path / "eucm.json"
    assert run(["convert", "--lensinfo", str(path), "--to", "eucm", "--output", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["model"] == "eucm" and data["source_model"] == "kb" and len(data["params"]) == 6
    assert (data["width"], data["height"]) == (W, H)


def test_calibration_result_carries_views_for_export(fisheye_200):
    """``calibrate_camera`` returns the views it fitted, so ``_write_lensinfo`` can export them."""
    from ds_msp.calib.single_camera import calibrate_camera
    from ds_msp.data.observations import Observation

    XS, US, VS, *_ = fisheye_200

    class _Board:  # stands in for a detector: returns the synthetic views
        def detect(self, image_paths, progress_cb=None):
            return [
                Observation(x, np.where(v[:, None], u, 0.0), v, frame_id=i)
                for i, (x, u, v) in enumerate(zip(XS, US, VS))
            ]

    res = calibrate_camera(_Board(), ["unused"] * len(XS), "kb", W, H)
    assert len(res["X_world_list"]) == len(XS) and len(res["visibility_list"]) == len(VS)
    assert all(np.array_equal(a, b) for a, b in zip(res["visibility_list"], VS))
    assert len(res["keypoints_list"]) == len(US)


def test_calibrate_cli_writes_lensinfo_and_png(fisheye_200, tmp_path):
    from ds_msp.calib.cli import _write_lensinfo
    from ds_msp.calib.config import CalibConfig
    from ds_msp.io.lens_png import decode_png

    *_, src, _, _ = fisheye_200
    _write_lensinfo(CalibConfig(save_path=str(tmp_path)), src, W, H)
    dsl = (tmp_path / "lensinfo.dsl").read_bytes()
    assert 0 < len(dsl) <= 1024
    assert decode_png((tmp_path / "lens.png").read_bytes()) == dsl
    # the calibration's robust corner noise is recorded: the synthetic views carry 0.3 px
    assert 0.24 < read_lensinfo(tmp_path / "lensinfo.dsl").robust_scale < 0.33
