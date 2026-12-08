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


# -- fisheye -> pinhole: a perspective target has no image at or beyond 90 deg off axis --------
# The automatic RadTan field of view fits the 200 deg lens six times (about 8 s alone). With coverage
# on a shared 4-worker runner that took 74 s on one core and ran past the 120 s per-test limit on
# slower CI runners, which kills the worker without a message. The tests that pay for it get 300 s.
SWEEP_TIMEOUT = pytest.mark.timeout(300)


@pytest.fixture(scope="module")
def radtan_auto(fisheye_200):
    """The wide lens converted to RadTan with the automatic field of view, solved once for the
    tests that read it (the conversion is deterministic)."""
    *_, blob, _ = fisheye_200
    return convert_from_lensinfo(blob, "radtan")


@SWEEP_TIMEOUT
def test_fisheye_to_radtan_picks_a_field_of_view_it_can_fit(radtan_auto):
    """Regression: converting a >180 deg lens to RadTan fitted every corner and reported an RMS
    of ~1e5 px as a result. Now the corners at or beyond 90 deg are left out, the widest field
    of view within the tolerance is chosen, and the report says so."""
    model, r = radtan_auto
    assert r["perspective"] and r["converged"]
    assert r["fov_mode"] == "auto" and r["max_fov_deg"] < 180
    assert r["fit_rms_px"] <= r["fov_tol_px"]
    assert r["n_beyond_90deg"] > 0 and r["n_left_out"] >= r["n_beyond_90deg"]
    assert r["fit_reach_deg"] <= r["max_fov_deg"] / 2 < r["reach_deg"]
    assert "pinhole model has no image" in r["warning"]
    rows = r["fov_sweep"]
    assert rows[0]["max_fov_deg"] is None and rows[-1]["max_fov_deg"] == r["max_fov_deg"]
    assert all(a["max_fov_deg"] is None or a["max_fov_deg"] > b["max_fov_deg"]
               for a, b in zip(rows, rows[1:]))


def test_given_field_of_view_is_kept_and_reported(fisheye_200):
    *_, blob, _ = fisheye_200
    _, r = convert_from_lensinfo(blob, "radtan", max_fov_deg=120)
    assert r["fov_mode"] == "given" and r["max_fov_deg"] == 120
    assert r["fit_reach_deg"] <= 60.0 and "as asked" in r["warning"]


def test_fisheye_targets_use_every_corner(fisheye_200):
    *_, blob, _ = fisheye_200
    _, r = convert_from_lensinfo(blob, "eucm")
    assert not r["perspective"] and r["fov_mode"] == "all"
    assert r["n_left_out"] == 0 and r["warning"] is None and r["converged"]


def test_converged_means_a_plausible_fit(fisheye_200):
    """``converged`` follows the same rule as ``convert``: an RMS of a quarter of the image
    diagonal or more is not a fit, and the warning says so."""
    *_, blob, _ = fisheye_200
    _, r = convert_from_lensinfo(blob, "radtan", max_fov_deg=179.9)
    assert r["converged"] == (r["fit_rms_px"] < 0.25 * np.hypot(W, H))
    if not r["converged"]:
        assert "did not fit" in r["warning"]


def test_pinhole_to_fisheye_needs_no_limit():
    """A pinhole calibration converts to a fisheye model over exactly the corners it saw."""
    rt = model_class("radtan")
    src = rt.from_params(np.r_[640.0, 640.0, 640.0, 480.0, -0.05, 0.01, 0.0, 0.0, 0.0][:len(rt.param_names)])
    XS = _synthetic(100.0, n_views=30, seed=4, noise=0.0)[0]
    # board views in front of the camera, so every corner has a pinhole image
    rng = np.random.default_rng(5)
    poses = [(rng.normal(size=3) * 0.25, np.r_[rng.uniform(-0.25, 0.0, 2), rng.uniform(0.5, 0.8)])
             for _ in XS]
    VS = []
    for X, (r_, t_) in zip(XS, poses):
        uv, v = src.project(X @ rodrigues(r_).T + t_)
        VS.append(np.asarray(v, bool) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H))
    keep = [i for i, v in enumerate(VS) if v.sum() >= 10]
    blob = build_lensinfo(src, [XS[i] for i in keep], [VS[i] for i in keep], [poses[i] for i in keep], W, H)
    _, r = convert_from_lensinfo(blob, "kb")
    assert not r["perspective"] and r["n_left_out"] == 0 and r["converged"]
    assert r["fit_rms_px"] < 1.0


@SWEEP_TIMEOUT
def test_cli_states_the_field_of_view_and_refuses_a_failed_fit(fisheye_200, radtan_auto, tmp_path,
                                                               capsys, monkeypatch):
    """The CLI prints and saves the automatic field-of-view choice. The conversion it runs is the
    one radtan_auto already solved (same file, target and defaults), so it is not solved twice:
    with coverage on a slow runner the second solve alone ran past the 120 s per-test limit."""
    import ds_msp.adapt.lensinfo as lensinfo_mod
    from ds_msp.adapt.lensinfo import DEFAULT_FOV_TOL_PX
    from ds_msp.cli import run
    from ds_msp.io.lensinfo import encode

    *_, blob, _ = fisheye_200
    calls = []

    def solved(info, target, *, max_nfev, max_fov_deg, fov_tol_px):
        calls.append((encode(info) == blob, target, max_nfev, max_fov_deg, fov_tol_px))
        return radtan_auto

    monkeypatch.setattr(lensinfo_mod, "convert_from_lensinfo", solved)
    src = tmp_path / "lens.dsl"
    src.write_bytes(blob)
    out = tmp_path / "rt.json"
    assert run(["convert", "--lensinfo", str(src), "--to", "radtan", "--output", str(out)]) == 0
    assert calls == [(True, "radtan", 100, None, DEFAULT_FOV_TOL_PX)]
    text = capsys.readouterr().out
    assert "field of view" in text and "note:" in text
    doc = json.loads(out.read_text())
    assert doc["report"]["fov_mode"] == "auto"


# -- converting a converted file starts from the original calibration ----------------------------
def test_five_generations_give_what_one_conversion_gives(fisheye_200):
    """original -> ds -> eucm -> ucm -> kb -> eucm: each generation's lens equals converting the
    original straight to that model, so no conversion's loss is carried into the next."""
    from ds_msp.adapt import converted_lensinfo
    from ds_msp.io.lensinfo import decode

    *_, blob0, _ = fisheye_200
    blob = blob0
    direct_of = {}                               # the original converted to each target, once
    for gen, target in enumerate(["ds", "eucm", "ucm", "kb", "eucm"], 1):
        model, report = convert_from_lensinfo(blob, target)
        if target not in direct_of:
            direct_of[target] = convert_from_lensinfo(blob0, target)[0]
        direct = direct_of[target]
        np.testing.assert_array_equal(model.params, direct.params, err_msg=f"generation {gen}")
        assert report["source"] == "kb"
        assert report["input_converted_to"] == (None if gen == 1 else ["ds", "eucm", "ucm", "kb"][gen - 2])
        blob = converted_lensinfo(blob, model, report)
        assert decode(blob).converted.model == target
    assert len(blob) - len(blob0) < 64


@SWEEP_TIMEOUT
def test_a_pinhole_generation_does_not_narrow_later_ones(fisheye_200, radtan_auto):
    """RadTan from the wide lens is valid over a narrow field of view only; converting that
    file on to KB still covers the whole original lens."""
    from ds_msp.adapt import converted_lensinfo
    from ds_msp.io.lensinfo import decode

    *_, blob0, _ = fisheye_200
    rt, r = radtan_auto
    blob = converted_lensinfo(blob0, rt, r)
    c = decode(blob).converted
    assert c.model == "radtan" and c.max_fov_deg == r["max_fov_deg"] < 180
    kb, r2 = convert_from_lensinfo(blob, "kb")
    assert r2["n_left_out"] == 0 and r2["fit_reach_deg"] == r2["reach_deg"] > 90


def test_cli_writes_the_converted_lens_and_converts_it_again(fisheye_200, tmp_path, capsys):
    from ds_msp.cli import run
    from ds_msp.io.lens_png import decode_png
    from ds_msp.io.lensinfo import decode

    *_, blob0, _ = fisheye_200
    src = tmp_path / "lens.dsl"
    src.write_bytes(blob0)
    dsl, png = tmp_path / "ds.dsl", tmp_path / "ds.png"
    assert run(["convert", "--lensinfo", str(src), "--to", "ds", "--dsl", str(dsl), "--png", str(png)]) == 0
    assert decode(dsl.read_bytes()).converted.model == "ds"
    assert decode_png(png.read_bytes()) == dsl.read_bytes()
    capsys.readouterr()
    assert run(["convert", "--lensinfo", str(png), "--to", "eucm"]) == 0
    assert "converting from the original kb calibration" in capsys.readouterr().out
