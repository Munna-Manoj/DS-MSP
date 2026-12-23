"""Per-camera held intrinsics: in one rig solve some lenses are held at given values and the
rest are estimated jointly (FR-RIG-045)."""

import copy
import json
import warnings

import numpy as np
import pytest

from ds_msp.io.mccalib import CameraGT, Scenario
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig import bundle
from ds_msp.rig.params import held_intrinsics, held_or_bool, is_partial
from ds_msp.rig.pipeline import baseline_error_per_camera, calibrate_scenario, intrinsics_error

from ._synth import make_rig

pytestmark = pytest.mark.req("FR-RIG-045")

W, H = 1280, 960


def _scenario(seed=7, n_cam=4, n_frame=30):
    def fac(cam, rng):
        fx = 800.0 * rng.uniform(0.97, 1.03)
        return RadTanModel(fx, fx * rng.uniform(0.995, 1.005), W / 2 + rng.uniform(-8, 8),
                           H / 2 + rng.uniform(-8, 8), -0.05, 0.01, 0.0, 0.0, 0.0)

    obj, obs, img, gt_ext, gtm = make_rig(n_cam=n_cam, n_frame=n_frame, noise_px=0.3,
                                          seed=seed, w=W, h=H, model_factory=fac)
    gt = {c: CameraGT(K=gtm[c].K, dist=None, pose=gt_ext[c]) for c in range(n_cam)}
    scn = Scenario(name="held", object=obj, object_obs=obs, cam_ids=sorted(img),
                   img_size=img, gt=gt, mccalib={}, mccalib_rms={})
    return scn, gtm, gt_ext


def _centre_error(rig, gt_ext):
    """Per-camera distance between the solved and the true camera centre, both relative to
    the reference camera."""
    ref = rig.ref_cam_id
    out = {}
    for c in rig.T_c_g:
        T = rig.T_c_g[c] @ np.linalg.inv(rig.T_c_g[ref])
        G = gt_ext[c] @ np.linalg.inv(gt_ext[ref])
        out[c] = float(np.linalg.norm(T[:3, :3].T @ T[:3, 3] - G[:3, :3].T @ G[:3, 3]))
    return out


def _run(scn, spec, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calibrate_scenario(scn, spec, **kw)


def test_held_set_normalises_bools_and_collections():
    cams = [0, 1, 2]
    assert held_intrinsics(True, cams) == {0, 1, 2}
    assert held_intrinsics(False, cams) == frozenset()
    assert held_intrinsics(None, cams) == frozenset()
    assert held_intrinsics([2, 0], cams) == {0, 2}
    assert held_intrinsics({1, 7}, cams) == {1}              # a camera not in the problem
    assert held_intrinsics(np.bool_(True), cams) == {0, 1, 2}
    with pytest.raises(TypeError):
        held_intrinsics("0,1", cams)
    assert held_or_bool(frozenset(), cams) is False
    assert held_or_bool(frozenset(cams), cams) is True
    assert held_or_bool(frozenset({1}), cams) == {1}
    assert is_partial([1], cams) and not is_partial([0, 1, 2], cams) and not is_partial([], cams)


def test_held_lenses_stay_exact_and_the_others_converge_to_truth():
    scn, gtm, gt_ext = _scenario()
    supplied = {0: gtm[0], 2: gtm[2]}
    original = {c: m.params.copy() for c, m in supplied.items()}
    res = _run(scn, "radtan", fix_intrinsics=[0, 2], init_cameras=supplied)
    rig = res["rig"]
    for c, p in original.items():
        np.testing.assert_array_equal(rig.cameras[c].params, p)     # held: exactly as given
        np.testing.assert_array_equal(supplied[c].params, p)        # caller's object untouched
    err = intrinsics_error(rig, {c: gtm[c].K for c in gtm})
    assert max(err[c]["focal_pct"] for c in (1, 3)) < 1.0, err      # estimated: near truth
    assert max(baseline_error_per_camera(rig, scn).values()) < 1.0
    # the record says which lenses were held; only the estimated ones get lens checks
    assert res["acceptance"]["fixed_intrinsics"] == [0, 2]
    assert set(res["lens"]["cameras"]) == {"1", "3"}
    assert res["lens_consistency"]["held_cameras"] == [0, 2]
    rows = {r["cam"]: r for r in res["lens_consistency"]["cameras"]}
    assert rows[1]["focal_change_pct"] is None and rows[3]["focal_change_pct"] is None
    assert rows[2]["focal_change_pct"] is not None
    reasons = {r["code"]: r for r in res["decision"]["reasons"]}
    assert reasons["sigma_assumes_exact_lens"]["cams"] == [0, 2]
    assert "cameras 0, 2" in reasons["sigma_assumes_exact_lens"]["what"]
    # the covariance has no intrinsic block for a held camera
    assert set(bundle.shared_covariance(rig, scn.object_obs, fix_intrinsics=[0, 2])["intr_col"]) \
        == {1, 3}


def test_a_wrong_held_lens_shows_on_that_camera():
    """A held lens 2% off in focal: that camera's reprojection worsens most, its pose error is
    the largest, and the free re-solve recovers the injected focal error on it. The free
    cameras absorb the change in their own lenses and barely move in reprojection."""
    scn, gtm, gt_ext = _scenario()
    good = _run(scn, "radtan", fix_intrinsics=[0, 2], init_cameras={0: gtm[0], 2: gtm[2]})
    p = gtm[2].params.copy()
    p[:2] *= 1.02
    wrong = RadTanModel.from_params(p)
    scn2, _gtm, _ext = _scenario()
    bad = _run(scn2, "radtan", fix_intrinsics=[0, 2], init_cameras={0: gtm[0], 2: wrong})
    rms_good = bundle.reprojection_rms(good["rig"], scn.object_obs)
    rms_bad = bundle.reprojection_rms(bad["rig"], scn2.object_obs)
    rise = {c: rms_bad[c] - rms_good[c] for c in rms_good}
    assert max(rise, key=rise.get) == 2, rise
    assert max(rise[1], rise[3]) < 0.2 * rise[2], rise
    centre = _centre_error(bad["rig"], gt_ext)
    assert max(centre, key=centre.get) == 2, centre
    row = {r["cam"]: r for r in bad["lens_consistency"]["cameras"]}[2]
    assert -2.5 < row["focal_change_pct"] < -1.2, row               # 1/1.02 - 1 = -1.96%
    assert row["status"] == "inconsistent"
    # the pose test moves every camera; the held-lens test names the wrong lens only
    lc = bad["lens_consistency"]
    assert lc["held_rejected"] == [2], lc["held_lens"]
    assert lc["held_lens"]["0"]["status"] == "ok", lc["held_lens"]
    assert lc["held_lens"]["2"]["shift_px"] > 4 * lc["held_lens"]["2"]["sigma_px"]   # measured 6.8x
    assert good["lens_consistency"]["held_rejected"] == [], good["lens_consistency"]["held_lens"]
    reasons = {r["code"]: r for r in bad["decision"]["reasons"]}
    assert reasons["held_lens_rejected"]["cams"] == [2]
    assert bad["decision"]["headline"].startswith("the photos reject the held lens of camera 2")


def test_naming_no_camera_or_every_camera_is_the_bool_path():
    """A held set naming every observed camera solves exactly as ``fix_intrinsics=True``, and
    an empty set exactly as ``False``: same parameters bit for bit, same acceptance record."""
    scn, gtm, _ext = _scenario(n_cam=3, n_frame=12)
    init = {c: gtm[c] for c in scn.cam_ids}

    def solve(fix):
        s, _g, _e = _scenario(n_cam=3, n_frame=12)
        return _run(s, "radtan", fix_intrinsics=fix, init_cameras=copy.deepcopy(init))

    for a, b in ((True, set(scn.cam_ids)), (False, [])):
        ra, rb = solve(a), solve(b)
        for c in ra["rig"].cameras:
            np.testing.assert_array_equal(ra["rig"].cameras[c].params, rb["rig"].cameras[c].params)
            np.testing.assert_array_equal(ra["rig"].T_c_g[c], rb["rig"].T_c_g[c])
        dump = lambda r: json.dumps(r["acceptance"], sort_keys=True, default=str)  # noqa: E731
        assert dump(ra) == dump(rb)
        assert "fixed_intrinsics" not in rb["acceptance"]


def test_a_held_camera_needs_its_supplied_lens():
    scn, gtm, _ext = _scenario(n_cam=3, n_frame=8)
    with pytest.raises(ValueError, match=r"without a supplied lens.*missing: \[1\]"):
        _run(scn, "radtan", fix_intrinsics=[0, 1], init_cameras={0: gtm[0]})


def test_report_names_the_held_cameras():
    from ds_msp.rig import report as rpt

    scn, gtm, _ext = _scenario(n_cam=3, n_frame=12)
    scn.camera_names = {0: "front", 1: "left", 2: "rear"}
    res = _run(scn, "radtan", fix_intrinsics=[2], init_cameras={2: gtm[2]})
    per_cam, overall = rpt.camera_and_overall_stats(res["rig"], scn.object_obs)
    data = rpt.full_report_data(res["rig"], scn, res["models"], per_cam, overall, "PASS", "ok",
                                decision=res["decision"],
                                fixed_intrinsics=res["acceptance"]["fixed_intrinsics"])
    text = rpt.render_full_report(data, color=False)
    assert "held fixed at the supplied values: camera rear; the other lenses were estimated" in text
    assert data["fixed_intrinsics"] == [2]
    what = next(r["what"] for r in data["decision"]["reasons"]
                if r["code"] == "sigma_assumes_exact_lens")
    assert what.startswith("the intrinsics of camera rear were held fixed")
