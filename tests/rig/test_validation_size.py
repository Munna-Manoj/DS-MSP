"""False-alarm rate of the session and lens tests on a manufactured rig whose fixed lenses are
exact and which did not move (FR-RIG-039). Red-team measurement before the Hotelling/Bonferroni
threshold: at 20 frames 3-4 of 45 correct cameras failed the session test and 10-13 of 90 the
lens test (nominal 0.2%)."""

import copy
import warnings

import pytest

from ds_msp.rig import bundle
from ds_msp.rig.calibrate import calibrate_rig
from ds_msp.rig.pipeline import make_fixed_intrinsic_front_end
from ds_msp.rig.validate import compare_sessions, lens_consistency

from ._synth import make_rig

pytestmark = [pytest.mark.slow, pytest.mark.req("FR-RIG-039")]


def _solve(seed, n_frame):
    obj, obs, img, _gt, models = make_rig(n_cam=4, n_frame=n_frame, noise_px=0.3, seed=seed)
    obs = copy.deepcopy(obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rig = calibrate_rig(obj, obs, img, fix_intrinsics=True,
                            front_end=make_fixed_intrinsic_front_end(models), structure_mode="off")
    unc = bundle.shared_covariance(rig, obs, fix_intrinsics=True)
    pairs = {f"{a}-{b}": v for (a, b), v in bundle.pair_uncertainty(rig, unc).items()}
    return rig, obs, pairs, unc["n_clusters"]


def test_correct_unmoved_rig_rarely_fails_validation_or_lens_tests():
    sessions = [_solve(100 + s, 20) for s in range(16)]
    lens_flags = lens_tests = 0
    for rig, obs, _pairs, _n in sessions:
        lc = lens_consistency(rig, obs, {})
        for r in lc["cameras"]:
            if r["status"] in ("ok", "inconsistent"):
                lens_tests += 1
                lens_flags += r["status"] == "inconsistent"
    fails = tests = 0
    for (ra, _oa, pa, na), (rb, _ob, pb, nb) in zip(sessions[0::2], sessions[1::2]):
        v = compare_sessions(ra.T_c_g, pa, rb.T_c_g, pb, ra.ref_cam_id, n_clusters=min(na, nb))
        for r in v["cameras"]:
            tests += 1
            fails += r["status"] == "fail"
    assert tests >= 20 and lens_tests >= 40
    assert fails <= 1, (fails, tests)
    assert lens_flags <= 2, (lens_flags, lens_tests)
