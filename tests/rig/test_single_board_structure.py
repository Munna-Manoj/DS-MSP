"""Per-corner target refinement (structure_mode "free") on a single uneven board (FR-RIG-026).

The gauge holds three spanning corners of the reference board at their printed positions, so
the recovered shape is exact only up to the errors of those three corners: with them exact the
uneven corners are recovered to a few percent; with them displaced too, part of their error
stays in the shape."""
import warnings

import numpy as np
import pytest

from ds_msp.io.mccalib import Scenario
from ds_msp.rig.bundle import _structure_anchors
from ds_msp.rig.pipeline import calibrate_scenario

from ._synth import make_rig

pytestmark = [pytest.mark.req("FR-RIG-026"), pytest.mark.integration]


def _aligned_rms(P, Q):
    """RMS distance between point sets after the best rigid alignment of P onto Q."""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _s, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = (U * [1.0, 1.0, d]) @ Vt
    return float(np.sqrt(np.mean(np.sum((Pc @ R - Qc) ** 2, axis=1))))


def _uneven(exact_anchors, mode, seed=7):
    rng = np.random.default_rng(seed)
    n = 16                                              # one 4x4 board, 0.1 m pitch
    off = np.c_[rng.normal(scale=2e-4, size=(n, 2)),    # 0.2 mm in plane
                rng.uniform(5e-4, 2e-3, size=n) * rng.choice([-1.0, 1.0], size=n)]  # 0.5-2 mm
    obj, *_ = make_rig(n_cam=1, n_frame=2, multi_board=False)
    if exact_anchors:
        off[sorted(_structure_anchors(obj.pts_3d, range(n)))] = 0.0
    obj, obs, img, _ext, _models = make_rig(n_cam=1, n_frame=40, noise_px=0.02, seed=3,
                                            multi_board=False, point_offsets=off)
    scn = Scenario(name="uneven", object=obj, object_obs=obs, cam_ids=sorted(img),
                   img_size=img, gt={}, mccalib={}, mccalib_rms={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = calibrate_scenario(scn, "radtan", structure_mode=mode, noise_bound=1.0,
                                 audit_gate="off", uncertainty_gate="off",
                                 crossval_gate="off", lens_gate="off")
    _OBS[mode] = obs
    return obj, obj.pts_3d + off, res["rig"]


_OBS: dict = {}


def _uneven_obs(mode):
    return _OBS[mode]


def test_rigid_keeps_the_printed_single_board():
    obj, _truth, rig = _uneven(False, "rigid")
    np.testing.assert_array_equal(rig.objects[obj.object_id].pts_3d, obj.pts_3d)
    assert not any(s["stage"].startswith("d_free_structure")
                   for s in rig.solver_report["stages"])


@pytest.mark.parametrize("exact_anchors, max_share", [(True, 0.1), (False, 0.35)])
def test_free_recovers_an_uneven_single_board(exact_anchors, max_share):
    obj, truth, rig = _uneven(exact_anchors, "free")
    assert any(s["stage"].startswith("d_free_structure") for s in rig.solver_report["stages"])
    printed = _aligned_rms(obj.pts_3d, truth)            # what rigid has to live with (~1 mm)
    free = _aligned_rms(rig.objects[obj.object_id].pts_3d, truth)
    assert printed > 7e-4
    assert free < max_share * printed, (free, printed)


@pytest.mark.req("FR-RIG-030")
@pytest.mark.parametrize("mode", ["bend", "free"])
def test_split_check_relearns_the_board_shape_per_half(mode, monkeypatch):
    """The lens split check must not reuse a board shape learned from the held-out frames:
    each half starts from the printed board and learns the shape from its own frames."""
    from ds_msp.rig import bundle, lens_check
    obj, _truth, rig = _uneven(False, mode)
    assert not np.array_equal(rig.objects[obj.object_id].pts_3d, obj.pts_3d)  # shape learned
    starts = []
    real_refine = bundle.refine

    def spy(r, *a, **kw):
        starts.append(np.array_equal(r.objects[obj.object_id].pts_3d, obj.pts_3d))
        return real_refine(r, *a, **kw)

    obs = _uneven_obs(mode)
    monkeypatch.setattr(bundle, "refine", spy)
    cv = lens_check.crossval_lens(rig, obs, structure_mode=mode, limit_px=1.0,
                                  initial_objects={obj.object_id: obj})
    assert cv["structure"] == "relearned per half"
    # one solve per half starts from the printed board; later polishes use that half's shape
    assert starts[0] and sum(starts) == 2, starts
    shared = lens_check.crossval_lens(rig, obs, structure_mode=mode, limit_px=1.0)
    assert shared["structure"] == "shared from the full fit"
