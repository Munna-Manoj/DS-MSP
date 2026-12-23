"""The rig run as named, replaceable stages (NFR-ARCH-004, ADR-0052).

The default stage lists reproduce the earlier monolithic ``calibrate_rig`` and
``calibrate_scenario``; these tests check the seam a contributor uses: replacing one stage,
inserting a new one, and swapping a registry entry, on small synthetic rigs.
"""

import warnings

import numpy as np
import pytest

from ds_msp.io.mccalib import CameraGT, Scenario
from ds_msp.rig import bundle
from ds_msp.rig import engine
from ds_msp.rig.calibrate import calibrate_rig
from ds_msp.rig.engine import (RunContext, SolveOptions, default_scenario_stages,
                               default_solve_stages, insert_after, register, replace_stage,
                               run_stages, solve_stage_names, swapped)
from ds_msp.rig.pipeline import (DEFAULT_MIN_CAMERA_COVERAGE, calibrate_scenario,
                                 make_fixed_intrinsic_front_end)

from ._synth import make_rig

pytestmark = pytest.mark.req("NFR-ARCH-004")


def _rig(seed=0, n_frame=12):
    obj, obs, img, gt_ext, gtm = make_rig(n_cam=2, n_frame=n_frame, noise_px=0.1, seed=seed)
    return obj, obs, img, gt_ext, gtm


def _solve(stages=None, **kw):
    obj, obs, img, gt_ext, gtm = _rig()
    rig = calibrate_rig(obj, obs, img, fix_intrinsics=True,
                        front_end=make_fixed_intrinsic_front_end(gtm), stages=stages, **kw)
    return rig, gt_ext


def _same_rig(a, b):
    assert sorted(a.cameras) == sorted(b.cameras)
    for c in a.cameras:
        assert np.array_equal(a.T_c_g[c], b.T_c_g[c])
        assert np.array_equal(np.asarray(a.cameras[c].params), np.asarray(b.cameras[c].params))
    assert sorted(a.object_poses) == sorted(b.object_poses)
    for k in a.object_poses:
        assert np.array_equal(a.object_poses[k], b.object_poses[k])


def test_default_solve_order_follows_structure_mode():
    head = ["index_observations", "front_end", "extrinsic_init", "merge_objects", "pose_init",
            "ba_object_poses", "ba_group_extrinsics", "ba_global_joint", "pose_recovery",
            "ba_after_pose_recovery", "outlier_rejection", "ba_after_outlier_rejection"]
    tail = ["final_pose_recovery", "ba_final", "solver_report"]
    for mode, structure in (("rigid", ["structure_boards"]), ("bend", ["structure_boards"]),
                            ("free", ["structure_free"]), ("off", [])):
        assert solve_stage_names(SolveOptions(structure_mode=mode)) == head + structure + tail
    names = [s.name for s in default_scenario_stages(SolveOptions())]
    assert names == ["choose_front_end", "solve", "solver_acceptance", "coverage", "metrics",
                     "covariance", "certify", "audit", "shared_covariance", "lens",
                     "diagnostics", "crossval", "uncertainty", "lens_consistency",
                     "second_session", "acceptance", "decide", "write"]


def test_options_default_matches_pipeline_constant():
    assert SolveOptions().min_camera_coverage == DEFAULT_MIN_CAMERA_COVERAGE


def test_passing_the_default_list_reproduces_the_default_run():
    """The seam itself changes nothing: an explicit copy of the default list, each stage
    wrapped in a pass-through, gives the same rig bit for bit."""
    ref, _ = _solve()
    wrapped = [engine.FunctionStage(s.name, s.run)
               for s in default_solve_stages(SolveOptions())]
    got, _ = _solve(stages=wrapped)
    _same_rig(ref, got)
    assert [r["stage"] for r in got.solver_report["stages"]] == \
        [r["stage"] for r in ref.solver_report["stages"]]


def test_replace_the_global_ba_with_a_custom_kernel():
    """A contributor's BA pass: Huber instead of Cauchy + GNC for stage (c)."""
    def huber_joint(ctx: RunContext) -> None:
        n0 = len(ctx.ba_log)
        ctx.rig = bundle.refine(ctx.rig, ctx.obs, fix_intrinsics=ctx.opts.fix_intrinsics,
                                robust_kernel="huber", robust_scale="auto",
                                on_iter=ctx.on_iter, log=ctx.ba_log)
        ctx.label_since("c_huber_joint", n0)

    stages = replace_stage(default_solve_stages(SolveOptions()), "ba_global_joint", huber_joint)
    rig, gt_ext = _solve(stages=stages)
    labels = [r["stage"] for r in rig.solver_report["stages"]]
    assert "c_huber_joint" in labels and "c_global_joint" not in labels
    assert next(r for r in rig.solver_report["stages"]
                if r["stage"] == "c_huber_joint")["kernel"] == "huber"
    err = np.linalg.norm(rig.T_c_g[1][:3, 3] - gt_ext[1][:3, 3])
    assert err < 0.01


def test_insert_a_stage_that_reads_the_solve():
    seen = {}

    def record(ctx: RunContext) -> None:
        seen["rms"] = bundle.reprojection_rms(ctx.rig, ctx.obs)
        seen["stages"] = list(ctx.stages_run)
        ctx.extras["recorded"] = True

    stages = insert_after(default_solve_stages(SolveOptions()), "ba_final",
                          engine.FunctionStage("record_rms", record))
    ref, _ = _solve()
    rig, _ = _solve(stages=stages)
    _same_rig(ref, rig)
    assert seen["stages"][-1] == "record_rms" and "solver_report" not in seen["stages"]
    assert set(seen["rms"]) == {0, 1} and max(seen["rms"].values()) < 1.0


def _scenario():
    obj, obs, img, gt_ext, gtm = _rig(seed=1, n_frame=14)
    gt = {c: CameraGT(K=gtm[c].K, dist=None, pose=gt_ext[c]) for c in gt_ext}
    scn = Scenario(name="engine", object=obj, object_obs=obs, cam_ids=sorted(img),
                   img_size=img, gt=gt, mccalib={}, mccalib_rms={})
    return scn, gtm


def test_swap_a_check_through_the_registry():
    """Replacing a registered check changes every default run until the block ends."""
    calls = []

    def no_audit(ctx: RunContext) -> None:
        calls.append(ctx.rig.ref_cam_id)

    scn, gtm = _scenario()
    with swapped("audit", no_audit):
        res = calibrate_scenario(scn, "radtan", fix_intrinsics=True, init_cameras=gtm)
    assert calls == [0]
    assert "audit" not in res and res["acceptance"]["observability"] is None
    assert res["decision"]["decision"] in ("PROCEED", "PROCEED_WITH_CAUTION", "DO_NOT_USE")
    assert engine.get("audit").fn.__name__ == "_check_audit"
    scn, gtm = _scenario()
    res = calibrate_scenario(scn, "radtan", fix_intrinsics=True, init_cameras=gtm)
    assert "audit" in res


def test_scenario_stages_argument_and_stage_log():
    scn, gtm = _scenario()
    opts = SolveOptions(fix_intrinsics=True)
    stages = insert_after(default_scenario_stages(opts), "metrics",
                          engine.FunctionStage("tag", lambda ctx: ctx.records.update(tag=1)))
    res = calibrate_scenario(scn, "radtan", fix_intrinsics=True, init_cameras=gtm,
                             stages=stages)
    assert res["tag"] == 1
    assert list(res)[:5] == ["rig", "models", "paths", "metrics", "tag"]


def test_scenario_solve_stages_reach_the_solve():
    seen = []
    stages = insert_after(default_solve_stages(SolveOptions()), "ba_global_joint",
                          engine.FunctionStage("after_c", lambda ctx: seen.append(
                              [r["stage"] for r in ctx.ba_log])))
    scn, gtm = _scenario()
    res = calibrate_scenario(scn, "radtan", fix_intrinsics=True, init_cameras=gtm,
                             solve_stages=stages, audit_gate="off")
    assert seen == [["a_object_poses", "b_group_extrinsics", "c_global_joint"]]
    assert res["acceptance"]["solver"]["final_stage"] == \
        res["rig"].solver_report["stages"][-1]["stage"]


def test_register_refuses_a_duplicate_name():
    with pytest.raises(ValueError, match="already registered"):
        register("ba_final")(lambda ctx: None)
    with pytest.raises(KeyError, match="no rig stage"):
        engine.get("no_such_stage")


def test_run_stages_accepts_plain_functions():
    ctx = RunContext(opts=SolveOptions(), obs=[], img_size={}, objects=[])
    run_stages([lambda c: c.extras.setdefault("n", 0), lambda c: c.extras.update(n=2)], ctx)
    assert ctx.extras["n"] == 2 and ctx.stages_run == ["<lambda>", "<lambda>"]


def test_structure_warning_still_points_at_the_caller():
    obj, obs, img, _, gtm = _rig(n_frame=8)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        calibrate_rig(obj, obs, img, fix_intrinsics=True,
                      front_end=make_fixed_intrinsic_front_end(gtm), structure_mode="free",
                      structure_rounds=1)
    hits = [w for w in wl if "unconstrained structure refinement" in str(w.message)]
    assert len(hits) == 1 and hits[0].filename == __file__
