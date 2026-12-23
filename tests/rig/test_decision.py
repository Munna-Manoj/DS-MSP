"""One decision per rig calibration (FR-RIG-038), validation checks (FR-RIG-039), refusal
records (FR-RIG-040) and the report's pose convention."""

import itertools

import numpy as np
import pytest

from ds_msp.core.lie import so3_exp, so3_log
from ds_msp.rig.decision import (CAUTION, DO_NOT_USE, EXIT_CODE, LEVELS, PROCEED,
                                 add_validation, best_partners, decide, decide_level,
                                 decision_rank, empty_regions, frames_needed, weak_axis_advice)
from ds_msp.rig.validate import CHI2_3_P001, compare_sessions, pose_differences


def _T(rv, t):
    T = np.eye(4)
    T[:3, :3] = so3_exp(np.asarray(rv, float))
    T[:3, 3] = t
    return T


def _base(**kw):
    """A healthy 3-camera rig: every check passes."""
    rng = np.random.default_rng(0)
    corners = {c: np.c_[rng.uniform(0, 1000, 400), rng.uniform(0, 800, 400)] for c in range(3)}
    poses = {0: np.eye(4), 1: _T([0, 0.2, 0], [0.3, 0, 0]), 2: _T([0, -0.2, 0], [-0.3, 0, 0])}
    args = dict(
        per_camera={c: {"n": 400, "median": 0.3, "p95": 0.9, "inlier_rms": 0.4, "n_gross": 0}
                    for c in range(3)},
        img_size={c: (1000, 800) for c in range(3)}, corners_by_cam=corners,
        shared_frames={"0-1": 30, "0-2": 30, "1-2": 25}, poses_cam_to_ref=poses, ref_cam=0,
        solver={"final_status": "CONVERGED", "numerical_failures": [], "front_end_fallbacks": {},
                "frame_support": [], "unlinked_groups": []},
        gates={"audit_gate": "warn", "coverage_gate": "warn", "lens_gate": "warn",
               "crossval_gate": "off", "uncertainty_gate": "warn", "convergence_gate": "warn"},
        pass_px=1.0, warn_px=3.0, components=[[0, 1, 2]],
        validation={"cameras": [{"cam": 1, "status": "pass"}, {"cam": 2, "status": "pass"}]})
    args.update(kw)
    return args


pytestmark = pytest.mark.req("FR-RIG-038")


def test_healthy_rig_proceeds_with_exit_zero():
    d = decide(**_base())
    assert d["decision"] == PROCEED and d["exit_code"] == 0
    assert all(s == "ok" for s in d["cameras"].values())


def test_decision_is_the_worst_level_and_monotone():
    assert EXIT_CODE == {PROCEED: 0, CAUTION: 2, DO_NOT_USE: 3}
    for n in range(4):
        for levels in itertools.product(LEVELS, repeat=n):
            d = decide_level(levels)
            for extra in LEVELS:          # adding a reason never improves the decision
                assert decision_rank(decide_level(levels + (extra,))) >= decision_rank(d)
    assert decide_level([]) == PROCEED
    with pytest.raises(ValueError):
        decide_level(["fatal"])


def test_disconnected_camera_blocks_and_says_how_to_link_it():
    """Regression: a camera with no shared view was written at a placeholder with PASS/exit 0."""
    d = decide(**_base(components=[[0, 1], [2]], shared_frames={"0-1": 30}))
    assert d["decision"] == DO_NOT_USE and d["exit_code"] == 3
    r = next(r for r in d["reasons"] if r["code"] == "camera_not_linked")
    assert r["cams"] == [2] and r["level"] == "block"
    assert "same board at the same time" in r["fix"] and "camera 2" in r["fix"]
    assert d["cameras"]["2"] == "block" and d["cameras"]["0"] == "ok"


def test_unidentifiable_uncertainty_blocks_even_when_limits_are_unset():
    """Regression: all pairs unidentifiable (free DS) still reported within_limits / PASS."""
    pairs = {"0-1": {"identifiable": False, "rotation_sigma_deg_t": None, "centre_sigma_t": None},
             "0-2": {"identifiable": True, "rotation_sigma_deg_t": 0.01, "centre_sigma_t": 0.001}}
    d = decide(**_base(uncertainty={"pairs": pairs, "limits": {}}))
    assert d["decision"] == DO_NOT_USE
    assert [r["cams"] for r in d["reasons"] if r["code"] == "link_undetermined"] == [[1]]


def test_gross_corners_caution_without_blocking_a_robust_solution():
    """Regression: 10% gross corners (extrinsics moved <= 0.32 sigma) failed the fit verdict."""
    pc = _base()["per_camera"]
    pc[1] = {"n": 400, "median": 0.35, "p95": 20.0, "inlier_rms": 0.45, "n_gross": 40}
    d = decide(**_base(per_camera=pc))
    assert d["decision"] == CAUTION
    r = next(r for r in d["reasons"] if r["code"] == "camera_gross_corners")
    assert r["cams"] == [1] and "40 of camera 1" in r["what"]


def test_mostly_wrong_corners_block_and_point_at_frame_numbering():
    pc = _base()["per_camera"]
    pc[2] = {"n": 400, "median": 95.0, "p95": 300.0, "inlier_rms": 2.0, "n_gross": 396}
    d = decide(**_base(per_camera=pc))
    r = next(r for r in d["reasons"] if r["code"] == "camera_fit_bad")
    assert d["decision"] == DO_NOT_USE and r["cams"] == [2] and "frame numbering" in r["fix"]


def test_uncertain_link_names_partner_frames_and_motion():
    P = np.diag([1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 4e-4])       # weakest: centre along b's axis
    pairs = {"0-1": {"identifiable": True, "rotation_sigma_deg_t": 0.01, "centre_sigma_t": 0.02,
                     "covariance": P.tolist()},
             "0-2": {"identifiable": True, "rotation_sigma_deg_t": 0.01, "centre_sigma_t": 0.001}}
    unc = {"pairs": pairs, "limits": {"max_rotation_sigma_deg": 0.05, "max_centre_sigma": 0.005}}
    d = decide(**_base(uncertainty=unc))
    r = next(r for r in d["reasons"] if r["code"] == "link_uncertain")
    assert d["decision"] == CAUTION and r["cams"] == [1] and r["pair"] == "0-1"
    # 30 shared frames at 0.02 against 0.005: 30 * 16 - 30 = 450 more
    assert "about 450 more frames" in r["fix"] and "vary the board distance" in r["fix"]


def test_refusing_gate_blocks():
    d = decide(**_base(refusals=["accuracy gate refused calibration"]))
    assert d["decision"] == DO_NOT_USE
    assert any(r["code"] == "gate_refused" for r in d["reasons"])


def test_capture_helpers():
    pts = np.c_[np.random.default_rng(1).uniform(0, 333, 200), np.random.default_rng(2).uniform(0, 266, 200)]
    assert "top-left" not in empty_regions(pts, (1000, 800))
    assert "bottom-right" in empty_regions(pts, (1000, 800))
    assert empty_regions(np.zeros((0, 2)), (10, 10)) == ["top-left", "top", "top-right", "left",
                                                         "centre", "right", "bottom-left",
                                                         "bottom", "bottom-right"]
    assert frames_needed(10, 0.2, 0.1) == 30 and frames_needed(10, 0.05, 0.1) == 0
    assert frames_needed(0, 0.2, 0.1) is None
    poses = {0: np.eye(4), 1: _T([0, 0.1, 0], [0.1, 0, 0]), 2: _T([0, 2.5, 0], [0.1, 0, 0])}
    assert best_partners(0, poses, k=1) == [1]
    assert weak_axis_advice(None, None) is None
    tip = weak_axis_advice(np.diag([1e-6, 1e-6, 1e-2, 1e-6, 1e-2, 1e-6]), np.eye(3))
    assert "spread the board" in tip and "off-centre" in tip


@pytest.mark.req("FR-RIG-039")
def test_lens_disagreement_cautions_with_focal_change():
    lc = {"cameras": [{"cam": 1, "status": "inconsistent", "rotation_deg": 0.2, "centre": 0.015,
                       "z": 14.3, "focal_change_pct": -0.98}]}
    d = decide(**_base(lens_consistency=lc, fix_intrinsics=True,
                       uncertainty={"pairs": {}, "limits": {}}))
    r = next(r for r in d["reasons"] if r["code"] == "fixed_lens_disagrees")
    assert d["decision"] == CAUTION and r["cams"] == [1] and "-0.98%" in r["what"]
    assert any(r["code"] == "sigma_assumes_exact_lens" for r in d["reasons"])


@pytest.mark.req("FR-RIG-039")
def test_session_comparison_is_mahalanobis_per_axis():
    T0 = {0: np.eye(4), 1: _T([0, 0.3, 0], [0.2, 0, 0]), 2: _T([0, -0.3, 0], [-0.2, 0, 0])}
    T1 = {c: T.copy() for c, T in T0.items()}
    T1[2] = _T([0, -0.3, 0], [-0.2, 0, 0.004])              # camera 2 moved 4 mm in z
    cov = np.diag([1e-8] * 3 + [1e-6] * 3).tolist()          # 1 mm per axis per session
    pairs = {"0-1": {"covariance": cov}, "0-2": {"covariance": cov}}
    v = compare_sessions(T0, pairs, T1, pairs, 0)
    by = {r["cam"]: r for r in v["cameras"]}
    # 4 mm over sqrt(2) mm per axis: d^2 = 16 / 2 = 8 -> passes chi2(3) at p = 0.001 (16.27)
    assert by[2]["d2_centre"] == pytest.approx(8.0, rel=1e-6) and by[2]["status"] == "pass"
    T1[2] = _T([0, -0.3, 0], [-0.2, 0, 0.008])              # 8 mm: d^2 = 32 -> fails
    v = compare_sessions(T0, pairs, T1, pairs, 0)
    by = {r["cam"]: r for r in v["cameras"]}
    assert by[2]["status"] == "fail" and by[2]["d2_centre"] > CHI2_3_P001
    assert by[1]["status"] == "pass" and v["n_fail"] == 1
    d = add_validation(decide(**_base(validation=None)), v)
    assert d["decision"] == DO_NOT_USE and d["exit_code"] == 3
    assert [r["cams"] for r in d["reasons"] if r["code"] == "validation_disagrees"] == [[2]]
    assert not any(r["code"] == "not_validated" for r in d["reasons"])


@pytest.mark.req("FR-RIG-039")
def test_pose_differences_without_second_covariance_uses_the_first():
    T0 = {0: np.eye(4), 1: _T([0, 0.3, 0], [0.2, 0, 0])}
    T1 = {0: np.eye(4), 1: T0[1].copy()}
    T1[1][:3, :3] = T0[1][:3, :3] @ so3_exp(np.array([0.0, 0.0, 0.001]))   # 0.001 rad exactly
    rows = pose_differences(T0, T1, 0, {"0-1": {"covariance": np.eye(6).tolist()}})
    assert rows[0]["rotation_deg"] == pytest.approx(np.degrees(0.001), rel=1e-3)
    assert rows[0]["d2_centre"] is not None


def test_report_pose_axis_is_camera_to_reference():
    """Regression: the report's rotation axis was reference -> camera while its centre and the
    YAML pose are camera -> reference (stereo cam 1: axis +0.99 in the report, -0.992 in YAML)."""
    from ds_msp.rig.report import _extrinsics_data
    from ds_msp.rig.types import RigState
    T_c_g = {0: np.eye(4), 1: _T([0.0, 0.6, 0.1], [-0.3, 0.0, 0.05])}
    rig = RigState(cameras={0: None, 1: None}, T_c_g=T_c_g, ref_cam_id=0, object_poses={},
                   objects={}, img_size={})
    e = {x["cam_id"]: x for x in _extrinsics_data(rig, None)}[1]
    T_ref_c = np.linalg.inv(T_c_g[1])
    w = so3_log(T_ref_c[:3, :3])
    assert np.allclose(e["rot_axis"], w / np.linalg.norm(w))
    assert np.allclose(e["center_in_ref"], T_ref_c[:3, 3])
    assert np.allclose(e["T_ref_c"], T_ref_c)


def test_same_finding_on_several_cameras_is_one_line_with_the_worst_case():
    lc = {"cameras": [{"cam": c, "status": "inconsistent", "rotation_deg": 0.1 * c,
                       "centre": 0.01 * c, "z": float(c), "focal_change_pct": 0.5}
                      for c in (1, 2)]}
    d = decide(**_base(lens_consistency=lc, fix_intrinsics=True,
                       uncertainty={"pairs": {}, "limits": {}}))
    g = [r for r in d["reasons"] if r["code"] == "fixed_lens_disagrees"]
    assert len(g) == 1 and g[0]["cams"] == [1, 2] and len(g[0]["details"]) == 2
    assert "Worst: freeing camera 2" in g[0]["what"]
    assert d["cameras"]["1"] == d["cameras"]["2"] == "caution"


def test_formal_model_of_the_decision_is_present_and_complete():
    """formal/RigDecision.lean proves the decision rule this module implements (worst level,
    monotone, block forces exit 3, exit 0 iff all info); it must contain no unproved step."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "formal" / "RigDecision.lean").read_text()
    assert "sorry" not in src and "admit" not in src
    for thm in ("monotone_append", "block_forces_doNotUse", "proceed_iff",
                "same_levels_same_decision", "residual_invariant", "reference_link_pins",
                "refusal_forces_doNotUse", "unlinked_forces_doNotUse",
                "suppression_never_improves", "group_keeps_decision",
                "missing_camera_forces_doNotUse", "validation_failure_forces_doNotUse",
                "validation_keeps_other_reasons"):
        assert f"theorem {thm}" in src


@pytest.mark.req("FR-RIG-040")
def test_a_fired_refusing_gate_never_proceeds():
    """Regression: an uncertainty refusal on a link without the reference camera was dropped as
    modelled and the refused run reported PROCEED / exit 0."""
    d = decide(**_base(gate_refusals=["uncertainty gate refused this calibration: pair 1-2"]))
    assert d["decision"] == DO_NOT_USE and d["exit_code"] == 3
    assert any(r["code"] == "gate_refused" for r in d["reasons"])


@pytest.mark.req("FR-RIG-038")
def test_usage_errors_exit_one_not_the_caution_code():
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-m", "ds_msp.rig.cli"], capture_output=True, text=True)
    assert p.returncode == 1, p.stderr


@pytest.mark.req("FR-RIG-039")
def test_validation_fix_separates_flagged_lenses_from_mount_checks():
    """Session disagreements form one blocking item; its fix sends cameras whose fixed lens is
    already flagged to a per-unit lens calibration and the others to a mount check (no fitted
    size rule: the former 4x factor was measured on one rig only)."""
    rows = [{"cam": 2, "status": "fail", "rotation_deg": 0.11, "centre": 0.0035,
             "d2_rotation": 25.5, "d2_centre": 14.8, "why": "rotation"},
            {"cam": 1, "status": "fail", "rotation_deg": 0.30, "centre": 0.0021,
             "d2_rotation": 281.5, "d2_centre": 16.5, "why": "rotation"}]
    lc = {"cameras": [{"cam": 2, "status": "inconsistent", "rotation_deg": 0.2, "centre": 0.01,
                       "z": 5.0, "focal_change_pct": 0.5}]}
    d = decide(**_base(lens_consistency=lc, fix_intrinsics=True,
                       uncertainty={"pairs": {}, "limits": {}},
                       validation={"cameras": rows}))
    v = [r for r in d["reasons"] if r["code"] == "validation_disagrees"]
    assert d["decision"] == DO_NOT_USE and len(v) == 1 and v[0]["cams"] == [1, 2]
    assert "Worst: camera 1" in v[0]["what"]
    assert "camera 2: the fixed lens is also flagged" in v[0]["fix"]
    assert "camera 1: check the mount" in v[0]["fix"]


def test_disconnected_camera_is_the_headline_not_its_consequences():
    """Regression (tutorial, camera 4 cut off): the headline blamed a connected camera's
    singular uncertainty and repeated it for every connected camera; the cause came fifth."""
    pairs = {f"0-{c}": {"identifiable": False, "rotation_sigma_deg_t": None,
                        "centre_sigma_t": None} for c in (1, 2)}
    obs = {"findings": [{"kind": "intrinsic_weak", "cam": 2, "message": "cam2: cx weak"}]}
    d = decide(**_base(components=[[0, 1], [2]], shared_frames={"0-1": 30},
                       uncertainty={"pairs": pairs, "limits": {}}, observability=obs))
    assert d["reasons"][0]["code"] == "camera_not_linked"
    assert "camera 2 shares 0 frame" in d["headline"]
    assert not any(r["code"] == "link_undetermined" for r in d["reasons"])
    assert not any(r["code"].startswith("audit_") for r in d["reasons"])


def test_same_audit_finding_on_several_cameras_is_one_item():
    obs = {"findings": [{"kind": "focal_distortion_coupling", "cam": c,
                         "message": f"cam{c}: focal (fx,fy) and xi move together"}
                        for c in (0, 1, 2)]}
    d = decide(**_base(observability=obs))
    a = [r for r in d["reasons"] if r["code"] == "audit_focal_distortion_coupling"]
    assert len(a) == 1 and a[0]["cams"] == [0, 1, 2]
    assert a[0]["what"].startswith("cameras 0, 1, 2: focal (fx,fy) and xi")


def test_unset_limit_is_not_printed_as_none():
    P = np.diag([1e-8] * 5 + [4e-4])
    pairs = {"0-1": {"identifiable": True, "rotation_sigma_deg_t": 0.053, "centre_sigma_t": 0.001,
                     "covariance": P.tolist()},
             "0-2": {"identifiable": True, "rotation_sigma_deg_t": 0.01, "centre_sigma_t": 0.001}}
    d = decide(**_base(uncertainty={"pairs": pairs, "limits": {"max_rotation_sigma_deg": 0.05}}))
    r = next(r for r in d["reasons"] if r["code"] == "link_uncertain")
    assert "None" not in r["what"] and "limit 0.05 deg)" in r["what"]



# ---- regressions: validation must never pass vacuously; missing cameras block

def _moved_rig():
    T0 = {0: np.eye(4), 1: _T([0, 0.3, 0], [0.2, 0, 0]), 2: _T([0, -0.3, 0], [-0.2, 0, 0])}
    T1 = {c: T.copy() for c, T in T0.items()}
    T1[2] = _T([0, -0.3 + 0.35, 0], [-0.1, 0, 0])            # camera 2 moved 10 cm, 20 deg
    return T0, T1


@pytest.mark.req("FR-RIG-039")
@pytest.mark.parametrize("case", ["no_main_covariance", "no_check_covariance", "camera_missing"])
def test_validation_that_checked_nothing_never_proceeds(case):
    """Regression: these three inputs all reported "all N camera poses agree" with PROCEED."""
    T0, T1 = _moved_rig()
    cov = {"covariance": np.diag([1e-6] * 6).tolist()}
    pm = {"0-1": cov, "0-2": cov}
    pc = {"0-1": cov, "0-2": cov}
    if case == "no_main_covariance":
        pm = {}
    elif case == "no_check_covariance":
        pc = {"0-1": cov}
    else:
        del T1[2]
    v = compare_sessions(T0, pm, T1, pc, 0)
    d = add_validation(decide(**_base(validation=None)), v)
    assert d["decision"] != PROCEED and d["exit_code"] != 0
    assert not any(r["code"] == "validated" for r in d["reasons"])
    assert any(r["code"] == "validation_incomplete" and 2 in r["cams"] for r in d["reasons"])


@pytest.mark.req("FR-RIG-039")
def test_unusable_second_session_is_not_a_clean_validation():
    T0, _ = _moved_rig()
    cov = {"covariance": np.diag([1e-6] * 6).tolist()}
    v = compare_sessions(T0, {"0-1": cov, "0-2": cov}, T0, {"0-1": cov, "0-2": cov}, 0)
    v["second_session_decision"] = DO_NOT_USE
    d = add_validation(decide(**_base(validation=None)), v)
    assert d["decision"] == CAUTION
    assert any(r["code"] == "validation_session_unusable" for r in d["reasons"])


@pytest.mark.req("FR-RIG-039")
def test_pose_threshold_is_hotelling_with_bonferroni():
    from ds_msp.rig.validate import pose_threshold
    # one test, many frames -> the chi-square(3) limit at the family alpha
    assert pose_threshold(1, None, alpha=0.001) == pytest.approx(CHI2_3_P001, abs=1e-3)
    # fewer frames and more cameras both raise the bar; too few frames cannot be tested
    assert pose_threshold(38, 20) > pose_threshold(38, 200) > pose_threshold(2, 200)
    assert pose_threshold(2, 3) is None


@pytest.mark.req("FR-RIG-038")
def test_configured_camera_without_detections_blocks():
    """Regression: a configured camera that found no board vanished from the decision (exit as
    if the rig had one camera fewer)."""
    from ds_msp.rig.decision import add_missing_cameras
    d = add_missing_cameras(decide(**_base()), [3])
    assert d["decision"] == DO_NOT_USE and d["cameras"]["3"] == "block"
    assert any(r["code"] == "camera_no_data" and r["cams"] == [3] for r in d["reasons"])


def test_links_hidden_by_a_disconnected_camera_are_unverified_not_ok():
    pairs = {"0-1": {"identifiable": False, "rotation_sigma_deg_t": None,
                     "centre_sigma_t": None}}
    d = decide(**_base(components=[[0, 1], [2]], shared_frames={"0-1": 30},
                       uncertainty={"pairs": pairs, "limits": {}}))
    assert d["cameras"]["1"] == "unverified" and d["cameras"]["2"] == "block"


def test_grouping_keeps_the_set_of_levels():
    """formal/RigDecision.lean proves that lists with the same set of levels decide the same;
    this checks the premise for group_reasons on every grouped code."""
    from ds_msp.rig.decision import _GROUPED, group_reasons
    rs = [{"code": code, "level": lv, "what": f"camera {c}'s x", "fix": "f", "cams": [c],
           "score": float(c)} for code in list(_GROUPED) + ["audit_frame_weak"]
          for lv in ("caution", "info") for c in (1, 2)]
    assert {r["level"] for r in group_reasons(rs)} == {r["level"] for r in rs}


def _support(frame, *, supported=True, n=36, n_supported=36, gross_by_cam=None):
    gross_by_cam = gross_by_cam or {}
    return {"object_id": 0, "frame_id": frame, "threshold_px": 1.5, "min_support": 0.75,
            "supported": supported, "n_observed": n, "n_valid": n, "n_supported": n_supported,
            "support_fraction": n_supported / n, "truncated_cost": 0.0, "gross_px": 5.0,
            "n_gross": sum(g for g, _ in gross_by_cam.values()), "gross_by_cam": gross_by_cam}


@pytest.mark.req("FR-RIG-018")
def test_a_partly_misidentified_frame_is_named_even_below_the_gross_share():
    """8 gross corners in one frame are 2% of the camera: the robust solve down-weights them
    and the median stays clean, so the decision must name the frame rather than proceed."""
    base = _base()
    per_camera = dict(base["per_camera"])
    per_camera[1] = dict(per_camera[1], n_gross=8)
    solver = dict(base["solver"], frame_support=[
        _support(43), _support(44, n_supported=28, gross_by_cam={"1": [8, 36]})])
    d = decide(**_base(per_camera=per_camera, solver=solver))
    assert d["decision"] == CAUTION and d["exit_code"] == 2
    r = next(r for r in d["reasons"] if r["code"] == "camera_gross_corners")
    assert r["cams"] == [1] and "frame 44 (8 of 36)" in r["what"] and "frame 44" in r["fix"]
    assert d["headline"] == r["what"]


@pytest.mark.req("FR-RIG-018")
def test_frames_that_do_not_fit_are_named_and_not_reported_twice():
    base = _base()
    per_camera = dict(base["per_camera"])
    per_camera[0] = dict(per_camera[0], n_gross=4)    # 1% share, all in the unsupported frame
    solver = dict(base["solver"], frame_support=[
        _support(7), _support(44, supported=False, n_supported=4,
                              gross_by_cam={"0": [32, 36]})])
    d = decide(**_base(per_camera=per_camera, solver=solver))
    assert d["decision"] == CAUTION
    r = next(r for r in d["reasons"] if r["code"] == "frames_unsupported")
    assert "frame 44 (4 of 36 corners within 1.5 px)" in r["what"]
    assert not any(r["code"] == "camera_gross_corners" for r in d["reasons"])


def test_many_frames_are_counted_not_all_listed():
    from ds_msp.rig.decision import MAX_FRAMES_NAMED, _frame_list
    items = [(f, 1, 36) for f in range(MAX_FRAMES_NAMED + 3)]
    text = _frame_list(items, lambda f: f"{f[1]} of {f[2]}")
    assert text.count("frame ") == MAX_FRAMES_NAMED and text.endswith("and 3 more")


@pytest.mark.req("FR-RIG-045")
def test_some_held_lenses_are_named_and_the_rest_not_blamed():
    """With cameras 0 and 2 held and camera 1 estimated, the exact-lens note names the held
    cameras; a free camera moved by freeing the held lenses points at those lenses; shared
    copies are only a finding among held lenses (the caller passes those groups)."""
    lc = {"held_cameras": [0, 2],
          "cameras": [{"cam": 1, "status": "inconsistent", "rotation_deg": 0.2, "centre": 0.015,
                       "z": 6.1, "focal_change_pct": None},
                      {"cam": 2, "status": "inconsistent", "rotation_deg": 0.4, "centre": 0.03,
                       "z": 15.8, "focal_change_pct": -1.82}]}
    d = decide(**_base(lens_consistency=lc, fix_intrinsics=[0, 2], shared_intrinsics=[[0, 2]],
                       uncertainty={"pairs": {}, "limits": {}}))
    by = {}
    for r in d["reasons"]:
        by.setdefault(r["code"], []).append(r)
    (note,) = by["sigma_assumes_exact_lens"]
    assert note["cams"] == [0, 2]
    assert note["what"].startswith("the intrinsics of cameras 0, 2 were held fixed")
    (grouped,) = by["fixed_lens_disagrees"]                    # one line, per camera in details
    moved = {r["cams"][0]: r for r in grouped["details"]}
    assert "freeing the held lenses (cameras 0, 2) moves camera 1's pose" in moved[1]["what"]
    assert "-1.82%" in moved[2]["what"] and "freeing camera 2's lens" in moved[2]["what"]
    assert by["intrinsics_shared"][0]["cams"] == [0, 2]
    # every camera named is the all-held text, unchanged
    every = decide(**_base(fix_intrinsics={0, 1, 2}, uncertainty={"pairs": {}, "limits": {}}))
    plain = decide(**_base(fix_intrinsics=True, uncertainty={"pairs": {}, "limits": {}}))
    assert every == plain
    # an empty set holds nothing
    assert decide(**_base(fix_intrinsics=[])) == decide(**_base(fix_intrinsics=False))
