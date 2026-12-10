"""Full calibration deliverable (rig/report.py full_report_data/render_full_report/
write_report_files, FR-RIG-023): the terminal report and the persisted
calibration_report.txt/.json render from ONE data dict, so their content is identical by
construction — these tests pin that contract, plus the informativeness of each section
(intrinsics with 1-sigma, extrinsics vs reference, trust layer, verdict).
"""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from ds_msp.core.lie import so3_exp
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig import bundle
from ds_msp.rig import report as rpt
from ds_msp.rig.accuracy import accuracy_metrics, accuracy_profile_from_dict
from ds_msp.rig.audit import audit_rig
from ds_msp.rig.certify import certify_rotations
from ds_msp.rig.cli import _report_and_exit_code
from ds_msp.rig.types import ObjectObs, RigState

from ._synth import make_object

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _consistent_rig(n_cam=2, n_frame=6):
    """A rig whose observations, poses, and extrinsics are exactly consistent (zero
    reprojection error), so every report number is meaningful and deterministic."""
    w, h, f = 640, 480, 520.0
    cams = {c: RadTanModel(f, f, w / 2, h / 2, -0.05, 0.01, 0.0, 0.0, 0.0)
            for c in range(n_cam)}
    T1 = np.eye(4)
    T1[:3, :3] = so3_exp(np.array([0.0, 0.6, 0.0]))
    T1[:3, 3] = [0.45, 0.0, 0.25]
    obj = make_object({0: np.eye(4), 1: T1})   # genuinely 3D target: focals observable
    gt_ext = {0: np.eye(4)}
    for c in range(1, n_cam):
        T = np.eye(4)
        T[:3, :3] = so3_exp(np.array([0.0, np.deg2rad(8.0 * c), 0.0]))
        T[:3, 3] = [0.15 * c, 0.0, 0.0]
        gt_ext[c] = T
    rng = np.random.default_rng(0)
    poses, obs = {}, []
    for fr in range(n_frame):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        T_g_o = np.eye(4)
        T_g_o[:3, :3] = so3_exp(ax * rng.uniform(-0.4, 0.4))
        T_g_o[:3, 3] = [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2),
                        rng.uniform(1.8, 2.4)]
        poses[(0, fr)] = T_g_o
        Xg = (T_g_o[:3, :3] @ obj.pts_3d.T).T + T_g_o[:3, 3]
        for c in range(n_cam):
            Xc = (gt_ext[c][:3, :3] @ Xg.T).T + gt_ext[c][:3, 3]
            uv, valid = cams[c].project(Xc)
            inb = valid & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            rows = np.where(inb)[0]
            if len(rows) < 6:
                continue
            obs.append(ObjectObs(cam_id=c, frame_id=fr, object_id=0, point_rows=rows,
                                 pts_2d=uv[rows], T_c_o=gt_ext[c] @ T_g_o))
    rig = RigState(cameras=cams, T_c_g=gt_ext, ref_cam_id=0, object_poses=poses,
                   objects={0: obj}, img_size={c: (w, h) for c in range(n_cam)})
    return rig, SimpleNamespace(name="synthetic-report", object_obs=obs)


def _full_data(rig, scn, *, with_cov=True):
    per_cam, overall = rpt.camera_and_overall_stats(rig, scn.object_obs)
    level, message = rpt.verdict(overall)
    models = {c: rig.cameras[c].name for c in rig.cameras}
    cov = bundle.parameter_covariance(rig, scn.object_obs, fix_intrinsics=False) \
        if with_cov else None
    profile = accuracy_profile_from_dict({
        "schema": "ds-msp-rig-accuracy-profile", "schema_version": 1,
        "name": "report-roi", "length_unit": "m",
        "roi": {"frame": "pair_source_camera", "points": [[0, 0, 2], [0, 0, 10]]},
        "required_pairs": [], "limits": {"task_space_p95_max": 0.01},
    })
    accuracy = accuracy_metrics(
        rig.T_c_g,
        ground_truth_world_to_camera=rig.T_c_g,
        profile=profile)
    return rpt.full_report_data(
        rig, scn, models, per_cam, overall, level, message,
        metrics={"max_rms_px": overall.rms, "accuracy": accuracy},
        audit=audit_rig(rig, scn.object_obs),
        certificate=certify_rotations(rig, scn.object_obs), covariance=cov,
        output_files={"mccalib_output_dir": "/out"})


@pytest.mark.req("FR-RIG-023")
def test_saved_txt_is_verbatim_the_rendered_report_and_json_roundtrips(tmp_path):
    rig, scn = _consistent_rig()
    data = _full_data(rig, scn)
    paths = rpt.write_report_files(str(tmp_path), data)
    with open(paths["report_txt"]) as f:
        assert f.read() == rpt.render_full_report(data, color=False) + "\n"
    with open(paths["report_json"]) as f:
        assert json.load(f) == data     # jsonify is exact: load-back equals the source dict


@pytest.mark.req("FR-RIG-023")
def test_report_sections_are_informative_and_numbers_correct():
    rig, scn = _consistent_rig()
    data = _full_data(rig, scn)
    text = rpt.render_full_report(data, color=False)

    # verdict + zero-error distribution on an exactly-consistent rig
    assert "reprojection fit (training data only):" in text and " PASS " in text
    assert data["fit"]["basis"] == "training reprojection error distribution"
    assert data["overall_errors_px"]["median"] < 1e-9

    # intrinsics: every model parameter present, with a 1-sigma bound from the clustered cov
    for p in ("fx", "fy", "cx", "cy", "k1"):
        assert f"{p}=" in text
    assert "±" in text and "frame-clustered" in text
    fx = next(p for e in data["intrinsics"] if e["cam_id"] == 0
              for p in e["params"] if p["name"] == "fx")
    assert fx["value"] == pytest.approx(520.0) and fx["sigma"] is not None

    # extrinsics: cam 1's center in the ref frame reproduces the GT 0.15-unit baseline
    e1 = next(e for e in data["extrinsics"] if e["cam_id"] == 1)
    assert e1["baseline"] == pytest.approx(0.15, abs=1e-9)
    assert e1["rot_deg"] == pytest.approx(8.0, abs=1e-9)
    assert e1["rot_sigma_deg_rss"] is not None
    assert "extrinsics" in text and "(reference)" in text

    # Accuracy is truth-referenced and task-space-specific, not inferred from reprojection.
    assert "independent ground truth: EVALUATED" in text
    assert "exact ROI displacement (m)" in text
    assert data["metrics"]["accuracy"]["ground_truth"]["summary"]["task_space"]["max"] == 0.0

    # trust layer: audit line + certificate verdict, capture summary counts
    assert "observability:" in text and "certificate:" in text and "CERTIFIED" in text
    assert data["capture"]["n_cameras"] == 2
    assert data["capture"]["n_corners"] == sum(len(o.point_rows) for o in scn.object_obs)


@pytest.mark.req("FR-RIG-023")
def test_color_render_differs_only_by_ansi_codes():
    rig, scn = _consistent_rig()
    data = _full_data(rig, scn, with_cov=False)
    assert _ANSI.sub("", rpt.render_full_report(data, color=True)) == \
        rpt.render_full_report(data, color=False)
    # without covariance the report says how to get uncertainties instead of showing stale ones
    assert "report_covariance" in rpt.render_full_report(data, color=False)


@pytest.mark.req("FR-RIG-023", "NFR-REPRO-002")
@pytest.mark.parametrize("width", [60, 100])
def test_cli_tail_prints_the_same_content_it_persists(tmp_path, capsys, monkeypatch, width):
    monkeypatch.setattr("ds_msp.rig.cli.terminal_width", lambda: width)
    rig, scn = _consistent_rig()
    models = {c: rig.cameras[c].name for c in rig.cameras}
    code = _report_and_exit_code(
        rig, scn, models, str(tmp_path), pass_px=1.0, warn_px=3.0, html_path=None,
        audit=audit_rig(rig, scn.object_obs),
        certificate=certify_rotations(rig, scn.object_obs),
        covariance=bundle.parameter_covariance(rig, scn.object_obs, fix_intrinsics=False),
        metrics={"max_rms_px": 0.0})
    assert code == 0
    out = _ANSI.sub("", capsys.readouterr().out)
    with open(tmp_path / "evaluation.txt") as f:
        page = f.read().rstrip("\n")
    assert "RESULT:" in page
    report_data = json.loads((tmp_path / "calibration_report.json").read_text())
    from ds_msp.rig.evaluation import render_evaluation
    # Both views use the saved data; terminal layout adapts to its available width.
    assert page == render_evaluation(report_data)
    terminal_page = render_evaluation(report_data, width=width)
    assert terminal_page in out
    assert max(map(len, terminal_page.splitlines())) <= width
    with open(tmp_path / "calibration_report.txt") as f:      # the full report, from the same data
        assert f.read().rstrip("\n") == rpt.render_full_report(report_data, color=False)
    manifest_path = tmp_path / "calibration_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["outputs"]["calibration_report_json"]["sha256"]
    report_data = json.loads((tmp_path / "calibration_report.json").read_text())
    assert report_data["provenance"]["run_id"] == manifest["run_id"]
    assert str(manifest_path) in report_data["output_files"].values()


@pytest.mark.req("FR-CALIB-012")
def test_report_records_the_detector_setting(tmp_path):
    rig, scn = _consistent_rig()
    per_cam, overall = rpt.camera_and_overall_stats(rig, scn.object_obs)
    level, message = rpt.verdict(overall)
    models = {c: rig.cameras[c].name for c in rig.cameras}
    assert rpt.full_report_data(rig, scn, models, per_cam, overall, level,
                                message)["detector"] is None
    data = rpt.full_report_data(rig, scn, models, per_cam, overall, level, message,
                                detector={"charuco_detector": "refined"})
    paths = rpt.write_report_files(str(tmp_path), data)
    with open(paths["report_json"]) as f:
        assert json.load(f)["detector"] == {"charuco_detector": "refined"}
