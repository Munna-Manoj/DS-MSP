"""Synthetic regressions for the meaning of stereo uncertainty at FOV boundaries."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from ds_msp.io.mccalib import save_mccalib_cameras  # noqa: E402
from ds_msp.models.radtan import RadTanModel  # noqa: E402
from ds_msp.studio import scene  # noqa: E402
from ds_msp.studio.server import create_app  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-018")


def make_pair(folder, converging=False, zero_baseline=False):
    folder.mkdir(parents=True, exist_ok=True)
    angles = [-np.pi / 3, np.pi / 3] if converging else [0., 0.]
    centers = [np.array([-1., 0., 0.]), np.array([1., 0., 0.])]
    if zero_baseline:
        centers[1] = centers[0].copy()
    poses = {}
    for c, (angle, center) in enumerate(zip(angles, centers)):
        R = cv2.Rodrigues(np.array([0., angle, 0.]))[0]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, -R @ center
        poses[c] = T
    camera = RadTanModel(fx=800., fy=800., cx=400., cy=300.)
    rig = SimpleNamespace(cameras={0: camera, 1: camera}, T_c_g=poses,
                          img_size={0: (800, 600), 1: (800, 600)})
    save_mccalib_cameras(rig, str(folder / 'calibrated_cameras_data.yml'))
    (folder / 'calibration_report.json').write_text(json.dumps({
        'extrinsics': [{'cam_id': c, 'T_c_ref': T.tolist()} for c, T in poses.items()],
        'intrinsics': [{'cam_id': c, 'width': 800, 'height': 600} for c in poses],
    }))
    (folder / 'calibration_acceptance.json').write_text(json.dumps({
        'extrinsic_uncertainty': {'t_factor': 1., 'pairs': {'0-1': {
            'covariance': np.diag([1e-8] * 3 + [1e-6] * 3).tolist()}}}}))


@pytest.mark.parametrize("a,b", [(0, 1), (1, 0)])
def test_distance_sweep_never_substitutes_coordinate_transfer(tmp_path, a, b):
    make_pair(tmp_path, converging=True)
    inside = scene.task_answer(tmp_path, a, b, 1.0)
    assert inside["ok"] and inside["mode"] == "triangulate"
    assert inside["from_pixels"]["depth"] > 0
    for distance in (10.0, 50.0):
        outside = scene.task_answer(tmp_path, a, b, distance)
        assert not outside["ok"] and "outside" in outside["reason"]
        assert not {"depth", "sideways", "curve"}.intersection(outside)
    assert scene.task_transfer(tmp_path, a, b, 50.0)["ok"]


def test_visible_parallel_pair_keeps_depth_growth_and_pixel_noise(tmp_path):
    make_pair(tmp_path)
    near = scene.task_answer(tmp_path, 0, 1, 5.0)
    far = scene.task_answer(tmp_path, 0, 1, 10.0)
    assert near["ok"] and far["ok"] and far["mode"] == "triangulate"
    assert far["depth"] > near["depth"] > 0
    assert far["from_pixels"]["depth"] > 0


@pytest.mark.parametrize("dimension", [None, 0, -1, float("nan"), "800"])
def test_unverifiable_image_bounds_cannot_pass_visibility(tmp_path, dimension):
    make_pair(tmp_path)
    path = tmp_path / "calibration_report.json"
    report = json.loads(path.read_text())
    if dimension is None:
        report["intrinsics"].pop()
    else:
        report["intrinsics"][1]["width"] = dimension
    path.write_text(json.dumps(report))
    doc = scene.task_answer(tmp_path, 0, 1, 5.0)
    assert not doc["ok"] and "dimensions" in doc["reason"]
    assert "depth" not in doc


def test_degenerate_pair_has_no_transfer_fallback(tmp_path):
    make_pair(tmp_path, zero_baseline=True)
    doc = scene.task_answer(tmp_path, 0, 1, 5.0)
    assert not doc["ok"] and "depth" not in doc


def test_curve_stops_at_sampled_visibility_gaps(tmp_path, monkeypatch):
    def sample(folder, a, b, distance, noise):
        return ({"ok": False} if distance == 3.0 else
                {"ok": True, "distance": distance, "depth": distance**2, "sideways": distance})
    monkeypatch.setattr(scene, "task_uncertainty", sample)
    curve = scene.task_curve(tmp_path, 0, 1, 0.5, [5., 3., 1., 4., 2.], anchor_distance=4.5)
    assert [p["distance"] for p in curve] == [4., 4.5, 5.]
    assert scene.task_curve(tmp_path, 0, 1, 0.5, [1., 3., 5.], anchor_distance=3.) == []


@pytest.mark.parametrize("a,b", [(0, 1), (1, 0)])
def test_api_omits_accuracy_and_curve_outside_shared_view(tmp_path, a, b):
    folder = tmp_path / "run"
    make_pair(folder, converging=True)
    with TestClient(create_app([str(tmp_path)], read_only=True)) as client:
        params = {"id": "0:run", "a": a, "b": b, "distance": 1.0}
        response = client.get("/api/run/task", params=params)
        assert response.status_code == 200
        doc = response.json()
        assert doc["ok"] and doc["mode"] == "triangulate" and doc["curve"]
        assert any(p["distance"] == 1.0 for p in doc["curve"])
        assert all(scene.task_uncertainty(folder, a, b, p["distance"])["ok"] for p in doc["curve"])
        params["distance"] = 50.0
        response = client.get("/api/run/task", params=params)
        assert response.status_code == 200
        doc = response.json()
        assert not doc["ok"] and not {"depth", "sideways", "curve"}.intersection(doc)
