"""NFR-REPRO-002: attributable rig outputs, reference runtime, and replay contract."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ds_msp.rig import provenance as prov
from ds_msp.rig.types import ObjectObs

from ._synth import make_object

pytestmark = pytest.mark.req("NFR-REPRO-002")


def _scenario(tmp_path):
    source = tmp_path / "points.yml"
    source.write_text("points: test\n", encoding="utf-8")
    obj = make_object({0: np.eye(4)})
    obs = ObjectObs(cam_id=0, frame_id=3, object_id=0,
                    point_rows=np.array([0, 2, 4]),
                    pts_2d=np.array([[10.25, 20.5], [30.0, 40.0], [50.0, 60.0]]))
    scn = SimpleNamespace(name="manifest-test", object=obj, object_obs=[obs],
                          img_size={0: (640, 480)})
    return scn, obj, source


def test_manifest_records_effective_inputs_environment_and_source_hash(tmp_path):
    scn, obj, source = _scenario(tmp_path)
    manifest = prov.build_manifest(
        scn, configuration={"models": ["radtan"], "seed": 7}, source_paths=[source],
        replay_argv=["--config", str(source)], seed=7, input_objects=obj)

    assert manifest["schema"] == prov.SCHEMA
    assert manifest["schema_version"] == 1
    assert len(manifest["run_id"]) == 20
    assert manifest["inputs"]["observations"]["n_corners"] == 3
    assert len(manifest["inputs"]["observations"]["sha256"]) == 64
    assert len(manifest["inputs"]["target_geometry"]["sha256"]) == 64
    assert manifest["inputs"]["files"][0]["sha256"] == prov.sha256_file(source)
    assert manifest["environment"]["packages"]["numpy"]
    assert "matches" in manifest["environment"]["reference"]
    assert manifest["invocation"]["seed"] == 7


@pytest.mark.req("NFR-REPRO-002", "FR-RIG-025")
def test_manifest_records_the_photos_a_run_reads_and_names_the_files_it_left_out(tmp_path):
    """Only photos the run chooses are inputs (hashed); a depth file, a note and a cut-off photo
    in a camera folder are named with the reason, and a folder that is no camera is not read."""
    import cv2

    for cam in ("Cam_001", "Cam_002"):
        (tmp_path / cam).mkdir()
        for k in range(2):
            cv2.imwrite(str(tmp_path / cam / f"{k:04d}.png"), np.full((40, 60), 90 + k, np.uint8))
    cv2.imwrite(str(tmp_path / "Cam_001" / "0001_depth.tiff"), np.ones((40, 60), np.float32))
    (tmp_path / "Cam_002" / "notes.txt").write_text("lab notes\n", encoding="utf-8")
    (tmp_path / "Cam_002" / "0002.png").write_bytes((tmp_path / "Cam_002" / "0000.png").read_bytes()[:40])
    (tmp_path / "extras").mkdir()
    cv2.imwrite(str(tmp_path / "extras" / "0000.png"), np.zeros((40, 60), np.uint8))

    photos, left_out = prov.capture_inputs(tmp_path, "Cam_", 2)
    assert photos == [str(tmp_path / c / f"{k:04d}.png") for c in ("Cam_001", "Cam_002") for k in range(2)]
    assert [(Path(r["path"]).relative_to(tmp_path).as_posix(), r["reason"]) for r in left_out] == [
        ("Cam_001/0001_depth.tiff", "not readable as a photo, such as raw or depth data"),
        ("Cam_002/0002.png", "cut off before its end"),
        ("Cam_002/notes.txt", "not an image")]
    assert all(r["size_bytes"] == os.path.getsize(r["path"]) for r in left_out)
    assert prov.capture_inputs(None, "Cam_", 2) == ([], [])

    scn, obj, _source = _scenario(tmp_path)
    manifest = prov.build_manifest(scn, source_paths=photos, input_objects=obj, left_out=left_out)
    assert [f["path"] for f in manifest["inputs"]["files"]] == photos
    assert all(f["sha256"] for f in manifest["inputs"]["files"])
    assert manifest["inputs"]["left_out"] == left_out


def test_effective_input_digest_changes_for_one_pixel_or_target_coordinate(tmp_path):
    scn, obj, _source = _scenario(tmp_path)
    obs_before = prov.observation_digest(scn)["sha256"]
    target_before = prov.target_geometry_digest(obj)["sha256"]
    scn.object_obs[0].pts_2d[0, 0] += 1e-6
    assert prov.observation_digest(scn)["sha256"] != obs_before
    obj.pts_3d[0, 0] += 1e-9
    assert prov.target_geometry_digest(obj)["sha256"] != target_before


def test_manifest_writer_hashes_outputs_and_excludes_itself(tmp_path):
    scn, obj, source = _scenario(tmp_path)
    artifact = tmp_path / "calibrated.yml"
    artifact.write_text("answer: 42\n", encoding="utf-8")
    path = tmp_path / prov.MANIFEST_NAME
    manifest = prov.build_manifest(scn, source_paths=[source], input_objects=obj)
    prov.write_manifest(path, manifest, {"calibrated": artifact, "manifest": path})

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["outputs"]["calibrated"]["sha256"] == prov.sha256_file(artifact)
    assert "manifest" not in loaded["outputs"]
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_reference_lock_and_shipped_profile_cannot_drift():
    root = Path(__file__).resolve().parents[2]
    pins = {}
    for line in (root / "requirements-production.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==", 1)
            pins[name] = version
    assert pins == prov.load_reference_environment()["packages"]


def test_git_dirty_means_tracked_change_while_untracked_paths_are_separate(tmp_path, monkeypatch):
    # A pre-push hook must not redirect this temporary repository to the caller.
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("committed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked.txt"], check=True)
    subprocess.run([
        "git", "-C", str(tmp_path), "-c", "user.name=Test", "-c",
        "user.email=test@example.invalid", "commit", "-qm", "initial",
    ], check=True)
    (tmp_path / "dataset.bin").write_bytes(b"input")
    package_subdir = tmp_path / "package" / "module"
    package_subdir.mkdir(parents=True)
    state = prov._git_state(package_subdir)
    assert state["dirty"] is False
    assert state["n_changed_paths"] == 0
    assert state["n_untracked_paths"] == 1
    tracked.write_text("modified\n", encoding="utf-8")
    assert prov._git_state(tmp_path)["dirty"] is True
