"""A rig's starting lens, camera by camera (FR-UI-028, ADR-0038): Studio checks the per-camera
lens sources, has the library resolve them into the one file the rig CLI reads, and never
changes the user's choice to keep lenses fixed on its own."""
import os
import stat
import sys
import types

import pytest

pytest.importorskip("fastapi")

from ds_msp.io.mccalib import save_mccalib_detected_keypoints  # noqa: E402
from ds_msp.studio import configio  # noqa: E402
from ds_msp.studio.jobs import (JobError, JobManager, check_lens_sources,  # noqa: E402
                                held_per_camera)
from tests.rig._synth import make_rig  # noqa: E402

pytestmark = pytest.mark.req("FR-UI-028")


@pytest.fixture(scope="module")
def keypoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("studio_lens_sources")
    obj, obs, img_size, _ext, _models = make_rig(n_cam=2, n_frame=8, noise_px=0.05, seed=3,
                                                 multi_board=False)
    path = root / "capture" / "detected_keypoints_data.yml"
    path.parent.mkdir()
    save_mccalib_detected_keypoints(obs, obj, img_size, str(path))
    values = {"number_camera": 2, "number_board": 1, "number_x_square": 5, "number_y_square": 5,
              "square_size": 0.1, "keypoints_path": str(path), "camera_models": ["radtan"]}
    return root, values


@pytest.fixture
def resolver(monkeypatch):
    """A stand-in for ``ds_msp.rig.lens_sources``: records its call, writes a file."""
    calls = []

    def resolve_lens_sources(assignments, *, count, sizes, out_dir):
        calls.append({"assignments": assignments, "count": count, "sizes": sizes,
                      "out_dir": out_dir})
        out = os.path.join(str(out_dir), "starting_lenses.yml")
        with open(out, "w") as f:
            f.write("%YAML:1.0\n")
        return out

    module = types.ModuleType("ds_msp.rig.lens_sources")
    module.resolve_lens_sources = resolve_lens_sources
    monkeypatch.setitem(sys.modules, "ds_msp.rig.lens_sources", module)
    return calls


def _quiet_python(tmp_path):
    path = tmp_path / "fake_python.sh"
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_sources_are_checked_before_anything_is_created():
    _s, problems = check_lens_sources([{"camera": 0, "kind": "saved", "path": ""},
                                       {"camera": 1, "kind": "estimate"}], {"fix_intrinsic": True})
    assert {p["key"] for p in problems} == {"lens_sources.0", "fix_intrinsic"}
    assert "every camera" in next(p["message"] for p in problems if p["key"] == "fix_intrinsic")
    _s, problems = check_lens_sources([{"camera": 0, "kind": "magic"}], {})
    assert problems[0]["message"] == "unknown lens source"
    sources, problems = check_lens_sources([{"camera": 0, "kind": "estimate"}], {})
    assert sources is None and problems == []
    _s, problems = check_lens_sources([{"camera": 0, "kind": "file", "path": "/x.yaml"}],
                                      {"cam_params_path": "/y.yml"})
    assert problems[0]["key"] == "cam_params_path"


@pytest.mark.skipif(os.name != "posix", reason="uses a shell script as the interpreter")
def test_resolved_sources_become_the_rig_starting_lens_file(keypoints, resolver, tmp_path):
    root, values = keypoints
    work = tmp_path / "work"
    work.mkdir()
    mgr = JobManager([work, root], python=_quiet_python(tmp_path))
    sources = [{"camera": 0, "kind": "saved", "path": "/r/intrinsics.json"},
               {"camera": 1, "kind": "file", "path": "/r/camchain.yaml", "index": 0}]
    job = mgr.submit(0, "rig_from_saved", dict(values, fix_intrinsic=True, lens_sources=sources))
    folder = work / "rig_from_saved"
    assert resolver[0]["count"] == 2 and resolver[0]["out_dir"] == folder
    assert [a["kind"] for a in resolver[0]["assignments"]] == ["saved", "file"]
    text = (folder / configio.CONFIG_NAME).read_text()
    assert f'cam_params_path: "{folder / "starting_lenses.yml"}"' in text
    assert 'fix_intrinsic: "true"' in text                    # the user's choice, unchanged
    assert job.kind == "rig"


def test_an_estimated_camera_cannot_be_kept_fixed(keypoints, resolver, tmp_path):
    root, values = keypoints
    mgr = JobManager([tmp_path, root], python=_quiet_python(tmp_path))
    sources = [{"camera": 0, "kind": "saved", "path": "/r/intrinsics.json"},
               {"camera": 1, "kind": "estimate"}]
    with pytest.raises(JobError) as exc:
        mgr.submit(0, "mixed", dict(values, fix_intrinsic=True, lens_sources=sources))
    assert exc.value.problems[0]["key"] == "fix_intrinsic"
    assert not (tmp_path / "mixed").exists() and resolver == []
    # without fixing, a mix of saved and estimated lenses is fine
    mgr.submit(0, "mixed", dict(values, lens_sources=sources))
    assert resolver and (tmp_path / "mixed" / "starting_lenses.yml").is_file()


def test_the_rig_detector_choice_follows_the_rig_config(keypoints, monkeypatch, tmp_path):
    root, values = keypoints
    mgr = JobManager([tmp_path, root], python=_quiet_python(tmp_path))
    if "charuco_detector" not in configio.PROPERTIES:
        with pytest.raises(JobError) as exc:
            mgr.submit(0, "refined", dict(values, charuco_detector="refined"))
        assert exc.value.problems[0]["key"] == "charuco_detector"
        mgr.submit(0, "plain", dict(values, charuco_detector="standard"))   # nothing to refuse
        monkeypatch.setitem(configio.PROPERTIES, "charuco_detector",
                            {"type": "string", "enum": ["standard", "refined", "edge"],
                             "x-group": "boards"})
    mgr.submit(0, "refined", dict(values, charuco_detector="refined"))
    assert 'charuco_detector: "refined"' in (tmp_path / "refined" / configio.CONFIG_NAME).read_text()


@pytest.mark.skipif(os.name != "posix", reason="uses a shell script as the interpreter")
def test_saved_lenses_on_a_version_without_the_resolver_are_refused(keypoints, monkeypatch, tmp_path):
    root, values = keypoints
    monkeypatch.setitem(sys.modules, "ds_msp.rig.lens_sources", None)     # import fails
    mgr = JobManager([tmp_path, root], python=_quiet_python(tmp_path))
    with pytest.raises(JobError) as exc:
        mgr.submit(0, "old", dict(values, lens_sources=[{"camera": 0, "kind": "saved", "path": "/r/i.json"}]))
    assert exc.value.problems[0]["key"] == "lens_sources" and not (tmp_path / "old").exists()


@pytest.mark.req("FR-RIG-045")
def test_held_sources_become_fix_intrinsic_per_camera(keypoints, resolver, tmp_path):
    """A source marked "keep these values fixed" holds that camera only; the config gets
    fix_intrinsic_per_camera and keeps fix_intrinsic as the user set it."""
    root, values = keypoints
    sources = [{"camera": 0, "kind": "saved", "path": "/r/intrinsics.json", "hold": True},
               {"camera": 1, "kind": "estimate"}]
    checked, problems = check_lens_sources(sources, values)
    assert problems == [] and checked[0]["hold"] is True and "hold" not in checked[1]
    assert held_per_camera(checked, values) == [1, 0]
    assert held_per_camera(checked, dict(values, fix_intrinsic=True)) is None   # all held anyway
    mgr = JobManager([tmp_path, root], python=_quiet_python(tmp_path))
    mgr.submit(0, "held", dict(values, lens_sources=sources))
    text = (tmp_path / "held" / configio.CONFIG_NAME).read_text()
    assert "fix_intrinsic_per_camera: [ 1, 0 ]" in text and "fix_intrinsic:" not in text
    assert resolver[0]["assignments"][0]["hold"] is True


@pytest.mark.req("FR-RIG-045")
def test_an_estimated_source_cannot_be_held():
    _s, problems = check_lens_sources([{"camera": 0, "kind": "estimate", "hold": True},
                                       {"camera": 1, "kind": "saved", "path": "/r/a.json"}], {})
    assert [p["key"] for p in problems] == ["lens_sources.0"]
    assert "cannot be kept fixed" in problems[0]["message"]
    _s, problems = check_lens_sources(
        [{"camera": 0, "kind": "saved", "path": "/r/a.json", "hold": True}],
        {"fix_intrinsic_per_camera": [1]})
    assert [p["key"] for p in problems] == ["fix_intrinsic_per_camera"]
