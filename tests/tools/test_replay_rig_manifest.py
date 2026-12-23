from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ds_msp.rig.provenance import sha256_file

pytestmark = pytest.mark.req("NFR-REPRO-002")


def _module():
    path = Path(__file__).resolve().parents[2] / "tools" / "replay_rig_manifest.py"
    spec = importlib.util.spec_from_file_location("replay_rig_manifest", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_replay_rewrites_only_destination_and_display_arguments(tmp_path):
    output = str(tmp_path / "new")
    args = _module().replay_args([
        "--config", "/data/calib.yml", "--set", "save_path=/old", "--set", "noise_bound=1",
        "--report", "/old/report.html", "--pass-px", "0.8",
    ], output)
    assert args[:2] == ["--config", "/data/calib.yml"]
    assert ["--set", "noise_bound=1"] == args[2:4]
    assert "save_path=/old" not in args
    assert f"save_path={output}" in args
    assert args.count("--report") == 1
    assert "--quiet" in args and "--no-webviewer" not in args
    assert args[args.index("--pass-px") + 1] == "0.8"


def test_input_verification_detects_content_change_and_respects_recorded_absence(tmp_path):
    present = tmp_path / "present.yml"
    absent = tmp_path / "absent.yml"
    present.write_text("value: 1\n", encoding="utf-8")
    manifest = {"inputs": {"files": [
        {"path": str(present), "exists": True, "sha256": sha256_file(present)},
        {"path": str(absent), "exists": False, "sha256": None},
    ]}}
    replay = _module()
    assert replay.verify_inputs(manifest) == []
    present.write_text("value: 2\n", encoding="utf-8")
    assert "changed" in replay.verify_inputs(manifest)[0]
    present.write_text("value: 1\n", encoding="utf-8")
    absent.write_text("now present\n", encoding="utf-8")
    assert "previously absent" in replay.verify_inputs(manifest)[0]


def test_comparison_ignores_dynamic_reports_but_checks_calibration_artifacts():
    original = {"inputs": {"observations": {"sha256": "obs"},
                           "target_geometry": {"sha256": "target"}},
                "outputs": {"cameras": {"sha256": "same"},
                            "report_json": {"sha256": "old-run-id"}}}
    replayed = {"inputs": {"observations": {"sha256": "obs"},
                           "target_geometry": {"sha256": "target"}},
                "outputs": {"cameras": {"sha256": "same"},
                            "report_json": {"sha256": "new-run-id"}}}
    replay = _module()
    assert replay.compare_manifests(original, replayed) == []
    replayed["outputs"]["cameras"]["sha256"] = "different"
    assert "cameras" in replay.compare_manifests(original, replayed)[0]


def test_comparison_ignores_the_evaluation_report_whose_title_names_the_run_folder():
    # evaluation.txt is headed with the run folder name, so a replay into a new folder
    # always writes different bytes; the calibration it describes is compared elsewhere.
    original = {"outputs": {"cameras": {"sha256": "same"},
                            "evaluation_txt": {"sha256": "titled-rig"}}}
    replayed = {"outputs": {"cameras": {"sha256": "same"},
                            "evaluation_txt": {"sha256": "titled-replay_01"}}}
    assert _module().compare_manifests(original, replayed) == []


def test_a_json_output_differing_only_in_float_round_off_still_reproduces(tmp_path):
    # Measured on the rig tutorial sample: a replay of the same code wrote an acceptance
    # file whose only change was the observability condition number, 7399397.099674754
    # vs 7399397.10003936 (relative 5e-11). A real change must still be reported.
    def write(name, cond, verdict):
        path = tmp_path / name
        path.write_text(json.dumps({"verdict": verdict,
                                    "observability": {"cond": cond, "gauge_ok": True}}))
        return {"path": str(path), "sha256": sha256_file(path)}

    original = {"outputs": {"acceptance": write("a.json", 7399397.099674754, "PASS")}}
    replayed = {"outputs": {"acceptance": write("b.json", 7399397.10003936, "PASS")}}
    replay = _module()
    assert replay.compare_manifests(original, replayed) == []
    replayed = {"outputs": {"acceptance": write("c.json", 7399397.099674754, "WARN")}}
    assert "acceptance" in replay.compare_manifests(original, replayed)[0]
    replayed = {"outputs": {"acceptance": write("d.json", 7400000.0, "PASS")}}
    assert "acceptance" in replay.compare_manifests(original, replayed)[0]


def test_missing_manifest_has_actionable_error_without_traceback(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "RESULTS" / "calibration_manifest.json"
    monkeypatch.setattr(sys, "argv", ["replay_rig_manifest.py", str(missing), "--verify-only"])

    assert _module().main() == 2

    stderr = capsys.readouterr().err
    assert f"REPLAY REFUSED: manifest not found: {missing}" in stderr
    assert "Pass the actual calibration_manifest.json" in stderr
    assert "Traceback" not in stderr


@pytest.mark.req("NFR-REPRO-002", "FR-RIG-044")
def test_a_config_replay_calibrates_again_and_the_save_dir_form_is_unchanged(tmp_path):
    """The original run is in the ledger of the machine that made it: a replay there would show
    it and run nothing, so a config replay passes --again."""
    module = _module()
    assert module.replay_args(["--config", "/data/calib.yml"], str(tmp_path))[-1] == "--again"
    assert "--again" not in module.replay_args(["scenario", "--save-dir", "/old"], str(tmp_path))
    assert module.replay_args(["--config", "/c.yml", "--again"], str(tmp_path)).count("--again") == 1


@pytest.mark.req("NFR-REPRO-002")
@pytest.mark.parametrize("code, says", [(1, "did not finish (exit 1)"), (4, "did not finish (exit 4)"),
                                        (2, "reproduced manifest missing"),
                                        (3, "reproduced manifest missing")])
def test_every_decision_is_compared_and_a_run_that_did_not_finish_is_named(tmp_path, monkeypatch,
                                                                           capsys, code, says):
    module = _module()
    manifest = tmp_path / "calibration_manifest.json"
    manifest.write_text(json.dumps({"inputs": {"files": []},
                                    "invocation": {"replay_argv": ["--config", "/c.yml"]}}))
    monkeypatch.setattr(module.subprocess, "run",
                        lambda *a, **kw: type("Done", (), {"returncode": code})())
    monkeypatch.setattr(sys, "argv", ["replay_rig_manifest.py", str(manifest),
                                      "--output", str(tmp_path / "new")])
    assert module.main() == 2
    assert says in capsys.readouterr().err
