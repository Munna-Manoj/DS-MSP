"""Mirrored test for docs_src/rig/weak_links/list_links.py (tutorial 06)."""
import json

import pytest

from docs_src.rig.weak_links import list_links

pytestmark = pytest.mark.req("NFR-DOCS-002")


def test_lists_only_pairs_that_share_frames(tmp_path, capsys):
    links = [{"pair": "0-1", "shared_frames": 15, "rotation_sigma_deg": 0.0299},
             {"pair": "0-2", "shared_frames": 0, "rotation_sigma_deg": 0.0397},
             {"pair": "3-4", "shared_frames": 3, "rotation_sigma_deg": 0.0528}]
    (tmp_path / "calibration_report.json").write_text(json.dumps({"decision": {"links": links}}))
    list_links.main(str(tmp_path))
    assert capsys.readouterr().out.splitlines() == [
        "0 and 1: 15 shared frames, rotation 1-sigma 0.0299 deg",
        "3 and 4:  3 shared frames, rotation 1-sigma 0.0528 deg"]


def test_names_each_pair_by_its_cameras(tmp_path, capsys):
    links = [{"pair": "3-4", "shared_frames": 3, "rotation_sigma_deg": 0.0424}]
    names = {"3": "Cam_004", "4": "Cam_005"}
    (tmp_path / "calibration_report.json").write_text(
        json.dumps({"camera_names": names, "decision": {"links": links}}))
    list_links.main(str(tmp_path))
    assert capsys.readouterr().out.splitlines() == [
        "Cam_004 and Cam_005:  3 shared frames, rotation 1-sigma 0.0424 deg"]
