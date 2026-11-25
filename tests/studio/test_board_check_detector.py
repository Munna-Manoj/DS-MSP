"""Studio board checks detect with the same ChArUco setting the calibration will use."""
import pytest

from ds_msp.detect.charuco import DEFAULT_DETECTOR
from ds_msp.studio import photos

pytestmark = pytest.mark.req("FR-CALIB-012")


@pytest.mark.parametrize("values, level, legacy", [
    ({}, DEFAULT_DETECTOR, True),
    ({"charuco_detector": "", "charuco_legacy": ""}, DEFAULT_DETECTOR, True),
    ({"charuco_detector": "edge"}, "edge", True),
    ({"charuco_detector": "Standard", "charuco_legacy": False}, "standard", False),
    ({"charuco_legacy": "false"}, DEFAULT_DETECTOR, False),
])
def test_board_detectors_follow_the_settings(monkeypatch, values, level, legacy):
    seen = {}
    monkeypatch.setattr(photos, "make_detectors",
                        lambda specs, **kw: seen.update(kw) or ["detector"])
    assert photos.board_detectors(values, ["spec"]) == ["detector"]
    assert seen == {"detector": level, "legacy": legacy}
