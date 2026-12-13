import json
import re
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


@pytest.mark.req("NFR-DOCS-002")
def test_omnidir(capsys, monkeypatch):
    cv = pytest.importorskip("cv2")
    if not hasattr(cv, "omnidir"):
        pytest.skip("Requires OpenCV contrib")
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root / "docs/assets/fisheye"))
    result = run_path(str(root / "docs_src/learn/opencv_fisheye_calibration/omnidir.py"))
    assert set(range(55)) - set(result["used"].ravel()) == {41}
    assert capsys.readouterr().out.splitlines() == [
        "Used 54 of 55 views",
        "Shift 1.1613  training RMS 0.5863 px",
        "Omitted view indices [41]",
    ]

    chapter = (root / "docs/learn/opencv_fisheye_calibration.md").read_text()
    model = json.loads(re.search("data-mei='([^']+)'", chapter)[1])
    np.testing.assert_allclose(model["K"], result["K"], atol=1e-5)
    np.testing.assert_allclose(model["D"], result["D"].ravel(), atol=1e-6)
    assert model["xi"] == pytest.approx(result["xi"].item())
    angles = np.radians([60, 85, 90, 95])
    points = np.column_stack((np.sin(angles), np.zeros(4), np.cos(angles)))
    uv, _ = cv.omnidir.projectPoints(
        points[None], np.zeros(3), np.zeros(3), result["K"], model["xi"], result["D"]
    )
    np.testing.assert_allclose(uv[0, :, 0], [455.35, 537.51, 553.56, 569.55], atol=0.01)
