from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


@pytest.mark.req("NFR-DOCS-002")
def test_two_pass(capsys, monkeypatch):
    cv = pytest.importorskip("cv2")
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root / "docs/assets/fisheye"))
    result = run_path(str(root / "docs_src/learn/opencv_fisheye_calibration/two_pass.py"))
    output = capsys.readouterr().out
    if cv.__version__ == "4.11.0":
        recorded = (root / "docs/assets/fisheye/run.txt").read_text()
        assert output == recorded
        assert recorded in (root / "docs/learn/opencv_fisheye_calibration.md").read_text()
    assert "train 0.5991 px  test 0.5728 px" in output
    assert "train 0.5929 px  test 0.5679 px" in output
    assert not result["zero"][2].any()
    assert not result["D1"].ravel()[1:].any()
    assert result["D2"].ravel()[1:].all()

    predict = result["score"].__globals__["predict"]
    for i, expected in [(1, 2578), (2, 2685)]:
        errors = np.concatenate([
            predict(result[f"K{i}"], result[f"D{i}"], x[0], u[0])
            for x, u in zip(*result["test"])
        ])
        assert np.count_nonzero(errors < 0.25) == expected

@pytest.mark.req("NFR-DOCS-002")
def test_radius_table(monkeypatch, capsys):
    cv = pytest.importorskip("cv2")
    if cv.__version__ != "4.11.0":
        pytest.skip("Diagnostic measured with OpenCV 4.11.0")
    assets = Path(__file__).resolve().parents[4] / "docs/assets/fisheye"
    monkeypatch.syspath_prepend(str(assets))
    run_path(str(assets / "compare.py"))
    assert capsys.readouterr().out == (assets / "slopes.txt").read_text()
