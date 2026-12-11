"""The loss comparison must not silently use robust defaults for its L2 rows."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.req("NFR-DOCS-004")
def test_comparison_selects_l2_for_baseline_and_both_rejection_fits(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[2] / "examples/04_robust_vs_rejection.py"
    spec = importlib.util.spec_from_file_location("robust_loss_example", path)
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    # Keep enough corners after rejection to exercise the refit. One large residual
    # must be excluded, while each model is evaluated on the original observations.
    points = np.zeros((9, 3))
    pixels = np.zeros((9, 2))
    pixels[-1, 0] = 2.0
    model = SimpleNamespace(fx=190.0, project=lambda x: (np.zeros((len(x), 2)),
                                                      np.ones(len(x), dtype=bool)))
    observations = ([points], [pixels], [np.ones(9, dtype=bool)])
    calls = []

    def fit(seed, xs, uvs, masks, **kwargs):
        calls.append((kwargs, sum(map(len, xs))))
        return {"model": model, "poses": [(np.zeros(3), np.zeros(3))]}

    monkeypatch.setattr(example, "calibrate", fit)
    monkeypatch.setattr(example.os.path, "isdir", lambda _: True)
    monkeypatch.setattr(example.glob, "glob", lambda _: ["capture.png"])
    monkeypatch.setattr(example, "load_kalibr_with_resolution",
                        lambda *a, **kw: (model, (512, 512)))
    monkeypatch.setattr(example, "detect_aprilgrid", lambda *a, **kw: None)
    monkeypatch.setattr(example, "AprilGridTarget", lambda *a: SimpleNamespace(
        build_correspondences=lambda *a, **kw: observations))
    monkeypatch.setattr("sys.argv", [str(path), "--scales", "1"])

    example.main()

    assert [(kw.get("loss"), count) for kw, count in calls] == [
        ("linear", 9), ("cauchy", 9), ("linear", 9), ("linear", 8),
    ]
    assert calls[1][0]["f_scale"] == 0.5
    output = capsys.readouterr().out
    assert "8/9" in output
    assert "L2 (no robustness)" in output
