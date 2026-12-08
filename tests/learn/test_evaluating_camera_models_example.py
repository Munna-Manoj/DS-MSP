"""examples/10_evaluating_camera_models.py: its verdict comes from the run, not from text."""

from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "examples/10_evaluating_camera_models.py"


def _load():
    spec = importlib.util.spec_from_file_location("evaluating_camera_models", _PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lens(name, eucm, ds, sweep):
    return {"name": name, "fov": 158.0, "rms": {"eucm": eucm, "ds": ds}, "kb_rms": 0.0,
            "cond": {"eucm": 781.0, "ds": 21.8}, "cos": {"eucm": 0.9962, "ds": 0.9088},
            "resid": {"eucm": 0.087, "ds": 0.417}, "alpha_sweep": sweep}


@pytest.mark.req("FR-ADAPT-001")
def test_summary_is_computed_from_the_measured_numbers():
    ex = _load()
    lenses = [_lens("benign", 0.0878, 0.0847, [(1.0, 0.0878, 0.6), (3.0, 0.0878, 0.6)]),
              _lens("demanding", 5.83, 11.9, [(1.0, 5.83, 1.0), (3.0, 2.18, 3.0),
                                              (8.0, 2.61, 5.7)])]
    cost = {"unproject_ms": {"kb": 9.5, "eucm": 2.9, "ds": 3.7}, "inner_share": 0.242}
    text = "\n".join(ex.summary_lines(lenses, cost, tol_px=0.5))
    for number in ("0.0878", "0.0847", "5.83", "11.9", "2.18", "2.61", "3.3x", "24%"):
        assert number in text
    assert "within 0.5 px: eucm, ds" in text
    assert "no candidate is within 0.5 px" in text
    assert "alpha<=8 gave 2.61 px, higher than a tighter bound" in text
    # Change the numbers and the verdict follows them.
    lenses[1]["rms"] = {"eucm": 0.3, "ds": 0.4}
    assert "no candidate" not in "\n".join(ex.summary_lines(lenses, cost, tol_px=0.5))


@pytest.mark.req("FR-ADAPT-001")
def test_example_prints_no_hard_coded_result_and_no_capacity_claim():
    ex = _load()
    # No residual written into the verdict by hand: every px value is formatted from data.
    assert not re.search(r"\d+\.\d+\s*(px|/)", inspect.getsource(ex.summary_lines))
    src = _PATH.read_text(encoding="utf-8").lower()
    for phrase in ("cannot", "can't", "lack of capacity", "capacity wall", "literally"):
        assert phrase not in src
