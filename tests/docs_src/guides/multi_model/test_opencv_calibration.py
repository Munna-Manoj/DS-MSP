"""Test the documented no-prior native fisheye calibration handoff."""
import numpy as np
import pytest

from docs_src.guides.multi_model.opencv_calibration import main

pytestmark = pytest.mark.req("NFR-DOCS-002", "FR-INTEROP-006")


def test_example_calibrates_and_exports_native_result(capsys):
    result = main()
    assert result.seed.status == "CONVERGED"
    assert result.seed.views == len(result.rvecs) == len(result.tvecs) == 12
    assert 0.05 < result.rms < 0.3
    assert np.isfinite(result.K).all() and np.isfinite(result.D).all()
    assert "RMS below 0.3 px: True" in capsys.readouterr().out
