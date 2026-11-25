"""structure_mode free needs a multi-board target (FR-RIG-026): on one board the solver would
run no per-corner refinement at all, so the config is refused instead of silently ignored."""
import warnings

import pytest

from ds_msp.rig.calib_param import load_config

pytestmark = pytest.mark.req("FR-RIG-026")


def _load(tmp_path, boards, extra):
    path = tmp_path / "calib_param.yml"
    path.write_text(f"%YAML:1.0\nnumber_camera: 1\nnumber_board: {boards}\n{extra}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_config(str(path))


@pytest.mark.parametrize("extra", ['structure_mode: "free"', 'refine_structure: "true"'])
def test_free_on_a_single_board_is_refused(tmp_path, extra):
    with pytest.raises(ValueError, match="structure_mode free moves each corner of a "
                                         "multi-board target; with one board use bend"):
        _load(tmp_path, 1, extra)


@pytest.mark.parametrize("boards,mode", [(2, "free"), (1, "bend"), (1, "rigid"), (1, "off")])
def test_other_combinations_load(tmp_path, boards, mode):
    assert _load(tmp_path, boards, f'structure_mode: "{mode}"').structure_mode == mode
