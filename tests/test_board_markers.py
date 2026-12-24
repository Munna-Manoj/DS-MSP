"""Any OpenCV marker dictionary and any supported AprilTag family, from the printed sheet to
the detector, the store key and the rig config, and a generated board file read by the rig."""

import shutil
import subprocess

import numpy as np
import pytest

from ds_msp.boards import AprilGrid, Charuco
from ds_msp.calib.config import build_board, load_config
from ds_msp.cli import run
from ds_msp.data.boards import BoardSpec
from ds_msp.markers import (APRILGRID_FAMILIES, DICTIONARIES, aprilgrid_family, dictionary_name,
                            marker_count)
from ds_msp.rig import calib_param, config_schema

pytestmark = pytest.mark.req("FR-BOARDS-001")


def _page(target, tmp_path):
    pytest.importorskip("reportlab")
    if not shutil.which("pdftoppm"):
        pytest.skip("Needs Poppler")
    target.export_pdf(tmp_path / "target.pdf")
    target.export_config(tmp_path / "target.yml")
    subprocess.run(["pdftoppm", "-r", "101.6", "-singlefile", "-gray", tmp_path / "target.pdf",
                    tmp_path / "page"], check=True)
    return str(tmp_path / "page.pgm"), load_config(str(tmp_path / "target.yml"))


def test_names():
    assert dictionary_name(None) == dictionary_name("") == "DICT_6X6_1000"
    assert dictionary_name("4x4_50") == dictionary_name("dict_4X4_50") == "DICT_4X4_50"
    assert dictionary_name("apriltag_36H11") == "DICT_APRILTAG_36h11"
    with pytest.raises(ValueError, match="DICT_4X4_50"):
        dictionary_name("DICT_8X8_1")
    assert aprilgrid_family("tag25h9") == aprilgrid_family("25h9") == "t25h9"
    with pytest.raises(ValueError, match="t16h5"):
        aprilgrid_family("t36h10")
    assert config_schema.DICTIONARY_VALUES == list(DICTIONARIES)
    assert {marker_count(d) for d in APRILGRID_FAMILIES.values()} == {30, 35, 587}


@pytest.mark.integration
@pytest.mark.parametrize("dictionary", DICTIONARIES)
def test_every_dictionary_prints_and_is_detected(dictionary, tmp_path):
    """A 4 x 4 board (8 markers) fits even the 30 tags of 16h5; detected with its own
    dictionary it gives all 9 corners, and with the usual one nothing, unless it is a 6x6
    dictionary, whose markers are the first of DICT_6X6_1000."""
    image, cfg = _page(Charuco((4, 4), 30, 22.5, dictionary=dictionary), tmp_path)
    assert cfg.board.dictionary == dictionary
    (obs,) = build_board(cfg).detect([image])
    assert obs.visibility.sum() == 9
    cfg.board.dictionary = "DICT_6X6_1000"
    assert bool(build_board(cfg).detect([image])) == dictionary.startswith("DICT_6X6_")


@pytest.mark.integration
@pytest.mark.parametrize("family", APRILGRID_FAMILIES)
def test_every_aprilgrid_family_prints_and_is_detected(family, tmp_path):
    pytest.importorskip("aprilgrid")
    image, cfg = _page(AprilGrid((3, 4), family=family), tmp_path)
    assert cfg.board.family == family
    (obs,) = build_board(cfg).detect([image])
    uv, xy = obs.pixels[obs.visibility], obs.points_3d[obs.visibility, :2]
    assert len(uv) == 48
    np.testing.assert_allclose(np.ptp(uv, axis=0), 4000 * np.ptp(xy, axis=0), atol=1)


def test_sheet_names_its_markers():
    from ds_msp.boards import render

    what, _ = render.describe(Charuco(dictionary="5x5_250").config())
    assert "DICT_5X5_250" in what
    what, _ = render.describe(AprilGrid(family="t16h5", tags=(5, 6)).config())
    assert what.startswith("AprilGrid 16h5 5 × 6 tags")


@pytest.mark.parametrize("make, message", [
    (lambda: Charuco((11, 11), dictionary="DICT_4X4_50"), "has only 50 markers; this board needs 60"),
    (lambda: Charuco(first_id=40, dictionary="DICT_4X4_50"), "first ID must be 0 to 33"),
    (lambda: Charuco(dictionary="DICT_9X9"), "Unknown marker dictionary"),
    (lambda: AprilGrid((6, 6), family="t16h5"), "16h5 has 30 distinct tags"),
    (lambda: Charuco(dictionary="DICT_4X4_50").sheets(3), "first ID must be 0 to 33"),
])
def test_markers_must_fit_the_dictionary(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_store_key_covers_the_dictionary():
    from ds_msp.detect import store

    spec = BoardSpec(5, 7, 0.03, 0.0225, 0.03)
    key = store.settings_key([spec], legacy=True, detector="refined")
    other = BoardSpec(5, 7, 0.03, 0.0225, 0.03, dictionary="DICT_5X5_100")
    assert store.settings_key([other], legacy=True, detector="refined") != key
    same = BoardSpec(5, 7, 0.03, 0.0225, 0.03, dictionary="6x6_1000")
    assert store.settings_key([same], legacy=True, detector="refined") == key


def _rig_config(tmp_path, text):
    p = tmp_path / "calib_param.yml"
    p.write_text("%YAML:1.0\n---\nnumber_camera: 2\n" + text)
    return str(p)


def test_rig_config_reads_the_dictionary(tmp_path):
    cfg = calib_param.load_config(_rig_config(tmp_path, "charuco_dictionary: \"DICT_4X4_250\"\n"))
    assert [b.dictionary for b in cfg.boards] == ["DICT_4X4_250"]
    cfg = calib_param.load_config(_rig_config(tmp_path, "number_board: 2\n"
                                              "charuco_dictionary_per_board: [\"5x5_100\", \"DICT_7X7_50\"]\n"))
    assert [b.dictionary for b in cfg.boards] == ["DICT_5X5_100", "DICT_7X7_50"]
    assert calib_param.load_config(_rig_config(tmp_path, "")).boards[0].dictionary == "DICT_6X6_1000"
    with pytest.raises(ValueError, match="Unknown marker dictionary"):
        calib_param.load_config(_rig_config(tmp_path, "charuco_dictionary: \"DICT_3X3\"\n"))
    with pytest.raises(ValueError, match="has 1 entries but number_board is 2"):
        calib_param.load_config(_rig_config(tmp_path, "number_board: 2\n"
                                            "charuco_dictionary_per_board: [\"DICT_4X4_50\"]\n"))


def test_rig_reads_a_generated_board_file(tmp_path):
    """The board.yml of ds-msp board sets the rig's board keys, so photos of that board
    calibrate without copying any number by hand."""
    target = Charuco((6, 8), 25, 18, dictionary="DICT_5X5_100", first_id=24, legacy=False)
    (tmp_path / "board").mkdir()
    target.export_config(tmp_path / "board" / "board.yml")
    cfg = calib_param.load_config(_rig_config(tmp_path, "board_file: \"board/board.yml\"\n"))
    (spec,) = cfg.boards
    assert (spec.n_x, spec.n_y, spec.dictionary, spec.id_offset) == (6, 8, "DICT_5X5_100", 24)
    assert (spec.square_size, spec.length_square, spec.length_marker) == (0.025, 0.025, 0.018)
    assert cfg.charuco_legacy is False and cfg.length_unit == "m"
    # the same value in the config is fine, a different one is refused, --set still wins
    same = _rig_config(tmp_path, "board_file: \"board/board.yml\"\nnumber_x_square: 6\n")
    assert calib_param.load_config(same).boards[0].n_x == 6
    clash = _rig_config(tmp_path, "board_file: \"board/board.yml\"\nnumber_x_square: 5\n")
    with pytest.raises(ValueError, match="number_x_square is set in both"):
        calib_param.load_config(clash)
    assert calib_param.load_config(clash, {"number_x_square": "7"}).boards[0].n_x == 7
    AprilGrid().export_config(tmp_path / "april.yml")
    with pytest.raises(ValueError, match="no rig section.*aprilgrid"):
        calib_param.load_config(_rig_config(tmp_path, "board_file: \"april.yml\"\n"))
    with pytest.raises(ValueError, match="board_file"):
        calib_param.load_config(_rig_config(tmp_path, "board_file: \"missing.yml\"\n"))


@pytest.mark.integration
def test_board_command_chooses_markers(tmp_path, capsys):
    pytest.importorskip("reportlab")
    assert run(["board", "charuco", str(tmp_path / "c"), "--dictionary", "4x4_100"]) == 0
    assert "set board_file to this board.yml" in capsys.readouterr().out
    assert load_config(str(tmp_path / "c" / "board.yml")).board.dictionary == "DICT_4X4_100"
    assert run(["board", "aprilgrid", str(tmp_path / "a"), "--family", "t25h9",
                "--grid", "4", "5"]) == 0
    assert load_config(str(tmp_path / "a" / "board.yml")).board.family == "t25h9"
    assert run(["board", "charuco", str(tmp_path / "x"), "--dictionary", "DICT_4X4_50",
                "--grid", "11", "11"]) == 2 and not (tmp_path / "x").exists()
    with pytest.raises(SystemExit):
        run(["board", "checkerboard", str(tmp_path / "y"), "--dictionary", "DICT_4X4_50"])
