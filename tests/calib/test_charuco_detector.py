"""One ChArUco detector setting, ``standard`` / ``refined`` / ``edge``, reaches every detection
path (FR-CALIB-012): single-camera config, ``detect_folder``, ``detect_rig``, the rig
board-level detection used by target reconstruction, and the rig config file."""
import warnings

import cv2
import pytest

from ds_msp.calib import config as calib_config
from ds_msp.detect import charuco
from ds_msp.detect.charuco import BoardSpec, single_board_object
from ds_msp.rig import calib_param, reconstruct
from ds_msp.rig.config_schema import (DETECTOR_VALUES, PROPERTIES,
                                      RIG_CHARUCO_DETECTOR_DEFAULT)

pytestmark = pytest.mark.req("FR-CALIB-012")

# Odd square counts: the legacy and current marker patterns coincide, so the rendered board
# is detected whatever ``legacy`` is.
SPEC = BoardSpec(n_x=5, n_y=5, length_square=0.04, length_marker=0.03, square_size=0.04)

#: level -> (minMarkers, tryRefineMarkers, cornerRefinementMethod)
EXPECTED = {
    "standard": (2, False, cv2.aruco.CORNER_REFINE_NONE),
    "refined": (2, True, cv2.aruco.CORNER_REFINE_SUBPIX),
    "edge": (1, True, cv2.aruco.CORNER_REFINE_SUBPIX),
}


def _settings(detectors):
    out = set()
    for d in detectors:
        cp, dp = d.getCharucoParameters(), d.getDetectorParameters()
        out.add((cp.minMarkers, cp.tryRefineMarkers, dp.cornerRefinementMethod))
    return out


def _write_board(path):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
    board = cv2.aruco.CharucoBoard((SPEC.n_x, SPEC.n_y), SPEC.length_square,
                                   SPEC.length_marker, dictionary)
    cv2.imwrite(str(path), board.generateImage((600, 600), marginSize=30))


@pytest.fixture
def spy(monkeypatch):
    """Record the resolved level of every detector set built through ``make_detectors``."""
    calls = []
    real = charuco.make_detectors

    def _spy(specs, *, legacy=True, detector=None, tuned=None):
        calls.append(charuco.detector_level(detector, tuned=tuned))
        return real(specs, legacy=legacy, detector=detector, tuned=tuned)

    monkeypatch.setattr(charuco, "make_detectors", _spy)
    monkeypatch.setattr(reconstruct, "make_detectors", _spy)
    monkeypatch.setattr(charuco._TLS, "dets", None, raising=False)
    monkeypatch.setattr(reconstruct._TLS, "dets", None, raising=False)
    return calls


def test_levels_and_defaults_agree_everywhere():
    assert charuco.DETECTOR_LEVELS == tuple(DETECTOR_VALUES) == tuple(EXPECTED)
    assert charuco.DEFAULT_DETECTOR == "refined"
    assert calib_config.CHARUCO_DETECTOR_DEFAULT == charuco.DEFAULT_DETECTOR
    assert RIG_CHARUCO_DETECTOR_DEFAULT == charuco.DEFAULT_DETECTOR
    assert PROPERTIES["charuco_detector"]["default"] == RIG_CHARUCO_DETECTOR_DEFAULT
    assert PROPERTIES["charuco_detector"]["enum"] == DETECTOR_VALUES
    assert PROPERTIES["charuco_detector"]["x-group"] == "boards"
    assert "charuco_detector" in calib_param._KNOWN_KEYS


@pytest.mark.parametrize("level", list(EXPECTED))
def test_each_level_builds_its_detector_parameters(level):
    assert _settings(charuco.make_detectors([SPEC, SPEC], detector=level)) == {EXPECTED[level]}


def test_older_tuned_flag_maps_to_edge_or_standard():
    assert _settings(charuco.make_detectors([SPEC], tuned=True)) == {EXPECTED["edge"]}
    assert _settings(charuco.make_detectors([SPEC], tuned=False)) == {EXPECTED["standard"]}
    assert _settings(charuco.make_detectors([SPEC])) == {EXPECTED["standard"]}
    assert charuco.detector_level("refined", tuned=True) == "refined"   # the level wins
    with pytest.raises(ValueError, match="standard, refined, edge"):
        charuco.make_detectors([SPEC], detector="fancy")


def test_thread_detector_cache_is_keyed_on_level():
    specs = [SPEC]
    for level in ("edge", "standard", "refined", "edge"):
        assert _settings(charuco._thread_detectors(specs, True, level)) == {EXPECTED[level]}


@pytest.mark.parametrize("level", list(EXPECTED))
def test_detect_folder_honours_the_level(tmp_path, spy, level):
    _write_board(tmp_path / "000001.png")
    obs = charuco.detect_folder(str(tmp_path), [SPEC], single_board_object(SPEC), 0,
                                detector=level)
    assert spy == [level]
    assert len(obs) == 1 and len(obs[0].point_rows) == 16


@pytest.mark.parametrize("level", list(EXPECTED))
@pytest.mark.parametrize("workers", [1, 2])
def test_detect_rig_honours_the_level(tmp_path, spy, level, workers):
    for cam in (1, 2):
        d = tmp_path / f"Cam_{cam:03d}"
        d.mkdir()
        _write_board(d / "000001.png")
        _write_board(d / "000002.png")
    obs, sizes = charuco.detect_rig(str(tmp_path), [0, 1], [SPEC], single_board_object(SPEC),
                                    workers=workers, detector=level)
    assert spy and set(spy) == {level}
    assert len(obs) == 4 and sizes == {0: (600, 600), 1: (600, 600)}


@pytest.mark.parametrize("level", list(EXPECTED))
def test_rig_board_detection_honours_the_level(tmp_path, spy, level):
    d = tmp_path / "Cam_001"
    d.mkdir()
    _write_board(d / "000001.png")
    board_obs, _ = reconstruct.detect_board_obs_images(str(tmp_path), [0], [SPEC], workers=1,
                                                       detector=level)
    assert spy == [level] and len(board_obs) == 1


@pytest.mark.parametrize("fn", ["reconstruct_from_images", "reconstruct_objects_from_images"])
def test_rig_reconstruction_forwards_the_level(monkeypatch, fn):
    seen = {}

    class _Stop(Exception):
        pass

    def _capture(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(reconstruct, "detect_board_obs_images", _capture)
    with pytest.raises(_Stop):
        getattr(reconstruct, fn)("/nowhere", [0], [SPEC], detector="edge")
    assert seen["detector"] == "edge"


def _rig_config(tmp_path, line="", overrides=None):
    path = tmp_path / "calib_param.yml"
    path.write_text(f"%YAML:1.0\nnumber_camera: 1\nroot_path: \"{tmp_path}\"\n{line}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calib_param.load_config(str(path), overrides)


@pytest.mark.parametrize("line,expected", [('charuco_detector: "standard"', "standard"),
                                           ('charuco_detector: "edge"', "edge"),
                                           ('charuco_detector: "Refined"', "refined"),
                                           ("", RIG_CHARUCO_DETECTOR_DEFAULT)])
def test_rig_config_parses_charuco_detector(tmp_path, line, expected):
    assert _rig_config(tmp_path, line).charuco_detector == expected


def test_rig_config_override_and_bad_value(tmp_path):
    assert _rig_config(tmp_path, overrides={"charuco_detector": "edge"}).charuco_detector == "edge"
    with pytest.raises(ValueError, match="standard, refined, edge"):
        _rig_config(tmp_path, 'charuco_detector: "tuned"')


@pytest.mark.parametrize("level", list(EXPECTED))
def test_rig_detection_uses_config_setting(tmp_path, monkeypatch, level):
    cfg = _rig_config(tmp_path, f'charuco_detector: "{level}"')
    seen = {}
    monkeypatch.setattr(calib_param, "detect_rig",
                        lambda *a, **k: seen.update(k) or ([], {}))
    calib_param._detect_obs(cfg, single_board_object(SPEC))
    assert seen["detector"] == level


@pytest.mark.parametrize("line,expected", [("", True), ('charuco_legacy: "false"', False)])
def test_rig_legacy_pattern_is_a_config_key_and_reaches_detection(tmp_path, monkeypatch, line,
                                                                   expected):
    cfg = _rig_config(tmp_path, line)
    assert cfg.charuco_legacy is expected
    assert PROPERTIES["charuco_legacy"]["default"] is True
    seen = {}
    monkeypatch.setattr(calib_param, "detect_rig",
                        lambda *a, **k: seen.update(k) or ([], {}))
    calib_param._detect_obs(cfg, single_board_object(SPEC))
    assert seen["legacy"] is expected


def _built(monkeypatch, **board):
    monkeypatch.setattr(calib_config, "_TUNED_WARNED", False)
    b = calib_config.BoardConfig(type="charuco", rows=4, cols=4, square_size=0.04,
                                 length_marker=0.03, **board)
    return calib_config.build_board(calib_config.CalibConfig(board=b))


@pytest.mark.parametrize("board,expected", [({}, "refined"),
                                            ({"charuco_detector": "standard"}, "standard"),
                                            ({"charuco_detector": "edge"}, "edge"),
                                            ({"charuco_detector": "edge", "tuned": False}, "edge")])
def test_single_camera_level(monkeypatch, board, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        built = _built(monkeypatch, **board)
    assert _settings(built._detectors) == {EXPECTED[expected]}


@pytest.mark.parametrize("tuned,expected", [(True, "edge"), (False, "standard")])
def test_single_camera_tuned_is_read_with_one_warning(monkeypatch, tuned, expected):
    with pytest.warns(FutureWarning, match="superseded"):
        built = _built(monkeypatch, tuned=tuned)
    assert _settings(built._detectors) == {EXPECTED[expected]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # warned once only
        b = calib_config.BoardConfig(type="charuco", rows=4, cols=4, square_size=0.04,
                                     length_marker=0.03, tuned=tuned)
        assert calib_config.charuco_detector(b) == expected


def test_single_camera_config_file_reads_the_level(tmp_path):
    path = tmp_path / "calib_config.yml"
    path.write_text("board:\n  type: charuco\n  rows: 4\n  cols: 4\n  square_size: 0.04\n"
                    "  charuco_detector: edge\ncamera_model: kb\n")
    cfg = calib_config.load_config(str(path))
    assert calib_config.charuco_detector(cfg.board) == "edge"
