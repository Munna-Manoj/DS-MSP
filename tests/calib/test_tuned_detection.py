"""The ``tuned`` ChArUco detector setting reaches every detection path (FR-CALIB-012):
single-camera config, ``detect_folder``, ``detect_rig``, the rig board-level detection used by
target reconstruction, and the rig config file."""
import warnings

import cv2
import pytest

from ds_msp.calib import config as calib_config
from ds_msp.detect import charuco
from ds_msp.detect.charuco import BoardSpec, single_board_object
from ds_msp.rig import calib_param, reconstruct
from ds_msp.rig.config_schema import PROPERTIES, RIG_CHARUCO_TUNED_DEFAULT

pytestmark = pytest.mark.req("FR-CALIB-012")

# Odd square counts: the legacy and current marker patterns coincide, so the rendered board
# is detected whatever ``legacy`` is.
SPEC = BoardSpec(n_x=5, n_y=5, length_square=0.04, length_marker=0.03, square_size=0.04)


def _min_markers(detectors):
    return {d.getCharucoParameters().minMarkers for d in detectors}


def _write_board(path):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
    board = cv2.aruco.CharucoBoard((SPEC.n_x, SPEC.n_y), SPEC.length_square,
                                   SPEC.length_marker, dictionary)
    cv2.imwrite(str(path), board.generateImage((600, 600), marginSize=30))


@pytest.fixture
def spy(monkeypatch):
    """Record the ``tuned`` value of every detector set built through ``make_detectors``."""
    calls = []
    real = charuco.make_detectors

    def _spy(specs, *, legacy=True, tuned=False):
        calls.append(tuned)
        return real(specs, legacy=legacy, tuned=tuned)

    monkeypatch.setattr(charuco, "make_detectors", _spy)
    monkeypatch.setattr(reconstruct, "make_detectors", _spy)
    monkeypatch.setattr(charuco._TLS, "dets", None, raising=False)
    monkeypatch.setattr(reconstruct._TLS, "dets", None, raising=False)
    return calls


def test_make_detectors_tuned_sets_charuco_parameters():
    assert _min_markers(charuco.make_detectors([SPEC], tuned=True)) == {1}
    assert _min_markers(charuco.make_detectors([SPEC], tuned=False)) == {2}
    assert all(d.getCharucoParameters().tryRefineMarkers
               for d in charuco.make_detectors([SPEC], tuned=True))


@pytest.mark.parametrize("tuned", [True, False])
def test_thread_detector_cache_is_keyed_on_tuned(tuned):
    specs = [SPEC]
    assert _min_markers(charuco._thread_detectors(specs, True, tuned)) == {1 if tuned else 2}
    assert _min_markers(charuco._thread_detectors(specs, True, not tuned)) == \
        {2 if tuned else 1}


@pytest.mark.parametrize("tuned", [True, False])
def test_detect_folder_honours_tuned(tmp_path, spy, tuned):
    _write_board(tmp_path / "000001.png")
    obs = charuco.detect_folder(str(tmp_path), [SPEC], single_board_object(SPEC), 0, tuned=tuned)
    assert spy == [tuned]
    assert len(obs) == 1 and len(obs[0].point_rows) == 16


@pytest.mark.parametrize("tuned", [True, False])
@pytest.mark.parametrize("workers", [1, 2])
def test_detect_rig_honours_tuned(tmp_path, spy, tuned, workers):
    for cam in (1, 2):
        d = tmp_path / f"Cam_{cam:03d}"
        d.mkdir()
        _write_board(d / "000001.png")
        _write_board(d / "000002.png")
    obs, sizes = charuco.detect_rig(str(tmp_path), [0, 1], [SPEC], single_board_object(SPEC),
                                    workers=workers, tuned=tuned)
    assert spy and set(spy) == {tuned}
    assert len(obs) == 4 and sizes == {0: (600, 600), 1: (600, 600)}


@pytest.mark.parametrize("tuned", [True, False])
def test_rig_board_detection_honours_tuned(tmp_path, spy, tuned):
    d = tmp_path / "Cam_001"
    d.mkdir()
    _write_board(d / "000001.png")
    board_obs, _ = reconstruct.detect_board_obs_images(str(tmp_path), [0], [SPEC], workers=1,
                                                       tuned=tuned)
    assert spy == [tuned] and len(board_obs) == 1


@pytest.mark.parametrize("fn", ["reconstruct_from_images", "reconstruct_objects_from_images"])
def test_rig_reconstruction_forwards_tuned(monkeypatch, fn):
    seen = {}

    class _Stop(Exception):
        pass

    def _capture(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(reconstruct, "detect_board_obs_images", _capture)
    with pytest.raises(_Stop):
        getattr(reconstruct, fn)("/nowhere", [0], [SPEC], tuned=True)
    assert seen["tuned"] is True


def _rig_config(tmp_path, line=""):
    path = tmp_path / "calib_param.yml"
    path.write_text(f"%YAML:1.0\nnumber_camera: 1\nroot_path: \"{tmp_path}\"\n{line}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calib_param.load_config(str(path))


@pytest.mark.parametrize("line,expected", [('charuco_tuned: "true"', True),
                                           ('charuco_tuned: "false"', False),
                                           ("charuco_tuned: 1", True),
                                           ("", RIG_CHARUCO_TUNED_DEFAULT)])
def test_rig_config_parses_charuco_tuned(tmp_path, line, expected):
    assert _rig_config(tmp_path, line).charuco_tuned is expected


def test_rig_config_schema_default_matches_loader(tmp_path):
    assert PROPERTIES["charuco_tuned"]["default"] is RIG_CHARUCO_TUNED_DEFAULT
    assert PROPERTIES["charuco_tuned"]["x-group"] == "boards"
    assert "charuco_tuned" in calib_param._KNOWN_KEYS


def test_rig_override_sets_charuco_tuned(tmp_path):
    path = tmp_path / "calib_param.yml"
    path.write_text("%YAML:1.0\nnumber_camera: 1\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = calib_param.load_config(str(path), {"charuco_tuned": "true"})
    assert cfg.charuco_tuned is True


@pytest.mark.parametrize("tuned", [True, False])
def test_rig_detection_uses_config_setting(tmp_path, monkeypatch, tuned):
    cfg = _rig_config(tmp_path, f'charuco_tuned: "{str(tuned).lower()}"')
    seen = {}
    monkeypatch.setattr(calib_param, "detect_rig",
                        lambda *a, **k: seen.update(k) or ([], {}))
    calib_param._detect_obs(cfg, single_board_object(SPEC))
    assert seen["tuned"] is tuned


def test_single_camera_default_is_tuned(tmp_path):
    assert calib_config.CHARUCO_TUNED_DEFAULT is True
    assert calib_config.BoardConfig().tuned is calib_config.CHARUCO_TUNED_DEFAULT
    for tuned, expected in ((None, 1), (False, 2), (True, 1)):
        board = {"type": "charuco", "rows": 4, "cols": 4, "square_size": 0.04,
                 "length_marker": 0.03}
        if tuned is not None:
            board["tuned"] = tuned
        cfg = calib_config.CalibConfig(board=calib_config.BoardConfig(**board))
        built = calib_config.build_board(cfg)
        assert _min_markers(built._detectors) == {expected}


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
