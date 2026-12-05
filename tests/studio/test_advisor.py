"""Catching a wrong lens type, or a lens file that does not belong to the camera, on a few
board views before a calibration is started."""
import numpy as np
import pytest

from ds_msp.core.lie import so3_exp
from ds_msp.models.double_sphere import DoubleSphereModel
from ds_msp.models.kb import KannalaBrandtModel
from ds_msp.models.radtan import RadTanModel
from ds_msp.studio import advisor

pytestmark = pytest.mark.req("FR-UI-011")
W, H = 1280, 960


def _views(model, n=10, seed=0, spread=0.9, noise=0.05):
    """Board views (6 x 5 corners, 8 cm) of ``model``, tilted and placed over the image."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(6) * 0.08, np.arange(5) * 0.08)
    board = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    centre = board.mean(axis=0)
    points, pixels = [], []
    tries = 0
    while len(points) < n and tries < 400:
        tries += 1
        R = so3_exp(np.radians(rng.uniform(-35, 35, 3) * np.array([1, 1, 0.3])))
        direction = so3_exp(np.array([rng.uniform(-spread, spread), rng.uniform(-spread, spread), 0.0])) @ np.array([0, 0, 1.0])
        X = (board - centre) @ R.T + direction * rng.uniform(0.35, 0.6)
        uv, ok = model.project(X)
        uv = np.asarray(uv, float)
        inside = np.asarray(ok, bool).ravel() & (uv[:, 0] > 0) & (uv[:, 0] < W - 1) & (uv[:, 1] > 0) & (uv[:, 1] < H - 1)
        if inside.all():
            points.append(board)
            pixels.append(uv + noise * rng.standard_normal(uv.shape))
    assert len(points) == n
    return points, pixels


FISHEYE = KannalaBrandtModel(330.0, 330.0, 640.0, 480.0, 0.02, -0.004, 0.001, 0.0)
STANDARD = RadTanModel(900.0, 900.0, 640.0, 480.0, -0.12, 0.05, 0.0005, -0.0003, 0.0)


def test_a_standard_lens_is_measured_and_its_type_fits():
    points, pixels = _views(STANDARD, spread=0.3)
    out = advisor.advise_from_views(points, pixels, W, H, "radtan")
    assert out["verdict"] == "ok" and out["suggested"] == "radtan"
    assert out["fov_h_deg"] == pytest.approx(2 * np.degrees(np.arctan(640 / 900)), abs=3.0)
    assert out["chosen_px"] < 0.2 and "fits" in out["message"]
    # UCM fits the pixels of an ordinary lens and still biases a rig: flagged, with the better type
    ucm = advisor.advise_from_views(points, pixels, W, H, "ucm")
    assert ucm["verdict"] in ("caution", "misfit") and ucm["suggested"] in ("radtan", "kb")


def test_a_standard_lens_type_on_a_fisheye_is_caught_before_calibrating():
    points, pixels = _views(FISHEYE, spread=1.0)
    out = advisor.advise_from_views(points, pixels, W, H, "radtan")
    assert out["fov_h_deg"] > 150 and out["measured_to_deg"] > 55
    assert out["verdict"] == "misfit" and out["suggested"] == "kb"
    assert out["chosen_px"] is None or out["chosen_px"] > 2.5 * out["reference_px"]
    assert advisor.advise_from_views(points, pixels, W, H, "kb")["verdict"] == "ok"


def test_too_few_views_is_unknown_not_a_verdict():
    points, pixels = _views(STANDARD, n=2, spread=0.3)
    out = advisor.advise_from_views(points, pixels, W, H, "radtan")
    assert out["verdict"] == "unknown" and "2 of the sample photos" in out["message"]


def test_a_lens_file_is_checked_against_the_views(tmp_path, monkeypatch):
    """The right lens values pass; values of another lens, or for another image size, are named
    as not fitting."""
    from ds_msp.data.observations import RigState
    from ds_msp.io.mccalib import save_mccalib_cameras

    points, pixels = _views(STANDARD, spread=0.3)
    monkeypatch.setattr(advisor, "sample_views", lambda *a, **k: (points, pixels, (W, H), len(points)))
    other = RadTanModel(600.0, 600.0, 640.0, 480.0, -0.3, 0.1, 0.0, 0.0, 0.0)
    rig = RigState(cameras={0: STANDARD, 1: other}, T_c_g={0: np.eye(4), 1: np.eye(4)}, ref_cam_id=0,
                   object_poses={}, objects={}, img_size={0: (W, H), 1: (W, H)})
    path = tmp_path / "lenses.yml"
    save_mccalib_cameras(rig, str(path))
    good = advisor.lens_file_health({"root_path": "unused"}, 0, str(path))
    assert good["verdict"] == "ok" and good["given_px"] < 0.2, good
    wrong = advisor.lens_file_health({"root_path": "unused"}, 1, str(path))       # camera order mixed up
    assert wrong["verdict"] == "misfit" and wrong["given_px"] > 3 * wrong["reference_px"]
    assert "same camera order" in wrong["message"]
    assert advisor.lens_file_health({"root_path": "unused"}, 5, str(path))["verdict"] == "unknown"
    monkeypatch.setattr(advisor, "sample_views", lambda *a, **k: (points, pixels, (640, 480), len(points)))
    size = advisor.lens_file_health({"root_path": "unused"}, 0, str(path))
    assert size["verdict"] == "misfit" and "640 x 480" in size["message"]


def test_lens_checks_run_on_saved_detections_without_photos(tmp_path, monkeypatch):
    """With a detections file and no photo folder, the same checks read the saved board views;
    a board description the detections do not fit is named instead of judged."""
    from ds_msp.data.observations import BoardObs, RigState
    from ds_msp.io.mccalib import save_mccalib_cameras

    _points, pixels = _views(STANDARD, n=14, spread=0.3)
    obs = [BoardObs(cam_id=0, frame_id=k, board_id=0, corner_ids=np.arange(30), pts_2d=uv)
           for k, uv in enumerate(pixels)]
    obs.append(BoardObs(cam_id=1, frame_id=0, board_id=0, corner_ids=np.arange(30), pts_2d=pixels[0]))
    monkeypatch.setattr(advisor, "_keypoints", lambda *a: (obs, {0: (W, H), 1: (W, H)}))
    kp = tmp_path / "detected_keypoints_data.yml"
    kp.write_text("stands in for a detections file")
    values = {"keypoints_path": str(kp), "number_x_square": 7, "number_y_square": 6,
              "square_size": 0.08, "camera_models": ["radtan"]}
    out = advisor.lens_advice(values, 0)
    assert out["verdict"] == "ok" and out["source"] == "saved detections", out
    assert out["views"] == 12 and 60 < out["fov_h_deg"] < 85
    few = advisor.lens_advice(values, 1)
    assert few["verdict"] == "unknown" and "1 of the saved detections" in few["message"]
    wrong = advisor.lens_advice({**values, "number_x_square": 5, "number_y_square": 5}, 0)
    assert wrong["verdict"] == "unknown" and "board description" in wrong["message"]

    other = RadTanModel(600.0, 600.0, 640.0, 480.0, -0.3, 0.1, 0.0, 0.0, 0.0)
    rig = RigState(cameras={0: STANDARD, 1: other}, T_c_g={0: np.eye(4), 1: np.eye(4)}, ref_cam_id=0,
                   object_poses={}, objects={}, img_size={0: (W, H), 1: (W, H)})
    lenses = tmp_path / "lenses.yml"
    save_mccalib_cameras(rig, str(lenses))
    good = advisor.lens_file_health(values, 0, str(lenses))
    assert good["verdict"] == "ok" and "saved detections" in good["message"]
    with pytest.raises(ValueError):
        advisor.lens_advice({"number_x_square": 7}, 0)


# Board poses (rotation vector, translation in m) of 12 views of a 4 x 4-corner board with
# 0.192 m squares, as one camera of a 5-camera rig saw it: mostly turned about the vertical axis.
RIG_POSES = [
    [-0.015, -0.607, 0.01, -1.438, -0.359, 2.956], [0.011, -0.65, -0.007, -1.153, -0.239, 2.808],
    [0.037, -0.168, -0.013, 0.574, -0.266, 2.684], [-0.004, -0.634, 0.003, -0.424, -0.298, 2.09],
    [-0.107, -0.209, 0.041, 0.225, -0.386, 3.628], [-0.075, -0.508, 0.043, -0.908, -0.467, 3.053],
    [0.135, -0.225, -0.053, 0.011, -0.191, 2.854], [-0.001, -0.593, 0.001, -0.402, -0.293, 2.095],
    [0.131, -0.215, -0.05, 0.335, -0.231, 3.056], [-0.051, -0.077, 0.016, 0.499, -0.342, 3.309],
    [0.064, -0.542, -0.038, -0.298, -0.171, 2.157], [-0.029, -0.384, 0.015, -0.557, -0.357, 2.701],
]


@pytest.mark.parametrize("fy", [1579.0, 2105.4])
def test_a_lens_with_non_square_pixels_is_measured(fy):
    """The radial seed assumes square pixels. On these poses with fy / fx = 1.33 it found no
    Kannala-Brandt lens and a 43 degree standard lens, so 'Measure my lenses' failed on four of
    the five cameras of the sample rig that the calibration itself fits at 0.04 px."""
    rw, rh = 1824, 1376
    lens = RadTanModel(1579.0, fy, 911.5, 688.1, -0.0013, 0.0049, 0.0, 0.0, -0.0038)
    gx, gy = np.meshgrid(np.arange(4) * 0.192, np.arange(4) * 0.192)
    board = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    rng = np.random.default_rng(3)
    points, pixels = [], []
    for pose in RIG_POSES:
        uv, ok = lens.project(board @ so3_exp(np.array(pose[:3])).T + np.array(pose[3:]))
        assert np.asarray(ok).all()
        points.append(board)
        pixels.append(np.asarray(uv, float) + 0.05 * rng.standard_normal((len(board), 2)))
    fov = 2 * np.degrees(np.arctan(911.5 / 1579.0))
    for chosen in ("radtan", "kb"):
        out = advisor.advise_from_views(points, pixels, rw, rh, chosen)
        assert out["verdict"] == "ok", out
        assert out["fov_h_deg"] == pytest.approx(fov, abs=1.0)
        assert out["reference_px"] < 0.15 and out["chosen_px"] < 0.15


def test_sample_photos_keep_looking_when_the_board_is_in_few_of_them(tmp_path):
    """A rig camera sees the board at some moments only. Twelve evenly spaced photos can all
    miss it (1 to 5 board views per camera of the sample rig); the photos between them are
    opened until enough views are found."""
    import cv2

    from ds_msp.detect.charuco import make_detectors
    from ds_msp.studio import photos

    spec = {"number_x_square": 5, "number_y_square": 4}
    det = make_detectors(photos.board_specs(spec))[0]
    canvas = np.full((480, 640), 200, np.uint8)
    canvas[40:440, 70:570] = det.getBoard().generateImage((500, 400), marginSize=30)
    cam = tmp_path / "Cam_001"
    cam.mkdir()
    for k in range(24):                 # the board only in the even photos
        cv2.imwrite(str(cam / f"{k:04d}.png"), canvas if k % 2 == 0 else np.full((480, 640), 128, np.uint8))
    points, pixels, size, tried = advisor.sample_views(str(tmp_path), 0, {**spec, "number_camera": 1})
    assert size == (640, 480) and len(points) == 12 and tried == 24
    assert all(len(p) == len(uv) == 12 for p, uv in zip(points, pixels))


# A standard lens about 112 degrees across, a little wider than the standard lenses of the
# rendered 25-camera rigs (106 to 109 degrees), and a double-sphere fisheye. Studio used to pick
# Fisheye for both.
WIDE_STANDARD = RadTanModel(473.0, 473.0, 640.0, 480.0, -0.05, 0.004, 0.0003, -0.0002, 0.0)
DS_FISHEYE = DoubleSphereModel(350.0, 350.0, 640.0, 480.0, -0.2, 0.6)


@pytest.mark.req("FR-UI-011")
def test_a_standard_lens_wider_than_100_degrees_is_picked_as_standard():
    """'Measure my lenses' picked Fisheye for every lens at 100 degrees or wider. On five
    rendered 25-camera rigs a fisheye type on their 106 to 109 degree standard lenses moved the
    worst camera by 1.4 to 10.1 mm. The standard type fits such a lens as well as a fisheye type,
    which is what the pick now follows."""
    points, pixels = _views(WIDE_STANDARD, spread=0.6)
    out = advisor.advise_from_views(points, pixels, W, H, "radtan")
    rays, _ok = WIDE_STANDARD.unproject(np.array([[0.0, (H - 1) / 2], [W - 1.0, (H - 1) / 2]]))
    rays = np.asarray(rays, float)
    true_fov = np.degrees(np.arctan2(np.linalg.norm(rays[:, :2], axis=1), rays[:, 2])).sum()
    assert out["fov_h_deg"] == pytest.approx(true_fov, abs=3.0)
    assert out["fov_h_deg"] >= advisor.STANDARD_LENS_MAX_FOV_DEG
    assert out["chosen_px"] <= advisor.STANDARD_TIE_RATIO * out["reference_px"]
    assert out["verdict"] == "ok" and out["suggested"] == "radtan" and out["pick"] == "radtan"
    assert "standard lens" in out["message"]


@pytest.mark.req("FR-UI-011")
@pytest.mark.parametrize("lens", [DS_FISHEYE, FISHEYE], ids=["double_sphere", "kannala_brandt"])
def test_a_wide_fisheye_lens_is_still_picked_as_fisheye(lens):
    points, pixels = _views(lens, spread=1.0)
    out = advisor.advise_from_views(points, pixels, W, H, "radtan")
    assert out["fov_h_deg"] > 150
    assert out["chosen_px"] is None or out["chosen_px"] > advisor.STANDARD_TIE_RATIO * out["reference_px"]
    assert out["pick"] == "kb"
    # a fisheye type the user chose and that fits is kept
    assert advisor.advise_from_views(points, pixels, W, H, "ds")["pick"] == "ds"


@pytest.mark.req("FR-UI-011")
def test_the_pick_keeps_the_width_rule_under_100_degrees():
    points, pixels = _views(STANDARD, spread=0.3)
    assert advisor.advise_from_views(points, pixels, W, H, "kb")["pick"] == "radtan"
    assert advisor.advise_from_views(points[:2], pixels[:2], W, H, "radtan")["pick"] is None


@pytest.mark.req("FR-UI-011")
@pytest.mark.parametrize("start", ["kb", "ds"])
def test_a_wide_standard_lens_set_to_a_fisheye_type_is_picked_as_standard(start):
    """Measuring again after the type was set to Fisheye, or from a loaded config, judged the
    fisheye type only, so the standard type was never fitted and the lens stayed Fisheye."""
    points, pixels = _views(WIDE_STANDARD, spread=0.6)
    out = advisor.advise_from_views(points, pixels, W, H, start, choose=True)
    assert out["fov_h_deg"] >= advisor.STANDARD_LENS_MAX_FOV_DEG
    assert out["standard_px"] <= advisor.STANDARD_TIE_RATIO * out["reference_px"]
    assert out["pick"] == "radtan" and out["suggested"] == "radtan"
    # without choose (typing values), the chosen type is only judged, as before
    assert advisor.advise_from_views(points, pixels, W, H, start)["standard_px"] is None
