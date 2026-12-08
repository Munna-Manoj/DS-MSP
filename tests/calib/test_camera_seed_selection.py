"""A camera's radial seed is checked against its pinhole seed (FR-CALIB-010).

The radial seed rests on the radial alignment constraint (Tsai 1987), which assumes square
pixels. On a camera with ``fy / fx = 1.33`` and a few, mildly tilted board views it can settle in
a wrong lens at a sub-pixel median, so the earlier rule (radial seed whenever its median is under
:data:`~ds_msp.calib.lens_seed.MAX_SEED_MEDIAN_PX`) kept a focal about twice the truth. The pinhole
seed now runs as a check and replaces a radial seed that is clearly worse on the same views.
"""
import cv2
import numpy as np
import pytest

from ds_msp.calib.camera_seed import fit_camera
from ds_msp.calib.lens_seed import MAX_SEED_MEDIAN_PX, calibrate_from_views
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig.calibrate import _fit_one_camera
from ds_msp.rig.types import Object3D, ObjectObs

#: Non-square pixels like the 5-camera sample rig (illustrative values).
W, H = 1824, 1376
TRUTH = RadTanModel(1579.0, 2105.0, 911.0, 688.0, 0.0, 0.004, 0.0, 0.0, -0.013)
_GRID = np.mgrid[0:4, 0:4].reshape(2, -1).T * 0.192
BOARD = np.column_stack([_GRID, np.zeros(len(_GRID))])
#: Seeds of :func:`_views` whose radial seed is a wrong lens under the 5 px check.
WRONG_RADIAL = [1, 3]
#: Extra well-tilted views that put a camera past the spread-subset check.
CHECK_MORE = 12


def _views(seed, n=4, tilt=0.3, noise=0.05):
    """``n`` views of a 4x4-corner board 2 to 5 m away, tilted by up to ``tilt`` rad per axis."""
    rng = np.random.default_rng(seed)
    points, pixels = [], []
    while len(points) < n:
        z = rng.uniform(2.0, 5.0)
        centre = np.array([rng.uniform(-0.45, 0.45) * z, rng.uniform(-0.25, 0.25) * z, z])
        R = cv2.Rodrigues(rng.uniform(-tilt, tilt, 3))[0]
        uv, ok = TRUTH.project((BOARD - BOARD.mean(0)) @ R.T + centre)
        ok = (np.asarray(ok, bool) & (uv[:, 0] > 0) & (uv[:, 0] < W)
              & (uv[:, 1] > 0) & (uv[:, 1] < H))
        if ok.sum() < len(BOARD):
            continue
        points.append(BOARD.copy())
        pixels.append(uv + rng.normal(0.0, noise, uv.shape))
    return points, pixels


def _focal_error(model):
    return max(abs(model.params[0] - TRUTH.fx) / TRUTH.fx,
               abs(model.params[1] - TRUTH.fy) / TRUTH.fy)


@pytest.mark.req("FR-CALIB-010")
@pytest.mark.parametrize("seed", WRONG_RADIAL)
def test_radial_seed_alone_passes_the_check_with_a_wrong_lens(seed):
    """Documents the trigger: a wrong lens at a median far below the 5 px check."""
    points, pixels = _views(seed)
    res = calibrate_from_views(RadTanModel, points, pixels, W, H)
    assert res["median_px"] < MAX_SEED_MEDIAN_PX
    assert res["model"].params[0] > 1.5 * TRUTH.fx, res["model"].params


@pytest.mark.req("FR-CALIB-010", "FR-CALIB-001")
@pytest.mark.parametrize("seed", WRONG_RADIAL)
def test_fit_camera_keeps_the_lower_median_seed(seed):
    points, pixels = _views(seed)
    res = fit_camera(RadTanModel, points, pixels, None, W, H)
    assert _focal_error(res["model"]) < 0.03, res["model"].params
    assert res["fit"]["seed"] == "pinhole"
    scores = res["fit"]["seed_median_px"]
    assert scores["pinhole"] < 0.1 < scores["radial_boards"], scores


@pytest.mark.req("FR-RIG-001", "FR-CALIB-010")
def test_rig_front_end_camera_keeps_the_lower_median_seed():
    """The rig front end's per-camera fit uses the same selection."""
    points, pixels = _views(WRONG_RADIAL[0])
    rows = np.array([(0, k) for k in range(len(BOARD))], int)
    obj = Object3D(object_id=0, board_ids=[0], ref_board_id=0, T_co_b={0: np.eye(4)},
                   pts_3d=BOARD.copy(), pts_obj_2_board=rows,
                   pts_board_2_obj={(0, k): k for k in range(len(BOARD))})
    obs = [ObjectObs(cam_id=0, frame_id=i, object_id=0, point_rows=np.arange(len(BOARD)),
                     pts_2d=uv) for i, uv in enumerate(pixels)]
    res = _fit_one_camera(RadTanModel, {0: obj}, obs, W, H, None, "soft_l1", 1.0, 150)
    assert _focal_error(res["model"]) < 0.03, res["model"].params
    assert res["fit"]["seed"] == "pinhole"


@pytest.mark.req("FR-CALIB-010")
def test_tie_keeps_the_radial_seed(monkeypatch):
    """A pinhole seed that is no better than the radial one does not replace it."""
    import ds_msp.calib.camera_seed as cs

    points, pixels = _views(2)                     # a set where the radial seed is right
    radial = cs.fit_lens_seeded(RadTanModel, points, pixels, None, W, H, None, "soft_l1", 1.0,
                                150)
    monkeypatch.setattr(cs, "fit_pinhole_seeded", lambda *a, **k: {
        "model": radial["model"], "cls": RadTanModel, "fit": {"fallback": None}})
    res = fit_camera(RadTanModel, points, pixels, None, W, H)
    assert res["fit"]["seed"] == "radial_boards"
    scores = res["fit"]["seed_median_px"]
    assert scores["pinhole"] == scores["radial_boards"]


@pytest.mark.req("FR-CALIB-010")
def test_many_views_are_checked_on_a_spread_subset():
    """With more board views than the check uses, the wrong radial lens is still replaced."""
    from ds_msp.calib.camera_seed import CHECK_VIEWS, spread_views

    assert spread_views(5, 12) == [0, 1, 2, 3, 4]
    pick = spread_views(40, CHECK_VIEWS)
    assert len(pick) == CHECK_VIEWS and pick[0] == 0 and pick[-1] == 39
    points, pixels = _views(WRONG_RADIAL[0])
    more, more_px = _views(100, n=CHECK_VIEWS)        # well-tilted extra views
    res = fit_camera(RadTanModel, points * 4 + more, pixels * 4 + more_px, None, W, H)
    assert _focal_error(res["model"]) < 0.03, res["model"].params


@pytest.mark.req("FR-CALIB-010")
def test_posed_errors_of_the_true_lens_are_the_noise():
    from ds_msp.calib.camera_seed import posed_errors

    points, pixels = _views(0)
    e = posed_errors(TRUTH, points, pixels)
    assert e.shape == (sum(len(x) for x in points),)
    assert np.median(e) < 0.1, np.median(e)


@pytest.mark.req("FR-CALIB-010", "NFR-REPRO-001")
def test_seed_selection_is_deterministic():
    points, pixels = _views(WRONG_RADIAL[1])
    a = fit_camera(RadTanModel, points, pixels, None, W, H)
    b = fit_camera(RadTanModel, points, pixels, None, W, H)
    assert np.array_equal(a["model"].params, b["model"].params)
    assert a["fit"]["seed_median_px"] == b["fit"]["seed_median_px"]


@pytest.mark.req("FR-CALIB-010", "FR-RIG-001")
@pytest.mark.parametrize("seed", WRONG_RADIAL)
def test_board_level_models_keep_the_better_seed(seed):
    """The rig reconstruction front end seeds each lens from its board views the same way."""
    from ds_msp.rig.reconstruct import _board_level_models
    from ds_msp.rig.types import BoardObs

    points, pixels = _views(seed)
    obs = [BoardObs(cam_id=0, frame_id=i, board_id=0, corner_ids=np.arange(len(BOARD)),
                    pts_2d=uv) for i, uv in enumerate(pixels)]
    models = _board_level_models(obs, {0: BOARD}, {0: (W, H)}, {0: RadTanModel})
    assert _focal_error(models[0]) < 0.03, models[0].params


@pytest.mark.req("FR-CALIB-010")
@pytest.mark.parametrize("seed", WRONG_RADIAL)
def test_live_provisional_lens_keeps_the_better_seed(seed):
    """The live Studio session's quick lens is seeded the same way."""
    from ds_msp.studio.live.guidance import View, fit_provisional

    points, pixels = _views(seed)
    views = [View(name=f"v{i}", ids=np.arange(len(BOARD)), uv=uv) for i, uv in enumerate(pixels)]
    prov = fit_provisional(views, BOARD, W, H, "kb")
    assert prov is not None
    assert _focal_error(prov.model) < 0.03, prov.model.params
    assert prov.median_px < 0.2 and sorted(prov.poses) == [f"v{i}" for i in range(len(views))]


@pytest.mark.req("FR-CALIB-010")
@pytest.mark.parametrize("seed", WRONG_RADIAL)
def test_lens_file_check_reference_keeps_the_better_seed(seed, tmp_path, monkeypatch):
    """The Studio lens-file check compares the file with a lens fitted the same way."""
    from ds_msp.data.observations import RigState
    from ds_msp.io.mccalib import save_mccalib_cameras
    from ds_msp.studio import advisor

    points, pixels = _views(seed)
    monkeypatch.setattr(advisor, "sample_views",
                        lambda *a, **k: (points, pixels, (W, H), len(points)))
    rig = RigState(cameras={0: TRUTH}, T_c_g={0: np.eye(4)}, ref_cam_id=0, object_poses={},
                   objects={}, img_size={0: (W, H)})
    path = tmp_path / "lenses.yml"
    save_mccalib_cameras(rig, str(path))
    out = advisor.lens_file_health({"root_path": "unused"}, 0, str(path))
    assert out["verdict"] == "ok", out
    assert out["reference_px"] is not None and out["reference_px"] < 0.1, out


@pytest.mark.req("FR-CALIB-010", "FR-UI-011")
def test_shared_seed_work_gives_the_same_fits():
    """Fitting several lens types to the same views inside ``shared_seed_work`` (the Studio lens
    check) gives each type exactly the fit it gets on its own, on the spread-subset path with a
    confirming refit."""
    from ds_msp.calib.seed_memo import shared_seed_work
    from ds_msp.models.kb import KannalaBrandtModel

    points, pixels = _views(WRONG_RADIAL[0])
    more, more_px = _views(100, n=CHECK_MORE)
    X, uv = points * 4 + more, pixels * 4 + more_px
    alone = [fit_camera(cls, X, uv, None, W, H) for cls in (RadTanModel, KannalaBrandtModel)]
    with shared_seed_work():
        shared = [fit_camera(cls, X, uv, None, W, H) for cls in (RadTanModel, KannalaBrandtModel)]
    for a, b in zip(alone, shared):
        assert type(a["model"]) is type(b["model"])
        assert np.array_equal(a["model"].params, b["model"].params)
        assert a["fit"]["seed"] == b["fit"]["seed"]
        assert a["fit"].get("seed_median_px") == b["fit"].get("seed_median_px")
