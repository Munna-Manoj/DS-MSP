"""Single-camera calibration starts from the rig's per-camera seed (FR-CALIB-001).

On one planar board the pinhole resection behind
:func:`~ds_msp.geometry.resection.intrinsics_seed` is degenerate, so it returns its ``f = W``
fallback. Refining Kannala-Brandt from that seed reached a wrong basin with the ``k_i`` on their
bounds. :func:`calibrate_camera` now seeds with
:func:`ds_msp.calib.camera_seed.fit_camera`, the function the rig front end uses per camera.
"""
import cv2
import numpy as np
import pytest

from ds_msp.calib.single_camera import calibrate_camera, calibrate_views
from ds_msp.data.observations import Observation
from ds_msp.geometry.resection import intrinsics_seed
from ds_msp.models.kb import KannalaBrandtModel

#: A synthetic wide fisheye (illustrative values): the pinhole seed's f = W fallback is about
#: four times the true focal length.
W, H = 1600, 1200
TRUTH = KannalaBrandtModel(420.0, 420.0, 800.0, 600.0, 0.12, -0.03, 0.0, 0.0)


class _FakeBoard:
    def __init__(self, obs):
        self._obs = obs

    def detect(self, image_paths, progress_cb=None):
        return self._obs


def _look_at(d):
    """Rotation whose third row is the unit viewing direction ``d`` (board faces the camera)."""
    z = d / np.linalg.norm(d)
    x = np.cross([0.0, 1.0, 0.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.stack([x, np.cross(z, x), z])


def _planar_views(n_views=60, seed=0, noise_px=0.3, max_theta=1.55):
    """A 6x6-corner, 0.1 m planar board placed all over a wide field, up to ``max_theta`` off
    axis (past 90 deg), tilted by up to ~35 deg."""
    g = np.mgrid[0:6, 0:6].reshape(2, -1).T * 0.1 - 0.25
    board = np.column_stack([g, np.zeros(len(g))])
    rng = np.random.default_rng(seed)
    obs = []
    while len(obs) < n_views:
        theta, phi = rng.uniform(0.0, max_theta), rng.uniform(-np.pi, np.pi)
        d = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        R_face = _look_at(d).T                       # board z-axis along the viewing ray
        R = R_face @ cv2.Rodrigues(rng.uniform(-0.6, 0.6, 3))[0]
        Xc = board @ R.T + d * rng.uniform(0.5, 1.0)
        uv, ok = TRUTH.project(Xc)
        ok = (np.asarray(ok, bool) & (uv[:, 0] > 0) & (uv[:, 0] < W)
              & (uv[:, 1] > 0) & (uv[:, 1] < H))
        if ok.sum() < 12:
            continue
        uv = uv + rng.normal(0.0, noise_px, uv.shape)
        obs.append(Observation(points_3d=board[ok] + 0.25 * np.array([1, 1, 0]), pixels=uv[ok],
                               visibility=np.ones(int(ok.sum()), bool), frame_id=len(obs)))
    return obs


@pytest.mark.req("FR-CALIB-001")
def test_planar_board_pinhole_seed_is_the_degenerate_fallback():
    """Documents the trigger: a planar board leaves intrinsics_seed at ``f = W``."""
    obs = _planar_views()
    K0, _ = intrinsics_seed([o.points_3d for o in obs], [o.pixels for o in obs], W, H)
    assert K0[0, 0] == pytest.approx(W)


@pytest.mark.req("FR-CALIB-001")
@pytest.mark.parametrize("seed", [0, 1])   # both reached a wrong basin from the f = W seed
def test_kb_single_planar_board_converges_to_true_basin(seed):
    obs = _planar_views(seed=seed)
    res = calibrate_camera(_FakeBoard(obs), [f"v{i}" for i in range(len(obs))], "kb", W, H)
    p = np.asarray(res["model"].params)
    assert res["median_px"] < 0.5, res["median_px"]
    assert np.all(np.abs(p[4:]) < 0.9), p          # no distortion term parked on its bound
    assert abs(p[0] - TRUTH.fx) / TRUTH.fx < 0.01, p


@pytest.mark.req("FR-CALIB-001")
def test_calibrate_views_is_deterministic():
    obs = _planar_views(n_views=25, seed=1)
    X = [o.points_3d for o in obs]
    U = [o.pixels for o in obs]
    a = calibrate_views("eucm", X, U, None, W, H)
    b = calibrate_views("eucm", X, U, None, W, H)
    np.testing.assert_array_equal(a["model"].params, b["model"].params)
