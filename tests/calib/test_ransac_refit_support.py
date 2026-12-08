"""Regression: a RANSAC consensus refit may not report an unsupported pose.

Real TUM-VI peripheral correspondences exposed the failure mode: an initial hypothesis met
the solver's support floor, fitting that consensus moved the model, and final re-scoring left
zero inliers while the public API still returned ``ok=True``.  These tests force that exact
state transition in every resection path and at the public boundary.
"""

import numpy as np
import pytest

import ds_msp.geometry.resection as resection
from ds_msp.models.double_sphere import DoubleSphereModel
from ds_msp.ops import solve_pnp_ransac


def _noncoplanar_points() -> np.ndarray:
    return np.array(
        [
            [-0.8, -0.4, -0.2],
            [0.7, -0.5, 0.1],
            [0.5, 0.8, -0.1],
            [-0.6, 0.7, 0.3],
            [0.1, -0.2, 0.9],
            [-0.3, 0.1, -0.8],
            [0.9, 0.4, 0.6],
        ],
        dtype=float,
    )


def _rays_for(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    camera_points = X + t
    return camera_points / np.linalg.norm(camera_points, axis=1, keepdims=True)


@pytest.mark.parametrize("refit_outcome", ["unsupported", "none", "raises"])
def test_bearing_dlt_falls_back_when_consensus_refit_collapses(monkeypatch, refit_outcome):
    X = _noncoplanar_points()
    good_t = np.array([0.0, 0.0, 4.0])
    rays = _rays_for(X, good_t)

    def fit(points, _rays):
        # Minimal hypotheses fit perfectly; the all-consensus refit is deliberately bad.
        if len(points) == 6:
            return np.eye(3), good_t
        if refit_outcome == "raises":
            raise np.linalg.LinAlgError
        if refit_outcome == "none":
            return None
        return np.eye(3), np.array([0.0, 0.0, -100.0])

    monkeypatch.setattr(resection, "_pose_dlt_bearing", fit)
    T, inliers = resection._ransac_pnp_bearing(
        X, rays, focal=200.0, thresh_px=1.0, max_iters=2, seed=0
    )

    assert T is not None
    assert inliers.all()
    np.testing.assert_allclose(T[:3, 3], good_t)


@pytest.mark.parametrize("refit_outcome", ["unsupported", "none", "raises"])
def test_planar_bearing_falls_back_when_consensus_refit_collapses(monkeypatch, refit_outcome):
    X = np.array(
        [
            [-0.8, -0.6, 0.0],
            [0.7, -0.5, 0.0],
            [0.8, 0.7, 0.0],
            [-0.6, 0.8, 0.0],
            [0.1, 0.2, 0.0],
        ],
        dtype=float,
    )
    good_t = np.array([0.0, 0.0, 4.0])
    rays = _rays_for(X, good_t)

    def fit(points, _rays):
        if len(points) == 4:
            return np.eye(3), good_t
        if refit_outcome == "raises":
            raise np.linalg.LinAlgError
        if refit_outcome == "none":
            return None
        return np.eye(3), np.array([0.0, 0.0, -100.0])

    monkeypatch.setattr(resection, "_pose_planar_bearing", fit)
    T, inliers = resection._ransac_pnp_planar_bearing(
        X, rays, focal=200.0, thresh_px=1.0, max_iters=2, seed=0
    )

    assert T is not None
    assert inliers.all()
    np.testing.assert_allclose(T[:3, 3], good_t)


@pytest.mark.parametrize("refit_outcome", ["unsupported", "none", "raises"])
def test_normalized_plane_falls_back_when_consensus_refit_collapses(monkeypatch, refit_outcome):
    X = _noncoplanar_points()
    good_t = np.array([0.0, 0.0, 4.0])
    camera_points = X + good_t
    normalized = camera_points[:, :2] / camera_points[:, 2:3]

    def fit(points, _normalized):
        if len(points) == 6:
            return np.eye(3), good_t
        if refit_outcome == "raises":
            raise np.linalg.LinAlgError
        if refit_outcome == "none":
            return None
        return np.eye(3), np.array([0.0, 0.0, -100.0])

    monkeypatch.setattr(resection, "_pose_dlt_normalized", fit)
    T, inliers = resection.ransac_pnp_normalized(
        X, normalized, focal=200.0, thresh_px=1.0, max_iters=2, seed=0
    )

    assert T is not None
    assert inliers.all()
    np.testing.assert_allclose(T[:3, 3], good_t)


def test_bearing_dlt_refit_cannot_reduce_best_consensus(monkeypatch):
    X = _noncoplanar_points()
    X[-1] = [0.0, 0.0, -3.9]
    good_t = np.array([0.0, 0.0, 4.0])
    rays = _rays_for(X, good_t)

    def fit(points, _rays):
        # The refit retains the six-point DLT floor but loses the close seventh point.
        t = good_t if len(points) == 6 else np.array([0.01, 0.0, 4.0])
        return np.eye(3), t

    monkeypatch.setattr(resection, "_pose_dlt_bearing", fit)
    T, inliers = resection._ransac_pnp_bearing(
        X, rays, focal=200.0, thresh_px=1.0, max_iters=2, seed=0
    )

    assert T is not None
    assert inliers.all()
    np.testing.assert_allclose(T[:3, 3], good_t)


def test_planar_bearing_refit_cannot_reduce_best_consensus(monkeypatch):
    X = np.array(
        [
            [-10.0, -10.0, 0.0],
            [10.0, -10.0, 0.0],
            [10.0, 10.0, 0.0],
            [-10.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    good_t = np.array([0.0, 0.0, 4.0])
    rays = _rays_for(X, good_t)

    def fit(points, _rays):
        # The refit keeps the four-point homography floor but loses the central point.
        t = good_t if len(points) == 4 else np.array([0.03, 0.0, 4.0])
        return np.eye(3), t

    monkeypatch.setattr(resection, "_pose_planar_bearing", fit)
    T, inliers = resection._ransac_pnp_planar_bearing(
        X, rays, focal=200.0, thresh_px=1.0, max_iters=2, seed=0
    )

    assert T is not None
    assert inliers.all()
    np.testing.assert_allclose(T[:3, 3], good_t)


def test_normalized_plane_refit_cannot_reduce_best_consensus(monkeypatch):
    X = _noncoplanar_points()
    X[-1] = [0.0, 0.0, -3.9]
    good_t = np.array([0.0, 0.0, 4.0])
    camera_points = X + good_t
    normalized = camera_points[:, :2] / camera_points[:, 2:3]

    def fit(points, _normalized):
        # The refit keeps the six-point DLT floor but loses the close seventh point.
        t = good_t if len(points) == 6 else np.array([0.01, 0.0, 4.0])
        return np.eye(3), t

    monkeypatch.setattr(resection, "_pose_dlt_normalized", fit)
    T, inliers = resection.ransac_pnp_normalized(
        X, normalized, focal=200.0, thresh_px=1.0, max_iters=2, seed=0
    )

    assert T is not None
    assert inliers.all()
    np.testing.assert_allclose(T[:3, 3], good_t)


@pytest.mark.parametrize("refit_outcome", ["unsupported", "degraded", "raises"])
def test_projective_resection_falls_back_when_consensus_refit_degrades(
    monkeypatch, refit_outcome
):
    X = _noncoplanar_points()
    X[-1] = [0.0, 0.0, -3.9]
    good_P = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 4.0]]
    )
    camera_points = np.c_[X, np.ones(len(X))] @ good_P.T
    uv = camera_points[:, :2] / camera_points[:, 2:3]

    def fit(points, _uv):
        if len(points) == 6:
            return good_P
        if refit_outcome == "raises":
            raise np.linalg.LinAlgError
        refit_P = good_P.copy()
        refit_P[0, 3] = 0.01 if refit_outcome == "degraded" else 100.0
        return refit_P

    monkeypatch.setattr(resection, "dlt_projection", fit)
    # sampled hypotheses are fitted a block at a time; each is the six-point fit above
    monkeypatch.setattr(resection, "_dlt_projection_batch",
                        lambda points, uvs: np.stack([fit(p, u) for p, u in zip(points, uvs)]))
    P, inliers = resection.ransac_resection(
        X, uv, thresh_px=0.005, max_iters=2, seed=0
    )

    assert P is not None
    assert inliers.all()
    np.testing.assert_allclose(P, good_P)


@pytest.mark.parametrize("requested_sample", [4, 5])
def test_projective_resection_enforces_six_point_dlt_floor(requested_sample):
    X = _noncoplanar_points()[:5]
    camera_points = X + np.array([0.0, 0.0, 4.0])
    uv = camera_points[:, :2] / camera_points[:, 2:3]

    P, inliers = resection.ransac_resection(X, uv, min_sample=requested_sample)

    assert P is None
    assert not inliers.any()


def test_public_ransac_success_requires_final_solver_support(monkeypatch):
    model = DoubleSphereModel.sample()
    X = _noncoplanar_points()
    uv, valid = model.project(X + np.array([0.0, 0.0, 4.0]))
    assert valid.all()

    def unsupported_refit(points, normalized, **kwargs):
        del normalized, kwargs
        return np.eye(4), np.zeros(len(points), dtype=bool)

    monkeypatch.setattr(resection, "ransac_pnp_normalized", unsupported_refit)
    ok, rvec, tvec, inliers = solve_pnp_ransac(model, X, uv, seed=0)

    assert not ok
    assert rvec is None and tvec is None
    assert not inliers.any()


pytestmark = pytest.mark.req("FR-OPS-003", "FR-CALIB-002")


def _one_by_one_resection(X, uv, thresh_px=3.0, max_iters=300, confidence=0.999, seed=0):
    """The resection loop fitting and scoring one hypothesis at a time (the reference)."""
    n, m = len(X), 6
    rng = np.random.default_rng(seed)
    best_inl, best_P, iters, it = np.zeros(n, bool), None, max_iters, 0
    while it < iters and it < max_iters:
        it += 1
        sample = rng.choice(n, m, replace=False)
        try:
            P = resection.dlt_projection(X[sample], uv[sample])
        except np.linalg.LinAlgError:
            continue
        inl = resection._reproj_err(P, X, uv) < thresh_px
        if inl.sum() > best_inl.sum():
            best_inl, best_P = inl, P.copy()
            frac = float(np.clip(inl.mean(), 1e-6, 1.0))
            if frac >= 1.0:
                break
            den = np.log1p(-frac ** m)
            if den < -1e-12:
                iters = min(max_iters, int(np.log1p(-confidence) / den) + 1)
    return best_P, best_inl


@pytest.mark.parametrize("planar", [True, False])
def test_block_fitted_hypotheses_match_fitting_them_one_by_one(planar):
    """Hypotheses fitted a block at a time give the same best hypothesis, bit for bit, as
    fitting them one by one: clean, noisy and blunder-ridden views, planar or not."""
    rng = np.random.default_rng(7)
    grid = np.mgrid[0:6, 0:6].reshape(2, -1).T * 0.1
    for trial in range(40):
        X = (np.c_[grid, np.zeros(len(grid))] if planar
             else rng.normal(size=(int(rng.integers(8, 40)), 3)))
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        R *= np.sign(np.linalg.det(R))
        Xc = X @ R.T + [0.0, 0.0, 3.0 + rng.uniform(0.0, 3.0)]
        uv = 800.0 * Xc[:, :2] / Xc[:, 2:] + [640.0, 480.0]
        uv += rng.normal(scale=[0.0, 0.5, 2.0][trial % 3], size=uv.shape)
        bad = rng.random(len(X)) < [0.0, 0.1, 0.4][trial % 3]
        uv[bad] += rng.normal(scale=40.0, size=(bad.sum(), 2))
        with np.errstate(all="ignore"):
            P_ref, inl_ref = _one_by_one_resection(X, uv, seed=trial)
            batch = resection._dlt_projection_batch(X[None, :6], uv[None, :6])
            assert np.array_equal(batch[0], resection.dlt_projection(X[:6], uv[:6]))
            # the public result also polishes the best hypothesis on its consensus
            P, inl = resection.ransac_resection(X, uv, seed=trial)
        if P_ref is None or inl_ref.sum() < 6:
            assert P is None
            continue
        refit = resection.dlt_projection(X[inl_ref], uv[inl_ref])
        refit_inl = resection._reproj_err(refit, X, uv) < 3.0
        expect = (refit, refit_inl) if refit_inl.sum() >= inl_ref.sum() else (P_ref, inl_ref)
        assert np.array_equal(P, expect[0]) and np.array_equal(inl, expect[1])
