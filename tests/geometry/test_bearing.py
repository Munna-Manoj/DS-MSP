"""Regression tests for the shared full-sphere bearing residual."""

import numpy as np
import pytest

from ds_msp.core.lie import hat, se3_exp
from ds_msp.geometry.bearing import chordal_bearing_residual_jacobian
from ds_msp.geometry.resection import _bearing_pose_residual, bearing_pose_residual_jacobian


def test_antipodal_ray_is_maximal_not_a_perfect_fit():
    observed = np.array([[0.0, 0.0, 1.0]])
    predicted = -observed

    residual, jacobian, valid = chordal_bearing_residual_jacobian(predicted, observed)

    assert valid.tolist() == [True]
    assert np.linalg.norm(residual[0]) == 2.0
    assert np.isfinite(jacobian).all()


def test_chordal_cost_is_monotone_over_full_angular_domain():
    angles = np.linspace(0.0, np.pi, 181)
    predicted = np.column_stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)])
    observed = np.tile(np.array([0.0, 0.0, 1.0]), (len(angles), 1))

    residual, _jacobian, valid = chordal_bearing_residual_jacobian(predicted, observed)
    cost = np.einsum("ij,ij->i", residual, residual)

    assert valid.all()
    assert np.all(np.diff(cost) >= 0.0)
    assert cost[0] == 0.0
    assert cost[-1] == 4.0


def test_degenerate_and_nonfinite_rows_are_invalid_and_zeroed():
    predicted = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [np.nan, 0.0, 1.0],
        [np.inf, 0.0, 1.0],
    ])
    observed = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ])

    residual, jacobian, valid = chordal_bearing_residual_jacobian(predicted, observed)

    assert valid.tolist() == [False, False, False, False]
    assert np.array_equal(residual, np.zeros((4, 3)))
    assert np.array_equal(jacobian, np.zeros((4, 3, 3)))


def test_pose_jacobian_is_the_per_row_product_and_the_residual_matches():
    """The stacked pose Jacobian equals ``J_point [I | -[p]x]`` row by row, bit for bit, and the
    residual-only path gives the same residual and validity (whitened or scalar focal)."""
    rng = np.random.default_rng(3)
    for trial in range(50):
        n = int(rng.integers(1, 60))
        X = rng.normal(size=(n, 3)) * rng.uniform(0.01, 10.0)
        rays = rng.normal(size=(n, 3))
        if trial % 5 == 0:
            X[0] = np.nan
        if trial % 7 == 0:
            rays[-1] = 0.0
        T = se3_exp(rng.normal(size=6))
        W = None if trial % 2 else rng.normal(size=(n, 3, 3))
        e, J, valid = bearing_pose_residual_jacobian(T, X, rays, focal=2.0, whiteners=W)
        p = X @ T[:3, :3].T + T[:3, 3]
        _, J_point, _ = chordal_bearing_residual_jacobian(p, rays, eps=1e-12)
        J_row = np.zeros((n, 3, 6))
        for i in np.flatnonzero(valid):
            J_row[i] = J_point[i] @ np.hstack((np.eye(3), -hat(p[i])))
        J_row = 2.0 * J_row if W is None else np.einsum("nij,njk->nik", W, J_row)
        assert np.array_equal(J, J_row)
        e_only, valid_only = _bearing_pose_residual(T, X, rays, 2.0, W)
        assert np.array_equal(e_only, e) and np.array_equal(valid_only, valid)


pytestmark = pytest.mark.req("FR-CALIB-002", "FR-MVG-003")
