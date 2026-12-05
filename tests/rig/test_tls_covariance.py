"""Covariance of a GNC-TLS rig solve (FR-RIG-027): the sandwich must use the estimator the final
solve used -- its fixed final inlier weights -- not the Cauchy + MAD default."""
import copy

import numpy as np
import pytest

from ds_msp.rig import bundle
from ds_msp.rig.calibrate import calibrate_rig
from ds_msp.rig.pipeline import extrinsic_uncertainty, make_fixed_intrinsic_front_end

from ._synth import make_rig

pytestmark = pytest.mark.req("FR-RIG-027")

NOISE_BOUND = 0.3


def _tls_rig(seed=5, n_cam=3, n_frame=12, fix_intrinsics=False, structure_mode="off",
             multi_board=True):
    obj, obs, img_size, gt, models = make_rig(n_cam=n_cam, n_frame=n_frame, noise_px=0.3,
                                              seed=seed, outlier_frac=0.2, outlier_px=20.0,
                                              multi_board=multi_board)
    obs = copy.deepcopy(obs)
    rig = calibrate_rig(obj, obs, img_size, fix_intrinsics=fix_intrinsics,
                        front_end=make_fixed_intrinsic_front_end(models),
                        structure_mode=structure_mode, noise_bound=NOISE_BOUND)
    return rig, obs, gt


def _inlier_obs(rig, obs, band):
    """The observations with every corner outside the TLS band dropped."""
    out = []
    for o in obs:
        T = rig.T_c_g[o.cam_id] @ rig.object_poses[(o.object_id, o.frame_id)]
        Xc = rig.objects[o.object_id].pts_3d[o.point_rows] @ T[:3, :3].T + T[:3, 3]
        uv, valid = rig.cameras[o.cam_id].project(Xc)
        m = np.asarray(valid).ravel() & (np.sum((uv - o.pts_2d) ** 2, axis=1) <= band ** 2)
        if m.any():
            o2 = copy.copy(o)
            o2.pts_2d = o.pts_2d[m]
            o2.point_rows = np.asarray(o.point_rows)[m]
            out.append(o2)
    return out


def test_final_tls_estimator_is_recorded_and_reproduces_the_solver_weights(monkeypatch):
    captured = []
    real = bundle.gnc_tls_schur_solve

    def spy(*a, **k):
        res = real(*a, **k)
        captured.append(res)
        return res
    monkeypatch.setattr(bundle, "gnc_tls_schur_solve", spy)
    rig, obs, _gt = _tls_rig()
    est = rig.solver_report["estimator"]
    assert est["stage"] == rig.solver_report["stages"][-1]["stage"]
    assert est["kernel"] == "tls" and est["residual"] == "pixel"
    assert est["tls_band"] == pytest.approx(3.03 * NOISE_BOUND)
    kw = bundle.covariance_estimator(rig)
    assert kw == {"kernel": "tls", "tls_band": est["tls_band"], "tls_mu": est["tls_mu"]}
    state, _res, linearize, *_ = bundle.build_schur_problem(rig, obs, fix_intrinsics=False)
    r_list, _A, _B = linearize(state)
    sq = np.concatenate([np.sum(r.reshape(-1, 2) ** 2, axis=1) for r in r_list])
    w = bundle._tls_weights(sq, kw["tls_band"], kw["tls_mu"])
    np.testing.assert_array_equal(w, captured[-1].weights)     # exact, not approximately
    assert set(np.unique(w)) <= {0.0, 1.0} and 0.6 < w.mean() < 0.95


def test_tls_covariance_equals_hand_computed_weighted_l2_sandwich():
    """``kernel="tls"`` through the Schur structure == ``c·G⁻¹ M G⁻¹`` built by hand from the
    dense Jacobian with the binary inlier weights (G = Σ w JᵀJ, M = Σ_g Ψ_g Ψ_gᵀ over frames,
    c = [G/(G−1)]·[(N−1)/(N−K)] on inlier corners), on the shared block."""
    rig, obs, _gt = _tls_rig()
    kw = bundle.covariance_estimator(rig)
    unc = bundle.shared_covariance(rig, obs, fix_intrinsics=False, **kw)

    state, residual, jacobian, _retract, K = bundle.build_problem(
        rig, obs, fix_intrinsics=False, fix_extrinsics=False)
    r = np.asarray(residual(state), float)
    J = np.asarray(jacobian(state), float)
    frame = np.concatenate([[o.frame_id] * len(o.point_rows) for o in obs])
    rb = r.reshape(-1, 2)
    w = (np.sum(rb ** 2, axis=1) <= kw["tls_band"] ** 2).astype(float)
    assert np.array_equal(w, bundle._tls_weights(np.sum(rb ** 2, 1), kw["tls_band"],
                                                 kw["tls_mu"]))
    wr = np.repeat(w, 2)
    G = (J * wr[:, None]).T @ J
    score = (J * (wr * r)[:, None]).reshape(-1, 2, K).sum(axis=1)     # per-corner ω J_iᵀ r_i
    frames = np.unique(frame)
    Psi = np.array([score[frame == f].sum(axis=0) for f in frames])
    M = Psi.T @ Psi
    n, n_clu = int(w.sum()), len(frames)
    M *= (n_clu / (n_clu - 1.0)) * ((n - 1.0) / (n - K))
    d = 1.0 / np.sqrt(np.diag(G))
    Ginv = d[:, None] * np.linalg.inv(d[:, None] * G * d[None, :]) * d[None, :]
    C = Ginv @ M @ Ginv

    cam_d, intr_d, Pn = bundle._report_column_layout(rig, fix_intrinsics=False,
                                                     fix_extrinsics=False)
    dense_cols, shared_cols = [], []
    for c in sorted(cam_d):
        dense_cols += range(cam_d[c], cam_d[c] + 6)
        shared_cols += range(unc["cam_col"][c], unc["cam_col"][c] + 6)
    for c in sorted(intr_d):
        dense_cols += range(intr_d[c], intr_d[c] + Pn[c])
        shared_cols += range(unc["intr_col"][c], unc["intr_col"][c] + Pn[c])
    assert sorted(shared_cols) == list(range(unc["cov"].shape[0]))
    C_hand = C[np.ix_(dense_cols, dense_cols)]
    C_schur = unc["cov"][np.ix_(shared_cols, shared_cols)]
    s = np.sqrt(np.diag(C_hand))
    rel = np.max(np.abs(C_schur - C_hand) / np.outer(s, s))           # correlation-scaled
    assert rel < 1e-8, rel
    np.testing.assert_allclose(np.sqrt(np.diag(C_schur)), s, rtol=1e-8)
    assert unc["n_blocks"] == n and unc["kernel"] == "tls"


def test_dense_parameter_covariance_matches_schur_in_tls_mode(monkeypatch):
    """The dense path drops rejected corners the same way; compared with a jitter-free
    inverse (the stock one's trace-relative jitter moves ill-conditioned focal directions by
    ~0.4%, see test_shared_covariance._dense_reference)."""
    import ds_msp.core.covariance as cov

    def scaled_inv(A, _jitter):
        A = 0.5 * (A + A.T)
        d = 1.0 / np.sqrt(np.diag(A))
        return d[:, None] * np.linalg.inv(d[:, None] * A * d[None, :]) * d[None, :]
    monkeypatch.setattr(cov, "_sym_inv", scaled_inv)
    rig, obs, _gt = _tls_rig()
    kw = bundle.covariance_estimator(rig)
    schur = bundle.parameter_covariance(rig, obs, fix_intrinsics=False, **kw)
    dense = bundle._dense_parameter_covariance(
        rig, obs, fix_intrinsics=False, fix_extrinsics=False, small_cluster_correction=True,
        scale=None, **kw)
    assert dense["n_blocks"] == schur["n_blocks"]
    for c in rig.cameras:
        for key in ("extrinsic_std", "intrinsic_std"):
            a, b = schur["clustered"][c][key], dense["clustered"][c][key]
            if a is not None:
                np.testing.assert_allclose(a, b, rtol=1e-6)


def test_pipeline_pair_sigma_uses_the_final_tls_weights():
    """Regression: the uncertainty gate's pair sigmas of a GNC-TLS calibration must equal the
    weighted-L2 sandwich on the TLS inliers (dropped outliers), not the Cauchy + MAD default
    (which differed by 0.89-1.22x in sigma on this capture)."""
    rig, obs, _gt = _tls_rig()
    band = 3.03 * NOISE_BOUND
    ref = bundle.pair_uncertainty(
        rig, bundle.shared_covariance(rig, _inlier_obs(rig, obs, band), fix_intrinsics=False,
                                      kernel="none"))
    got = extrinsic_uncertainty(rig, obs, fix_intrinsics=False, structure_mode="off")["pairs"]
    for (a, b), p in ref.items():
        row = got[f"{a}-{b}"]
        assert row["rotation_sigma_deg"] == pytest.approx(p["rotation_sigma_deg"], rel=1e-6)
        assert row["centre_sigma"] == pytest.approx(p["centre_sigma"], rel=1e-6)


def test_final_m_estimator_stage_keeps_the_cauchy_mad_covariance():
    """When the last stage is an M-estimator (rigid board refinement without noise_bound), the
    recorded estimator is that kernel with its MAD auto-scale: identical to the old default."""
    obj, obs, img_size, _gt, models = make_rig(n_cam=2, n_frame=10, noise_px=0.3, seed=4)
    rig = calibrate_rig(obj, copy.deepcopy(obs), img_size, fix_intrinsics=True,
                        front_end=make_fixed_intrinsic_front_end(models), structure_mode="rigid")
    est = rig.solver_report["estimator"]
    assert est["stage"].startswith("d_rigid") and est["kernel"] == "cauchy"
    kw = bundle.covariance_estimator(rig)
    assert kw == {"kernel": "cauchy", "scale": None}
    a = bundle.shared_covariance(rig, obs, refine_boards=True, **kw)
    b = bundle.shared_covariance(rig, obs, refine_boards=True)
    np.testing.assert_array_equal(a["cov"], b["cov"])


def test_no_estimator_record_falls_back_to_the_default():
    rig, _obs, _gt = _tls_rig(n_cam=2, n_frame=8)
    rig.solver_report = {"stages": []}
    assert bundle.covariance_estimator(rig) == {}
    rig.solver_report = {"estimator": None}
    assert bundle.covariance_estimator(rig) == {}
    rig.solver_report = {"estimator": {"kernel": "tls", "tls_band": 0.1, "residual": "angular"}}
    assert bundle.covariance_estimator(rig) == {}
    with pytest.raises(ValueError):
        bundle.shared_covariance(rig, _obs, kernel="tls")


@pytest.mark.slow
def test_tls_pair_sigma_coverage_monte_carlo():
    """Fast version of the coverage Monte-Carlo (inlier noise 0.3 px, 20% gross outliers,
    noise_bound 0.3): per-axis 2-sigma coverage of the reference pair's rotation and centre
    with the TLS-consistent covariance. The 500-capture run gave 0.919 / 0.908 (0.935 / 0.929
    t-widened); this 10-capture subset only guards against gross mis-calibration of sigma."""
    z = []
    for seed in range(10):
        rig, obs, gt = _tls_rig(seed=1000 + seed, n_frame=20)
        unc = bundle.shared_covariance(rig, obs, fix_intrinsics=False,
                                       **bundle.covariance_estimator(rig))
        pu = bundle.pair_uncertainty(rig, unc)
        for b in (1, 2):
            T = rig.T_c_g[b] @ np.linalg.inv(rig.T_c_g[0])
            Gt = gt[b] @ np.linalg.inv(gt[0])
            Rw = Gt[:3, :3].T @ T[:3, :3]
            dw = 0.5 * np.array([Rw[2, 1] - Rw[1, 2], Rw[0, 2] - Rw[2, 0], Rw[1, 0] - Rw[0, 1]])
            dC = (-T[:3, :3].T @ T[:3, 3]) - (-Gt[:3, :3].T @ Gt[:3, 3])
            z.extend(np.r_[dw, dC] / np.sqrt(np.diag(np.asarray(pu[(0, b)]["covariance"]))))
    z = np.abs(np.asarray(z))
    assert np.mean(z <= 2.0) > 0.85, np.mean(z <= 2.0)
    assert 0.7 < np.sqrt(np.mean(z ** 2)) < 1.4, np.sqrt(np.mean(z ** 2))
