r"""In-house manifold Levenberg–Marquardt solver (pure NumPy).

Why this exists
---------------
``scipy.optimize.least_squares`` is a *black box*: it owns the iterate loop, so it
cannot **re-base** a manifold parameterization. Optimizing a rotation as a local
perturbation ``δω`` only pays off if, after each accepted step, you fold ``δω`` back
into the base pose and reset ``δω → 0`` — keeping it small and the right-Jacobian
``J_r(δω) ≈ I``. SciPy keeps the base fixed for the whole solve, so ``δω`` drifts
large (back toward the ``‖δω‖ = π`` singularity) and you pay the manifold's extra
Jacobian cost for none of its benefit. That is exactly why the SciPy manifold
calibration came out *slower and less robust* than flat axis-angle.

This solver owns the loop and re-bases every iteration by construction: the caller's
``retract`` produces a new *base* state and we always re-linearize there, so the
increment ``δ`` is, definitionally, the small step away from the current base.

What it does (the parts that make Lie fast *and* robust)
--------------------------------------------------------
* **Gauss–Newton / Levenberg–Marquardt** on the normal equations, solved directly by
  Cholesky (no generic dense TRF) — the system is ``K×K`` in the tangent dimension.
* **Manifold re-basing** via the caller-supplied ``retract`` — the increment never
  drifts toward the chart singularity.
* **IRLS robust kernels** (Huber / pseudo-Huber / Cauchy / Geman-McClure) folded into
  the normal equations, with optional **MAD auto-scale** (re-estimated each iteration)
  and **graduated non-convexity** to escape spurious basins. See :mod:`.robust`.
* **Marquardt damping** ``λ·diag(H)`` (unit-aware) with a floor so flat columns are
  still damped, plus a **Nielsen gain-ratio** schedule.
* **Cholesky with escalating, scale-aware jitter** for rank-deficient / ill-conditioned
  Hessians — never throws, degrades gracefully to a damped identity.
* **Accept/reject** on the robust cost so the iterate can never diverge.

The caller plugs in the geometry through three callables; the solver is geometry-blind,
so the same loop drives two-view BA and multi-image calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from .robust import (
    auto_kernel_scale, gnc_scale, gnc_tls_mu_init, gnc_tls_weight,
    robust_cost, robust_weight, studentized_scale_factors,
    GNC_TLS_CONTINUATION, VALID_KERNELS,
)


#: Termination status of a solve (Ceres-summary style). ``CONVERGED``: a convergence test
#: passed at a finite cost. ``NO_CONVERGENCE``: the iteration or damping budget ran out first.
#: ``NUMERICAL_FAILURE``: the cost, residual or linearisation went non-finite.
CONVERGED = "CONVERGED"
NO_CONVERGENCE = "NO_CONVERGENCE"
NUMERICAL_FAILURE = "NUMERICAL_FAILURE"


@dataclass
class OptResult:
    """Outcome of :func:`lm_solve`. ``state`` is the refined state object the caller
    passed in / built via ``retract``; the rest are diagnostics."""
    state: object
    cost: float
    rms: float
    iterations: int
    success: bool
    converged: bool
    final_lambda: float
    #: Per-block inlier weights from a graduated solve (:func:`gnc_tls_solve`); ``None`` for
    #: the plain :func:`lm_solve` path. ≈binary after GNC-TLS converges (1 inlier / 0 outlier).
    weights: Optional[np.ndarray] = None
    #: One of :data:`CONVERGED`, :data:`NO_CONVERGENCE`, :data:`NUMERICAL_FAILURE`.
    status: str = CONVERGED
    #: Why the loop stopped: ``"step_tol"``, ``"lambda_max"``, ``"max_iter"``,
    #: ``"non_finite"``, ``"function_tol"`` (:func:`schur_lm` only), or
    #: for a graduated solve ``"binary"`` / ``"cost_stable"`` /
    #: ``"max_outer"`` / ``"no_inliers"``.
    stop_reason: str = ""
    #: Scaled gradient ``gᵀ diag(D)⁻¹ g / (2 cost)`` at the last linearisation point (the
    #: returned state unless the final step was accepted): the fraction of the cost a
    #: steepest-descent step in the damping metric could still remove. Components the caller's
    #: ``bound_active`` marks (a parameter held at a bound with the gradient pushing outward)
    #: are left out: the projected gradient, i.e. the KKT test for box bounds. ``nan`` when
    #: undefined (no iteration ran, or zero cost).
    gradient_ratio: float = float("nan")
    #: Observations left out of the solve because they projected outside the model's valid
    #: domain at its start. The caller sets this; the solver never sees those rows.
    excluded: int = 0
    #: GNC-TLS surrogate parameter ``mu`` that :attr:`weights` were evaluated with on the
    #: returned state (graduated solves only, else ``None``): with the inlier band it
    #: reproduces the final weights exactly via :func:`~.robust.gnc_tls_weight`.
    gnc_mu: Optional[float] = None


def _status(stop_reason: str, gradient_ratio: float, f: float,
            rms: float = float("nan")) -> str:
    """Map a dense/Schur LM stop to a termination status.

    Converged when the step test passed, when the scaled gradient left is negligible against
    the cost (``gradient_ratio <= GRADIENT_RATIO_TOL``, whatever stopped the loop: a damping
    stall or the iteration budget), or when the cost is exactly zero, the global minimum of a
    non-negative cost.

    :func:`schur_lm`'s statistical function test also needs a small gradient. It scales with
    the cost, so it assumes the cost is at noise level: on a diverged state (RMS 5e5 px) a step
    that changes the cost little meets it with ``gradient_ratio`` 0.2. On the real-data
    benchmark, genuine function-test stops end at ``<= 4e-8``.

    A fit at rounding level (``rms <= RMS_ROUNDING_FLOOR``) has converged whatever stopped it:
    ``gradient_ratio`` divides rounding noise by rounding noise there and reads about 1.
    """
    if stop_reason == "non_finite":
        return NUMERICAL_FAILURE
    # a vanishing step alone is not convergence: rejected steps that leave the model domain
    # also shrink it, with a large gradient remaining (a solve pinned at a domain edge)
    if (f == 0.0 or rms <= RMS_ROUNDING_FLOOR
            or gradient_ratio <= GRADIENT_RATIO_TOL
            or (stop_reason in ("function_tol", "step_tol") and np.isnan(gradient_ratio))):
        return CONVERGED
    return NO_CONVERGENCE


#: Gradient convergence test: a solve has converged when at most this fraction of its cost
#: could still be removed by a steepest-descent step in the damping metric (the same order as
#: Ceres' default ``function_tolerance``). On the real-data benchmark, damping stalls end at
#: ``<= 4e-17`` and deliberately truncated solves at ``1e-3``..``4``, so 1e-6 separates them.
GRADIENT_RATIO_TOL = 1e-6

#: Residual RMS, in the residuals' units (pixels here), below which a fit is at rounding level.
#: Double-precision pixel coordinates near 1e3 round at about 1e-13, and no measurement is this
#: precise, so only noise-free data reaches it and a diverged state cannot.
RMS_ROUNDING_FLOOR = 1e-9

#: :func:`schur_lm` statistical stopping rule. With ``M`` residuals at cost ``f``, ``2f/M``
#: estimates the residual variance, so a cost change ``Δf`` is ``Δχ² ≈ M·Δf/f``, and a solve
#: stopped ``Δχ²`` short of the optimum sits about ``√Δχ²`` standard deviations from it.
#: The loop stops when a trial step, accepted or rejected, changes the cost by at most
#: ``SCHUR_CHI2_TOL·f/M``: about 0.01σ for any problem size. A fixed relative tolerance
#: (Ceres' ``function_tolerance``) does not scale this way: at 1e-6 and 1e5 residuals it can
#: stop 0.3σ short. There is no matching gradient test: ``gᵀD⁻¹g`` uses the Jacobi metric,
#: which under ill-conditioning can understate the remaining decrease by orders of magnitude.
#: Near the optimum the absolute step test can stay unmet while each iteration only raises
#: the damping; this test ends such tails.
SCHUR_CHI2_TOL = 1e-4


def _gradient_ratio(g: np.ndarray, D: np.ndarray, f: float,
                    active: Optional[np.ndarray] = None) -> float:
    if not (np.isfinite(f) and f > 0.0):
        return float("nan")
    if active is not None:
        g = np.where(active, 0.0, g)
    return float(g @ (g / D)) / (2.0 * f)


def box_active(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Coordinates of a box-bounded parameter vector whose bound is active against the
    gradient ``g`` of the cost: ``x`` at ``lo`` with ``g > 0``, or at ``hi`` with ``g < 0``
    (descent along ``-g`` would leave the box). A clipping retraction puts ``x`` exactly on
    the bound, so the comparison is exact. These are the coordinates the KKT conditions
    exempt from the stationarity test."""
    x, lo, hi, g = (np.asarray(a, float) for a in (x, lo, hi, g))
    return ((x <= lo) & (g > 0.0)) | ((x >= hi) & (g < 0.0))


def _hold_active(H: np.ndarray, g: np.ndarray,
                 active: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Restrict the step system ``(H + λD) δ = -g`` to the free coordinates: rows and columns
    of the ``active`` ones are replaced by the identity and their ``g`` by 0, so their step is
    exactly 0 and the free step is ``-(H_FF + λD_F)⁻¹ g_F``. The sign of ``g`` does not matter.

    Clipping the full step after the solve instead keeps, in the free coordinates, the
    compensation ``-H_FF⁻¹ H_FA δ_A`` for a move of the active ones that never happens. With a
    strongly coupled bound parameter (UCM/EUCM/DS ``alpha`` against focal) that step can fail
    at every damping until ``lam_max``. Returns ``(H, g)`` unchanged when nothing is active."""
    if active is None or not active.any():
        return H, g
    H = H.copy()
    H[active, :] = 0.0
    H[:, active] = 0.0
    H[active, active] = 1.0
    return H, np.where(active, 0.0, g)


def _update_lambda(accepted: bool, lam: float, nu: float, *, schedule: str,
                   pred: float, actual: float, lam_min: float,
                   lam_max: float) -> tuple[float, float]:
    """One Levenberg–Marquardt damping update, shared by the dense and Schur loops.

    ``classic``: ÷3 on accept, ×3 on reject. ``nielsen``: gain ratio
    ``ρ = actual / pred`` → ``λ·max(⅓, 1−(2ρ−1)³)`` on accept (``ν←2``),
    ``λ·ν`` on reject (``ν←2ν``). Returns ``(lam, nu)``.
    """
    if accepted:
        if schedule == "nielsen":
            rho = actual / pred if pred > 1e-30 else 1.0
            lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), lam_min)
            nu = 2.0
        else:
            lam = max(lam / 3.0, lam_min)
    else:
        if schedule == "nielsen":
            lam = min(lam * nu, lam_max)
            nu *= 2.0
        else:
            lam = min(lam * 3.0, lam_max)
    return lam, nu


def _safe_inv(M: np.ndarray) -> np.ndarray:
    """Inverse of a small SPD block with scale-aware jitter if near-singular.

    The outer LM loop owns regularization and rejects bad trial steps before increasing
    damping. Adding unconditional block-level regularization here changes that acceptance
    path, so jitter is reserved for an actually singular inverse.
    """
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        scale = max(float(np.trace(M)) / M.shape[0], 1.0)
        return np.linalg.inv(M + 1e-8 * scale * np.eye(M.shape[0]))


def _schur_terms(Vs: List[np.ndarray], Ws: List[np.ndarray], gbs: List[np.ndarray],
                 Dbs: List[np.ndarray], lam: float, shared_dim: int, local_dim: int
                 ) -> Tuple[np.ndarray, ...]:
    """Per-group terms of the Schur complement, stacked: ``Vinv_i = (V_i + lam diag(D_i))^-1``
    (:func:`_safe_inv`), ``W_i``, ``g_i``, ``W_i Vinv_i W_i^T`` and ``W_i Vinv_i g_i``.

    The groups share their block sizes, so each product is one batched NumPy/LAPACK call that
    applies the same per-matrix operation as a loop over the groups; a singular block sends
    every group through :func:`_safe_inv` one by one, as the loop would."""
    n = len(Vs)
    if n == 0:
        return (np.zeros((0, local_dim, local_dim)), np.zeros((0, shared_dim, local_dim)),
                np.zeros((0, local_dim)), np.zeros((0, shared_dim, shared_dim)),
                np.zeros((0, shared_dim)))
    W_s = np.stack(Ws)
    gb_s = np.stack(gbs)
    damped = np.stack(Vs) + lam * np.stack([np.diag(Db) for Db in Dbs])
    try:
        Vinv_s = np.linalg.inv(damped)
    except np.linalg.LinAlgError:
        Vinv_s = np.stack([_safe_inv(M) for M in damped])
    Y_s = np.matmul(W_s, Vinv_s)                                  # (n, shared, local)
    return (Vinv_s, W_s, gb_s, np.matmul(Y_s, W_s.transpose(0, 2, 1)),
            np.matmul(Y_s, gb_s[:, :, None])[:, :, 0])


def _cho_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``(L L^T) x = b`` from a lower Cholesky factor, NumPy-only.

    The math-foundation layer must stay free of scipy (import-linter contract /
    ``tests/contract/test_independence.py``), so perform the two triangular substitutions
    directly instead of routing triangular factors through a generic dense driver.
    :func:`math.fsum` accurately accumulates cancellation-prone rows without depending on
    a BLAS reduction order, which matters for the ill-conditioned Schur systems this solver
    encounters.
    """
    L = np.asarray(L)
    b = np.asarray(b)
    if L.ndim != 2 or L.shape[0] != L.shape[1] or b.shape != (L.shape[0],):
        raise ValueError("expected square L and a matching vector b")

    y = np.empty_like(b, dtype=np.result_type(L.dtype, b.dtype, float))
    for i in range(len(b)):
        acc = fsum((L[i, :i] * y[:i]).tolist())
        y[i] = (b[i] - acc) / L[i, i]

    x = np.empty_like(y)
    for i in range(len(b) - 1, -1, -1):
        acc = fsum((L[i + 1:, i] * x[i + 1:]).tolist())
        x[i] = (y[i] - acc) / L[i, i]
    return x


def _solve_damped(H: np.ndarray, g: np.ndarray, lam: float,
                  D: np.ndarray) -> np.ndarray:
    """Solve ``(H + λ·diag(D)) δ = -g`` by Cholesky, with escalating scale-aware
    jitter if the damped Hessian is not positive-definite (rank-deficient pose,
    near-degenerate geometry). Falls back to a scaled identity as a last resort."""
    K = H.shape[0]
    A = H + lam * np.diag(D)
    try:
        L = np.linalg.cholesky(A)
        return _cho_solve(L, -g)
    except np.linalg.LinAlgError:
        pass
    # A fixed +εI is negligible against a ~1e6-trace pixel² Hessian, so tie the
    # jitter to tr(H)/K and grow it ×100 per retry.
    scale = max(float(np.trace(H)) / K, 1.0)
    fb = 1.0
    for _ in range(4):
        try:
            jit = (fb + 1e-8 * fb * scale)
            L = np.linalg.cholesky(A + jit * np.eye(K))
            return _cho_solve(L, -g)
        except np.linalg.LinAlgError:
            fb *= 100.0
    # Last resort: pure scaled-identity step (a tiny gradient-descent move).
    return -g / (scale)


def lm_solve(
    state0: object,
    residual: Callable[[object], np.ndarray],
    jacobian: Callable[[object], np.ndarray],
    retract: Callable[[object, np.ndarray], object],
    *,
    block: int = 2,
    max_iter: int = 50,
    tol: float = 1e-9,
    lam_init: float = 1e-3,
    lam_min: float = 1e-12,
    lam_max: float = 1e12,
    damping: str = "marquardt",
    schedule: str = "nielsen",
    robust_kernel: str = "none",
    robust_scale: float | str = 1.0,
    robust_scale_floor: float = 0.3,
    gnc_start: float = 0.0,
    gnc_iters: int = 0,
    weights: Optional[np.ndarray] = None,
    studentize: bool = False,
    linear_solve: Optional[Callable[[np.ndarray, np.ndarray, float, np.ndarray], np.ndarray]] = None,
    on_iter: Optional[Callable[[int, int, float, float, Any], None]] = None,
    bound_active: Optional[Callable[[object, np.ndarray], np.ndarray]] = None,
) -> OptResult:
    r"""Minimize ``Σ_i w_i ρ(‖r_i‖²)`` on a manifold by re-basing Levenberg–Marquardt.

    Parameters
    ----------
    state0
        Opaque state object (e.g. ``(R, t, X)``). Only the three callables touch it.
    residual(state) -> (M,)
        Stacked residual vector. Consecutive groups of ``block`` entries form one
        robustness unit ``r_i`` (so ``M`` must be a multiple of ``block``).
    jacobian(state) -> (M, K)
        Jacobian of ``residual`` **with respect to the tangent increment ``δ`` at
        ``δ = 0``** (i.e. the local-perturbation / right Jacobian). ``K`` is the
        tangent dimension. Because we re-base every step, this is evaluated at the
        current base where the perturbation is zero — the cheap form (no ``J_r``).
    retract(state, δ) -> state
        Apply a tangent step: produce a new *base* state ``state ⊞ δ``. This is where
        the re-basing lives (``R ← R·exp(δω)`` etc.).
    block
        Residual components per robustness unit (2 for image points).
    robust_kernel, robust_scale
        See :mod:`.robust`. ``robust_scale='auto'`` re-estimates the inlier scale by
        MAD each iteration (Huber Proposal-2).
    gnc_start, gnc_iters
        Graduated non-convexity: anneal the kernel scale from ``gnc_start`` down to
        the calibrated scale over ``gnc_iters`` iterations (0 disables).
    weights
        Optional per-block confidence weights ``(M//block,)``.
    studentize
        **Opt-in** bounded-influence IRLS (default ``False`` = behavior unchanged).
        When ``True``, the robust kernel is applied to the *studentized* squared
        residual ``s̃_i = r_iᵀ (I − H_ii + εI)⁻¹ r_i`` instead of the raw ``‖r_i‖²``
        (:func:`ds_msp.core.robust.studentized_scale_factors`), so a high-leverage
        outlier whose raw residual self-masks (it pulled the fit toward itself) is
        still inflated and down-weighted. The deflation factors are rebuilt from the
        Jacobian at each re-based iterate; the MAD auto-scale and the accept/reject
        cost use the same studentized metric so the comparison stays consistent.
    linear_solve(H, g, lam, D) -> δ
        Optional custom linear solver (e.g. a Schur-complement BA solve). Defaults to
        dense damped Cholesky :func:`_solve_damped`.
    on_iter(it, max_iter, rms, cost, state)
        Optional callback fired once per outer iteration with the *current best* (plain,
        non-robust) RMS and cost — i.e. after this iteration's step is applied if accepted,
        unchanged if rejected (a flat reading is a real plateau, not a stall in reporting) —
        plus the current opaque ``state`` object itself, so a caller in a layer that
        understands ``state``'s shape (e.g. ``rig/bundle.py``) can render the actual live
        geometry, not just the scalar trace. This solver never inspects `state`'s contents,
        so passing it adds no coupling here. Side-effect only; does not affect the solve.
    bound_active(state, g) -> (K,) bool
        Optional, for a ``retract`` that clips parameters to a box: marks the tangent
        coordinates held at a bound with the gradient pushing outward (see
        :func:`box_active`). They are held for that step (:func:`_hold_active`) and left out
        of the convergence test, which then checks the projected gradient (KKT).

    Returns
    -------
    OptResult
        ``state`` plus cost / RMS / iteration diagnostics. ``rms`` is the plain
        (non-robust) RMS of ``‖r_i‖`` so it stays comparable across kernels.
    """
    if robust_kernel not in VALID_KERNELS:
        raise ValueError(f"robust_kernel must be one of {VALID_KERNELS!r}")
    if damping not in ("marquardt", "isotropic"):
        raise ValueError("damping must be 'marquardt' or 'isotropic'")
    if schedule not in ("nielsen", "classic"):
        raise ValueError("schedule must be 'nielsen' or 'classic'")
    solve = linear_solve or _solve_damped
    auto = robust_scale == "auto"

    def block_norms(r: np.ndarray) -> np.ndarray:
        return np.linalg.norm(r.reshape(-1, block), axis=1)

    def block_sq(r: np.ndarray, F: Optional[np.ndarray]) -> np.ndarray:
        """Squared block residual ``s_i`` — studentized ``r_iᵀ F_i r_i`` when the
        deflation factors ``F`` are given, plain ``‖r_i‖²`` otherwise."""
        if F is None:
            return block_norms(r) ** 2
        rp = r.reshape(-1, block)
        return np.einsum("nk,nkl,nl->n", rp, F, rp)

    def scale_at(it: int, r: np.ndarray, F: Optional[np.ndarray] = None) -> float:
        if robust_kernel == "none":
            return 1.0
        bn = (block_norms(r) if F is None
              else np.sqrt(np.maximum(block_sq(r, F), 0.0)))
        c = (auto_kernel_scale(bn, robust_kernel, robust_scale_floor)
             if auto else float(robust_scale))
        if gnc_iters > 0 and gnc_start > 0:
            # With auto scale, GNC multiplies the current σ̂; otherwise it is the
            # absolute schedule wide→c.
            if auto:
                c = gnc_scale(it, gnc_iters, gnc_start, 1.0) * c
            else:
                c = gnc_scale(it, gnc_iters, gnc_start, c)
        return c

    def cost(r: np.ndarray, c: float, F: Optional[np.ndarray] = None) -> float:
        s = block_sq(r, F)
        rho = robust_cost(s, robust_kernel, c)
        if weights is not None:
            rho = rho * weights
        return float(rho.sum())

    def row_weights(r: np.ndarray, c: float,
                    F: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if robust_kernel == "none" and weights is None:
            return None
        s = block_sq(r, F)
        w = robust_weight(s, robust_kernel, c)
        if weights is not None:
            w = w * weights
        return np.repeat(w, block)                         # per-block → per-row

    state = state0
    r = np.asarray(residual(state), float)
    if r.size % block:
        raise ValueError(f"residual length {r.size} not a multiple of block {block}")
    c = scale_at(0, r)
    f = cost(r, c)
    lam, nu = lam_init, 2.0
    it = 0
    stop_reason = "max_iter"
    g_ratio = float("nan")
    if not np.isfinite(f):
        return _finish(state, r, f, 0, lam, "non_finite", g_ratio, block)

    for it in range(1, max_iter + 1):
        J = F = None
        if studentize:
            # Deflation factors are Jacobian-only, so build them once per iterate
            # and reuse for the scale, the cost recompare, and the accept/reject.
            J = np.asarray(jacobian(state), float)
            F = studentized_scale_factors(J, weights, block=block)
        c = scale_at(it - 1, r, F)
        if auto or (gnc_iters > 0 and gnc_start > 0) or studentize:
            f = cost(r, c, F)                               # kernel moved: recompare
        if J is None:
            J = np.asarray(jacobian(state), float)
        wr = row_weights(r, c, F)
        if wr is None:
            H = J.T @ J
            g = J.T @ r
        else:
            Jw = J * wr[:, None]
            H = J.T @ Jw
            g = Jw.T @ r
        D = (np.maximum(np.diag(H), 1e-12) if damping == "marquardt"
             else np.ones(H.shape[0]))
        if not (np.isfinite(H).all() and np.isfinite(g).all()):
            # No step can be trusted from a non-finite linearisation; every trial would be
            # rejected, so stopping here returns the same state the old loop did.
            stop_reason = "non_finite"
            break
        act = None if bound_active is None else bound_active(state, g)
        g_ratio = _gradient_ratio(g, D, f, act)

        H_free, g_free = _hold_active(H, g, act)
        delta = solve(H_free, g_free, lam, D)
        if np.isfinite(delta).all():
            state_try = retract(state, delta)
            r_try = np.asarray(residual(state_try), float)
            f_try = cost(r_try, c, F)                # same F: consistent comparison
        else:
            f_try = float("nan")

        accepted = f_try < f                         # False for a NaN trial cost
        pred = 0.5 * float(delta @ (lam * D * delta - g))   # model's predicted reduction
        lam, nu = _update_lambda(accepted, lam, nu, schedule=schedule, pred=pred,
                                 actual=f - f_try, lam_min=lam_min, lam_max=lam_max)
        if accepted:
            state, r, f = state_try, r_try, f_try
        if on_iter is not None:
            bn_now = block_norms(r)
            on_iter(it, max_iter,
                   float(np.sqrt((bn_now ** 2).mean())) if bn_now.size else float("nan"), f,
                   state)
        if accepted:
            if float(np.max(np.abs(delta))) < tol:
                stop_reason = "step_tol"
                break
        elif lam >= lam_max:
            stop_reason = "lambda_max"
            break

    return _finish(state, r, f, it, lam, stop_reason, g_ratio, block)


def _finish(state: object, r: np.ndarray, f: float, it: int, lam: float, stop_reason: str,
            g_ratio: float, block: int) -> OptResult:
    """Build the :class:`OptResult` of a dense or Schur LM solve."""
    bn = np.linalg.norm(r.reshape(-1, block), axis=1)
    rms = float(np.sqrt((bn ** 2).mean())) if bn.size else float("nan")
    if stop_reason != "non_finite" and not (np.isfinite(f) and np.isfinite(r).all()):
        stop_reason = "non_finite"
    status = _status(stop_reason, g_ratio, f, rms)
    return OptResult(state=state, cost=f, rms=rms, iterations=it,
                     success=status == CONVERGED, converged=stop_reason == "step_tol",
                     final_lambda=lam, status=status, stop_reason=stop_reason,
                     gradient_ratio=g_ratio)


def gnc_tls_solve(
    state0: object,
    residual: Callable[[object], np.ndarray],
    jacobian: Callable[[object], np.ndarray],
    retract: Callable[[object, np.ndarray], object],
    *,
    noise_bound: float,
    block: int = 2,
    max_outer: int = 100,
    continuation: float = GNC_TLS_CONTINUATION,
    inner_max_iter: int = 50,
    weights: Optional[np.ndarray] = None,
    **lm_kwargs: Any,
) -> OptResult:
    r"""High-breakdown, **median-free** robust optimization via Graduated
    Non-Convexity with a Truncated-Least-Squares surrogate (Yang et al., RA-L 2020).

    Why this exists (vs ``lm_solve(robust_kernel=..., robust_scale='auto')``)
    -----------------------------------------------------------------------
    The redescending-kernel + MAD-auto-scale path keys the inlier band off the **median**, whose
    breakdown point is exactly **50%**. Past half gross outliers the auto-scale is dragged up,
    the kernel never tightens to the true band, and the solve fails. ``gnc_tls_solve`` instead
    graduates a *truncated* surrogate against an **explicit noise bound** ``c̄ = noise_bound``
    (in calibration this is known — the expected reprojection σ), so it recovers **well past 50%**
    contamination and returns a **hard inlier set**. It is deterministic. This generic wrapper
    uses local LM for each weighted variable update and therefore still depends on ``state0``;
    the no-initial-guess/global guarantees of GNC variants with globally solved variable updates
    do not apply here.

    It reuses :func:`lm_solve` as the inner weighted least-squares solver: each graduation level
    fixes per-block weights and runs an ordinary (non-robust) weighted solve, so the same Lie
    re-basing, damping, and Cholesky-jitter robustness apply.

    Parameters
    ----------
    noise_bound
        The inlier scale ``c̄`` in residual-norm units (e.g. pixels for a 2-D reprojection block);
        the inlier band is ``barc2 = c̄²``. Pick ``c̄`` from a χ² bound on the expected noise σ
        (2-DoF 99% ⇒ ``c̄ ≈ 3.03·σ``), **not** from a MAD estimate.
    block
        Residual components per robustness unit (2 for image points, 3 for 3-D registration).
    max_outer, continuation
        Graduation budget and geometric ``μ`` growth (``μ ← μ·continuation`` each level).
    inner_max_iter, weights, **lm_kwargs
        Forwarded to the inner :func:`lm_solve` (``weights`` are optional per-block confidence
        priors, multiplied into the TLS weights; e.g. ``damping``, ``schedule``, ``tol``).

    Returns
    -------
    OptResult
        With ``weights`` set to the final per-block inlier weights (≈1 inlier / ≈0 outlier).
    """
    def inner_solve(state: object, block_weights: Optional[np.ndarray]) -> OptResult:
        return lm_solve(state, residual, jacobian, retract, block=block,
                        robust_kernel="none", weights=block_weights,
                        max_iter=inner_max_iter, **lm_kwargs)
    return _gnc_tls_graduate(state0, residual, inner_solve, noise_bound=noise_bound,
                             block=block, max_outer=max_outer, continuation=continuation,
                             weights=weights)


def gnc_tls_schur_solve(
    state0: object,
    residual: Callable[[object], np.ndarray],
    linearize: Callable[[object], tuple],
    retract: Callable[[object, np.ndarray, np.ndarray], object],
    *,
    noise_bound: float,
    n_groups: int,
    shared_dim: int,
    local_dim: int,
    block: int = 2,
    max_outer: int = 100,
    continuation: float = GNC_TLS_CONTINUATION,
    inner_max_iter: int = 50,
    weights: Optional[np.ndarray] = None,
    **schur_kwargs: Any,
) -> OptResult:
    r"""GNC-TLS robust optimization for **separable** problems — the :func:`schur_lm` analogue
    of :func:`gnc_tls_solve`.

    Same median-free, explicit-``noise_bound``, >50%-breakdown graduation as
    :func:`gnc_tls_solve`, but the inner weighted solve is the sparse Schur-complement
    :func:`schur_lm` — so it drives high-breakdown robustness through bundle adjustment over
    shared intrinsics + per-image poses without paying the dense cost. The per-block TLS weights
    are stacked in the same order ``linearize`` concatenates its groups. See :func:`gnc_tls_solve`
    for the ``noise_bound`` semantics (``c̄ ≈ 3.03·σ`` for a 2-DoF 99% band).
    """
    def inner_solve(state: object, block_weights: Optional[np.ndarray]) -> OptResult:
        return schur_lm(state, residual, linearize, retract, n_groups=n_groups,
                        shared_dim=shared_dim, local_dim=local_dim, block=block,
                        robust_kernel="none", weights=block_weights,
                        max_iter=inner_max_iter, **schur_kwargs)
    return _gnc_tls_graduate(state0, residual, inner_solve, noise_bound=noise_bound,
                             block=block, max_outer=max_outer, continuation=continuation,
                             weights=weights)


def _gnc_tls_graduate(
    state0: object,
    residual: Callable[[object], np.ndarray],
    inner_solve: Callable[[object, Optional[np.ndarray]], OptResult],
    *,
    noise_bound: float,
    block: int,
    max_outer: int,
    continuation: float,
    weights: Optional[np.ndarray],
) -> OptResult:
    """Solver-agnostic GNC-TLS outer loop shared by :func:`gnc_tls_solve` (dense) and
    :func:`gnc_tls_schur_solve` (sparse). ``inner_solve(state, block_weights) -> OptResult``
    runs one ordinary (non-robust) weighted least-squares solve; this loop graduates the
    truncated surrogate ``μ`` against ``barc2 = noise_bound²`` until the per-block weights
    binarize into a hard inlier set."""
    barc2 = float(noise_bound) ** 2
    if barc2 <= 0.0:
        raise ValueError("noise_bound must be positive")

    def block_sq(state: object) -> np.ndarray:
        r = np.asarray(residual(state), float)
        if r.size % block:
            raise ValueError(f"residual length {r.size} not a multiple of block {block}")
        return np.sum(r.reshape(-1, block) ** 2, axis=1)

    # Start with an ordinary unweighted solve from the caller's state — no robustness yet.
    res = inner_solve(state0, weights)
    state = res.state
    s = block_sq(state)
    if res.status == NUMERICAL_FAILURE or not np.isfinite(s).all():
        return _gnc_result(state, s, np.ones_like(s), 0, res, "non_finite", mu=None)
    mu = gnc_tls_mu_init(s, barc2)

    w = np.ones_like(s)
    prev = float("inf")
    outer = 0
    weight_mu = mu
    stop_reason = "max_outer"
    for outer in range(1, max_outer + 1):
        weight_mu = mu
        w = gnc_tls_weight(s, barc2, mu)
        bw = w if weights is None else w * weights
        res = inner_solve(state, bw)
        state = res.state
        s = block_sq(state)
        if res.status == NUMERICAL_FAILURE or not np.isfinite(s).all():
            return _gnc_result(state, s, w, outer, res, "non_finite", mu=weight_mu)
        cost = float((s * w).sum())
        binary = bool(np.all((w <= 1e-9) | (np.abs(1.0 - w) <= 1e-9)))
        if binary or abs(cost - prev) < 1e-12:
            stop_reason = "binary" if binary else "cost_stable"
            break
        mu *= continuation
        prev = cost

    # The last inner solve changes ``state`` and therefore ``s``. Return weights evaluated on
    # that final residual, not the pre-solve weights that drove the last variable update. The
    # latter can be the exact opposite classification when the state moves across the TLS band.
    w = gnc_tls_weight(s, barc2, weight_mu)
    return _gnc_result(state, s, w, outer, res, stop_reason, mu=weight_mu)


def _gnc_result(state: object, s: np.ndarray, w: np.ndarray, outer: int, last: OptResult,
                stop_reason: str, mu: Optional[float] = None) -> OptResult:
    """Graduated-solve :class:`OptResult`. Converged when the graduation ended on its own test
    (binary weights or a stable cost) with at least one inlier: rejecting every block also
    gives binary weights and zero cost, but it estimates nothing. Each level's inner solve is
    deliberately short (``inner_max_iter``), so its budget is not a failure; a non-finite inner
    solve is. This judges the solve as a whole: whether each sensor kept its data is the
    caller's check (:func:`ds_msp.rig.bundle.camera_coverage`)."""
    if stop_reason in ("binary", "cost_stable") and not np.any(w > 0.0):
        stop_reason = "no_inliers"
    if stop_reason == "non_finite":
        status = NUMERICAL_FAILURE
    elif stop_reason in ("max_outer", "no_inliers"):
        status = NO_CONVERGENCE
    elif (last.status != CONVERGED and np.isfinite(last.gradient_ratio)
          and last.gradient_ratio > GRADIENT_RATIO_TOL):
        # the weights settled, but the solve on them stopped short of a stationary point
        status = NO_CONVERGENCE
    else:
        status = CONVERGED
    rms = float(np.sqrt(s.mean())) if s.size else float("nan")
    return OptResult(state=state, cost=float((s * w).sum()), rms=rms, iterations=outer,
                     success=status == CONVERGED, converged=status == CONVERGED,
                     final_lambda=last.final_lambda, weights=w, status=status,
                     stop_reason=stop_reason, gradient_ratio=last.gradient_ratio,
                     gnc_mu=None if mu is None else float(mu))


def schur_lm(
    state0: object,
    residual: Callable[[object], np.ndarray],
    linearize: Callable[[object], tuple],
    retract: Callable[[object, np.ndarray, np.ndarray], object],
    *,
    n_groups: int,
    shared_dim: int,
    local_dim: int,
    block: int = 2,
    max_iter: int = 50,
    tol: float = 1e-9,
    lam_init: float = 1e-3,
    lam_min: float = 1e-12,
    lam_max: float = 1e12,
    schedule: str = "nielsen",
    robust_kernel: str = "none",
    robust_scale: float | str = 1.0,
    robust_scale_floor: float = 0.3,
    gnc_start: float = 0.0,
    gnc_iters: int = 0,
    weights: Optional[np.ndarray] = None,
    on_iter: Optional[Callable[[int, int, float, float, Any], None]] = None,
    bound_active: Optional[Callable[[object, np.ndarray], np.ndarray]] = None,
) -> OptResult:
    r"""Levenberg–Marquardt for **separable** problems: a small block of *shared*
    parameters (``shared_dim``) coupled to ``n_groups`` *independent* per-group local
    blocks (``local_dim`` each, e.g. one 6-DOF pose per image).

    This is sparse bundle adjustment. The Hessian is an *arrow*::

        [ U    W₀  W₁ … ]      U   = shared–shared      (shared_dim²)
        [ W₀ᵀ  V₀     0 ]      Vᵢ  = group i local      (local_dim²)
        [ W₁ᵀ  0   V₁   ]      Wᵢ  = shared–group i      (shared_dim × local_dim)
        [ ⋮              ]

    Marginalizing the (block-diagonal, trivially invertible) ``Vᵢ`` gives a reduced
    ``shared_dim × shared_dim`` system — the **Schur complement** ``S = U − Σ Wᵢ Vᵢ⁻¹ Wᵢᵀ``
    — then each ``δ_localᵢ`` back-substitutes independently. Cost is *linear* in the
    number of groups instead of cubic in the full dimension, so calibration with
    hundreds of images stays fast. Same robust IRLS / auto-scale / GNC / re-basing
    machinery as :func:`lm_solve`.

    Callbacks
    ---------
    residual(state) -> (M,)
        Full stacked residual (for the robust cost / accept-reject).
    linearize(state) -> (r_list, A_list, B_list)
        Per group ``i``: residual ``r_list[i] (mᵢ,)``, shared Jacobian
        ``A_list[i] (mᵢ, shared_dim)``, local Jacobian ``B_list[i] (mᵢ, local_dim)``
        — both w.r.t. the tangent increment at the current (re-based) state.
        Invalid rows should already be zeroed.
    retract(state, δ_shared, δ_local) -> state
        ``δ_shared (shared_dim,)``; ``δ_local (n_groups, local_dim)``.
    weights
        Optional per-block confidence weights ``(M//block,)`` stacked in the same order the
        ``linearize`` groups concatenate (group 0's blocks first, then group 1's, …). Folded
        into the IRLS row weights — this is the hook :func:`gnc_tls_solve` uses to drive a
        graduated solve through the sparse separable solver.
    on_iter(it, max_iter, rms, cost, state)
        Optional per-iteration progress callback — see :func:`lm_solve`.
    bound_active(state, g_shared) -> (shared_dim,) bool
        Optional box-bound mask for the shared block — see :func:`lm_solve`.
    """
    if robust_kernel not in VALID_KERNELS:
        raise ValueError(f"robust_kernel must be one of {VALID_KERNELS!r}")
    auto = robust_scale == "auto"

    def cost(r: np.ndarray, c: float) -> float:
        s = np.linalg.norm(r.reshape(-1, block), axis=1) ** 2
        rho = robust_cost(s, robust_kernel, c)
        if weights is not None:
            rho = rho * weights
        return float(rho.sum())

    def scale_at(it: int, r: np.ndarray) -> float:
        if robust_kernel == "none":
            return 1.0
        bn = np.linalg.norm(r.reshape(-1, block), axis=1)
        c = auto_kernel_scale(bn, robust_kernel, robust_scale_floor) if auto else float(robust_scale)
        if gnc_iters > 0 and gnc_start > 0:
            c = gnc_scale(it, gnc_iters, gnc_start, 1.0) * c if auto else gnc_scale(it, gnc_iters, gnc_start, c)
        return c

    def row_weights(r_i: np.ndarray, ext_w: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if robust_kernel == "none" and ext_w is None:
            return None
        n_blk = r_i.size // block
        if robust_kernel == "none":
            wk = np.ones(n_blk)
        else:
            s = np.linalg.norm(r_i.reshape(-1, block), axis=1) ** 2
            wk = robust_weight(s, robust_kernel, c)
        if ext_w is not None:
            wk = wk * ext_w
        return np.repeat(wk, block)

    state = state0
    r_full = np.asarray(residual(state), float)
    c = scale_at(0, r_full)
    f = cost(r_full, c)
    lam, nu = lam_init, 2.0
    it = 0
    stop_reason = "max_iter"
    g_ratio = float("nan")
    if not np.isfinite(f):
        return _finish(state, r_full, f, 0, lam, "non_finite", g_ratio, block)

    for it in range(1, max_iter + 1):
        c = scale_at(it - 1, r_full)
        if auto or (gnc_iters > 0 and gnc_start > 0):
            f = cost(r_full, c)
        f_tol = SCHUR_CHI2_TOL * f / max(r_full.size, 1)
        r_list, A_list, B_list = linearize(state)

        # Assemble the arrow blocks (with IRLS row weights folded in).
        U = np.zeros((shared_dim, shared_dim))
        ga = np.zeros(shared_dim)
        Vs, Ws, gbs = [], [], []
        boff = 0                                            # running per-block cursor for `weights`
        for r_i, A_i, B_i in zip(r_list, A_list, B_list):
            n_blk = r_i.size // block
            ext = None if weights is None else weights[boff:boff + n_blk]
            boff += n_blk
            w = row_weights(r_i, ext)
            Aw = A_i if w is None else A_i * w[:, None]
            Bw = B_i if w is None else B_i * w[:, None]
            U += A_i.T @ Aw
            ga += Aw.T @ r_i
            Vs.append(B_i.T @ Bw)
            Ws.append(A_i.T @ Bw)
            gbs.append(Bw.T @ r_i)

        Da = np.maximum(np.diag(U).copy(), 1e-12)
        Dbs = [np.maximum(np.diag(V).copy(), 1e-12) for V in Vs]
        if not (np.isfinite(U).all() and np.isfinite(ga).all()
                and all(np.isfinite(V).all() and np.isfinite(W).all() and np.isfinite(gb).all()
                        for V, W, gb in zip(Vs, Ws, gbs))):
            stop_reason = "non_finite"                 # see lm_solve
            break
        act = None if bound_active is None else bound_active(state, ga)
        if f > 0.0:
            gq = ga if act is None else np.where(act, 0.0, ga)
            q = float(gq @ (gq / Da)) + sum(float(gb @ (gb / Db)) for gb, Db in zip(gbs, Dbs))
            g_ratio = q / (2.0 * f)

        # Schur complement onto the shared block.
        S = U + lam * np.diag(Da)
        rhs = -ga
        Vinv_s, W_s, gb_s, YWt_s, Ygb_s = _schur_terms(Vs, Ws, gbs, Dbs, lam,
                                                       shared_dim, local_dim)
        for YWt, Ygb in zip(YWt_s, Ygb_s):          # accumulated in group order
            S -= YWt
            rhs += Ygb
        # Re-symmetrize: ``S -= Y@W.T`` accumulates float asymmetry, and
        # np.linalg.cholesky silently truncates to the lower triangle otherwise.
        S = 0.5 * (S + S.T)
        # Holding a shared coordinate in S is exact: the Schur complement of the free
        # subsystem is S's free-free block, and back-substitution sees δ_shared = 0 there.
        S, rhs = _hold_active(S, rhs, act)
        try:
            L = np.linalg.cholesky(S)
            d_shared = _cho_solve(L, rhs)
        except np.linalg.LinAlgError:
            # Route through the same escalating scale-aware jitter ladder as the
            # dense path (λ=0, D=0 makes _solve_damped solve S·δ = rhs directly).
            d_shared = _solve_damped(S, -rhs, 0.0, np.zeros(shared_dim))

        d_local = np.zeros((n_groups, local_dim))
        if n_groups:
            back = gb_s + np.matmul(W_s.transpose(0, 2, 1), d_shared)
            d_local[:] = -np.matmul(Vinv_s, back[:, :, None])[:, :, 0]

        if np.isfinite(d_shared).all() and np.isfinite(d_local).all():
            state_try = retract(state, d_shared, d_local)
            r_try = np.asarray(residual(state_try), float)
            f_try = cost(r_try, c)
        else:
            f_try = float("nan")

        # Predicted reduction for the gain ratio: ½ δᵀ(λ D δ − g) over the full vector.
        dmax = max(float(np.max(np.abs(d_shared))) if shared_dim else 0.0,
                   float(np.max(np.abs(d_local))) if n_groups else 0.0)
        pred = 0.5 * (lam * (float(Da @ (d_shared ** 2))
                             + sum(float(Db @ (dl ** 2)) for Db, dl in zip(Dbs, d_local)))
                      - float(ga @ d_shared)
                      - sum(float(gb @ dl) for gb, dl in zip(gbs, d_local)))
        accepted = f_try < f
        flat = bool(np.isfinite(f_try)) and abs(f - f_try) <= f_tol
        lam, nu = _update_lambda(accepted, lam, nu, schedule=schedule, pred=pred,
                                 actual=f - f_try, lam_min=lam_min, lam_max=lam_max)
        if accepted:
            state, r_full, f = state_try, r_try, f_try
        if on_iter is not None:
            bn_now = np.linalg.norm(r_full.reshape(-1, block), axis=1)
            on_iter(it, max_iter,
                   float(np.sqrt((bn_now ** 2).mean())) if bn_now.size else float("nan"), f,
                   state)
        if flat:
            stop_reason = "function_tol"
            break
        if accepted:
            if dmax < tol:
                stop_reason = "step_tol"
                break
        elif lam >= lam_max:
            stop_reason = "lambda_max"
            break

    return _finish(state, r_full, f, it, lam, stop_reason, g_ratio, block)
