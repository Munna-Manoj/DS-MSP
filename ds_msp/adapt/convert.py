"""Fit another model to an existing camera without using images.

The converter samples pixels, unprojects them through the source, initializes the
target, and refines its parameters using analytic projection derivatives.

Several starting parameter vectors are tried: the linear seed, a deterministic
sweep of bounded shape parameters, and `n_restarts` random shape seeds. The
lowest-cost result found is retained. This reduces sensitivity to initialization
but does not guarantee a global optimum. The focal lengths and principal point
start from the linear seed; the restart sweep varies the shape parameters.

The source instance and target class must satisfy `CameraModel`. Inspect both fit
error and sample coverage before using the converted camera."""

from __future__ import annotations

from typing import List, Optional, Tuple, Type

import numpy as np
from scipy.optimize import least_squares

from ..core.contracts import CameraModel
from .evaluate import reprojection_report
from .sampling import incidence_deg, sample_image_grid, sample_incidence_rings

# Intrinsics are nailed by the linear seed; only these "shape" parameters are
# dispersed across restarts.
_INTRINSIC_NAMES = frozenset({"fx", "fy", "cx", "cy"})

#: A fit whose RMS exceeds this fraction of the image diagonal is not a fit.
SANE_FIT_FRACTION = 0.25


# Fractions of each finite bound span used for the deterministic shape sweep.
_SWEEP_FRACS = (0.2, 0.5, 0.8)


def _shape_seeds(target_cls: Type[CameraModel], base: np.ndarray,
                 n_restarts: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Linear seed + a deterministic shape sweep + ``n_restarts`` random dispersed seeds.

    The deterministic sweep moves *one* finitely-bounded shape parameter at a time to a few
    fractions of its range (others held at the linear seed). This broadens the search
    beyond the linear seed but does not guarantee reaching the global optimum. The random restarts are retained on top for
    joint (multi-parameter) basins; they keep the previous behaviour for ``n_restarts>0``.
    """
    seeds = [base.copy()]
    lb, ub = target_cls.param_bounds()
    shape_idx = [i for i, n in enumerate(target_cls.param_names)
                 if n not in _INTRINSIC_NAMES]
    if not shape_idx:
        return seeds
    # Deterministic per-parameter sweep across each finite bound range.
    for i in shape_idx:
        lo, hi = lb[i], ub[i]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        for frac in _SWEEP_FRACS:
            p = base.copy()
            p[i] = lo + frac * (hi - lo)
            seeds.append(np.clip(p, lb, ub))
    # Random dispersed restarts (joint perturbations), as before.
    for _ in range(max(0, n_restarts)):
        p = base.copy()
        for i in shape_idx:
            lo, hi = lb[i], ub[i]
            s = base[i]
            # Sample within a window around the seed, clipped to bounds. The
            # window is the smaller of half the (finite) bound span or a scale
            # tied to the seed magnitude, so tightly-bounded params (alpha, xi)
            # explore their whole range while large ones stay local.
            span = 0.5 * (hi - lo)
            w = min(span, max(abs(s), 1.0))
            p[i] = rng.uniform(max(lo, s - w), min(hi, s + w))
        seeds.append(np.clip(p, lb, ub))
    return seeds


def convert(source: CameraModel, target_cls: Type[CameraModel], *,
            width: int, height: int, n_samples: int = 500,
            max_fov_deg: Optional[float] = None,
            n_restarts: int = 4, seed: int = 0,
            verbose: bool = False, profile: str = "calibration",
            domain: Optional[str] = None, sampling: str = "pixel",
            region: Optional[str] = None, loss: Optional[str] = None,
            loss_floor_px: Optional[float] = None,
            weighting: Optional[str] = None) -> Tuple[CameraModel, dict]:
    """Fit ``target_cls`` parameters to reproduce ``source`` over the image.

    Parameters
    ----------
    source : CameraModel
        The calibrated source model.
    target_cls : type[CameraModel]
        The model class to convert into.
    width, height : int
        Image size used for sampling and reporting.
    n_samples : int
        Approximate number of grid samples used for the fit.
    max_fov_deg : float, optional
        Restrict the fitted FOV (full angle). Useful when the target is narrower
        than the source (e.g. converting a >180 deg fisheye into a pinhole-like
        model) so the fit is not dragged by unrepresentable rays.
    n_restarts : int
        Number of *random* dispersed shape-parameter restarts, in addition to the
        linear seed and the always-on deterministic shape sweep. ``0`` keeps just
        the linear seed plus the deterministic sweep (already multi-start and
        reproducible); higher values add random joint-perturbation restarts.
    seed : int
        RNG seed for the restart dispersion, so conversions are reproducible.
    profile : {"calibration", "fca"}
        Default settings for ``domain``/``region``/``loss``/``loss_floor_px`` (explicit
        arguments override them). ``"calibration"`` (default) fits the source lens map
        with robust weighting; it does not refit the original image observations: ``domain="lens", region="disk", loss="cauchy",
        loss_floor_px=0.5``. ``"fca"`` is the original Fisheye-Calib-Adapter behaviour (``"forward"``,
        ``"image"``, ``"linear"``): fit the source's ray map over the whole image.
    domain : str, optional
        `forward` keeps rays with z > 0. `lens` keeps valid source rays including
        directions beyond 90 degrees. If omitted, the selected profile supplies it:
        `lens` for `calibration`, `forward` for `fca`.
    region : str, optional
        `image` samples the whole image; `disk` keeps pixels within
        `max(width, height)/2` of the source principal point. The defaults are
        `disk` for `calibration` and `image` for `fca`. Neither choice establishes
        where the original calibration had observations.
    loss : str, optional
        `linear` minimizes squared residuals. `cauchy` down-weights larger errors,
        with a scale re-estimated three times from the median absolute deviation
        (MAD). Defaults: `cauchy` for `calibration`, `linear` for `fca`.
    loss_floor_px : float, optional
        Adds a floor to the robust scale: sqrt((1.4826 * MAD)^2 + floor^2).
        Defaults to 0.5 pixels for `calibration` and 0.0 for `fca`.
    weighting : str, optional
        ``"uniform"``: every pixel sample counts equally. ``"solid_angle"``: each pixel sample is
        weighted by the solid angle its pixel subtends under the source lens (computed from the
        source unprojection alone). Neither option reconstructs the observation distribution
        of the original calibration capture.
    sampling : {"pixel", "incidence"}
        ``"pixel"`` (default): uniform pixel grid. ``"incidence"``: rings uniform in incidence
        angle up to ``max_fov_deg/2`` (required), see
        `ds_msp.adapt.sampling.sample_incidence_rings`.

    Returns
    -------
    target : CameraModel
        Fitted target model.
    report : dict
        Sampled errors and coverage from `reprojection_report`, plus restart
        count and solver status. `converged` requires solver success, finite RMS,
        and RMS below 25% of the image diagonal. This sanity check is not an
        application accuracy limit; inspect the actual error and retained samples.
    """
    presets = {"calibration": ("lens", "disk", "cauchy", 0.5, "uniform"),
               "fca": ("forward", "image", "linear", 0.0, "uniform")}
    if profile not in presets:
        raise ValueError(f"profile must be one of {sorted(presets)}, got {profile!r}")
    d0, r0, l0, f0, w0 = presets[profile]
    weighting = w0 if weighting is None else weighting
    if weighting not in ("uniform", "solid_angle"):
        raise ValueError(f"weighting must be 'uniform' or 'solid_angle', got {weighting!r}")
    domain = d0 if domain is None else domain
    region = r0 if region is None else region
    loss = l0 if loss is None else loss
    loss_floor_px = f0 if loss_floor_px is None else float(loss_floor_px)

    # 1. sample -> source bearing rays. "forward" keeps z>0 only (FCA); "lens" keeps the full
    #    source domain, incl. rays beyond 90 deg incidence (FOV > 180 deg).
    if domain not in ("forward", "lens"):
        raise ValueError(f"domain must be 'forward' or 'lens', got {domain!r}")
    if sampling == "incidence":
        if max_fov_deg is None:
            raise ValueError("sampling='incidence' needs max_fov_deg (e.g. coverage_fov_deg(...))")
        rays, pixels = sample_incidence_rings(source, width, height, max_fov_deg / 2.0, n_samples)
        keep = np.ones(len(rays), bool)
    elif sampling == "pixel":
        pixels = sample_image_grid(width, height, n_samples)
        rays, valid = source.unproject(pixels)
        keep = np.asarray(valid, bool) & np.all(np.isfinite(rays), axis=1)
    else:
        raise ValueError(f"sampling must be 'pixel' or 'incidence', got {sampling!r}")
    if domain == "forward" or getattr(target_cls, "perspective", False):
        keep &= rays[:, 2] > 1e-6                   # a pinhole target has no image here
    if max_fov_deg is not None:
        keep &= incidence_deg(rays) <= (max_fov_deg / 2.0)
    if region == "disk":
        cx, cy = float(source.K[0, 2]), float(source.K[1, 2])
        keep &= np.hypot(pixels[:, 0] - cx, pixels[:, 1] - cy) <= max(width, height) / 2.0
    elif region != "image":
        raise ValueError(f"region must be 'image' or 'disk', got {region!r}")
    if loss not in ("linear", "cauchy"):
        raise ValueError(f"loss must be 'linear' or 'cauchy', got {loss!r}")
    rays, pixels = rays[keep], pixels[keep]
    if weighting == "solid_angle":
        # solid angle of a one-pixel cell at each sample, from the source unprojection
        def _unit(u):
            r_, _ = source.unproject(u)
            return r_ / np.linalg.norm(r_, axis=1, keepdims=True)
        r0_ = _unit(pixels)
        rx_ = _unit(pixels + [1.0, 0.0]) - r0_
        ry_ = _unit(pixels + [0.0, 1.0]) - r0_
        w = np.linalg.norm(np.cross(rx_, ry_), axis=1)
        ok_w = np.isfinite(w) & (w > 0)
        w = np.where(ok_w, w, np.nan)
        w = w / np.nanmean(w)
        w = np.where(np.isfinite(w), w, 0.0)
    else:
        w = np.ones(len(rays))
    sqrt_w = np.sqrt(w)[:, None]
    if len(rays) < len(target_cls.param_names):
        raise ValueError(
            f"Too few forward correspondences ({len(rays)}) to fit "
            f"{target_cls.name}; increase n_samples or max_fov_deg."
        )

    # 2. linear seed: inherit intrinsics from the source, SVD-seed distortion
    target = target_cls.from_params(np.zeros(len(target_cls.param_names)))
    target.initialize_from_correspondences(source.K, rays, pixels)
    lb, ub = target_cls.param_bounds()
    base = np.clip(target.params, lb, ub)

    # 3. nonlinear refine, NaN-safe so out-of-domain rays never poison the solve.
    def residual(p):
        """``scipy.optimize.least_squares`` residual vector for ``p``: flattened pixel
        error ``(target.project(rays) - pixels).ravel()``, shape ``(2*len(rays),)``. Rays
        that fall outside ``target``'s projectable domain produce a non-finite pixel,
        replaced with a large constant (``1e6``) so the solver is pushed away from
        out-of-domain parameter regions instead of being poisoned by NaN."""
        uv, _ = target_cls.from_params(p).project(rays)
        r = (uv - pixels) * sqrt_w
        return np.where(np.isfinite(r), r, 1e6).ravel()

    def jac(p):
        """Analytic Jacobian of `residual` w.r.t. ``p``, shape
        ``(2*len(rays), len(p))``, from ``target_cls.project_jacobian``. Non-finite
        entries (same out-of-domain rays as `residual`) are zeroed rather than left
        as NaN, so they contribute no gradient instead of poisoning the normal equations."""
        _, _, j_param, _ = target_cls.from_params(p).project_jacobian(rays)
        j = (j_param * sqrt_w[:, :, None]).reshape(-1, p.size)
        return np.where(np.isfinite(j), j, 0.0)

    # 3b. multi-start: refine from the linear seed plus dispersed shape seeds,
    #     keep the lowest-cost fit (the global optimum in practice).
    rng = np.random.default_rng(seed)
    best_x: np.ndarray = base
    best_cost = np.inf
    best_success = False
    for x0 in _shape_seeds(target_cls, base, n_restarts, rng):
        res = least_squares(residual, x0, jac=jac, bounds=(lb, ub),
                            method="trf", x_scale="jac",
                            verbose=2 if verbose else 0)
        if res.cost < best_cost:
            best_cost, best_x, best_success = res.cost, res.x, res.success
    if loss == "cauchy":
        # 3c. robust refinement from the L2 optimum (IRLS-style scale re-estimation).
        for _ in range(3):
            e = np.linalg.norm(residual(best_x).reshape(-1, 2), axis=1) / np.maximum(sqrt_w[:, 0], 1e-12)
            e = e[w > 0]
            mad = 1.4826 * float(np.median(np.abs(e - np.median(e))))
            f_scale = max(float(np.hypot(mad, loss_floor_px)), 1e-3)
            res = least_squares(residual, best_x, jac=jac, bounds=(lb, ub), method="trf",
                                x_scale="jac", loss="cauchy", f_scale=f_scale)
            best_x, best_success = res.x, res.success
    target = target_cls.from_params(best_x)

    # 4. evaluate over the (possibly FOV-restricted) image region
    report = reprojection_report(source, target, width, height,
                                 max_fov_deg=max_fov_deg, gt_params=None, domain=domain,
                                 region=region)

    # `res.success` is scipy's optimizer-termination flag (did the solve satisfy its
    # convergence tolerance), not a fit-quality judgment -- it is True even when the target
    # model cannot represent the source's FOV at all (e.g. a >180 deg fisheye into RadTan
    # with no max_fov_deg), which can converge to a "successful" termination at an rms of
    # anywhere from thousands to quintillions of pixels. Gate `converged` on a physically
    # sane result too: an rms above a large fraction of the image diagonal cannot be a real
    # fit by construction, regardless of what the optimizer reports.
    diag = float(np.hypot(width, height))
    rms = report["rms_px"]
    sane_fit = np.isfinite(rms) and rms < SANE_FIT_FRACTION * diag
    report["converged"] = bool(best_success) and sane_fit
    if best_success and not sane_fit:
        report["convergence_warning"] = (
            f"optimizer reported success but rms_px={rms:.3g} is not a physically "
            f"plausible fit (>{SANE_FIT_FRACTION * diag:.0f}px, 25% of the {diag:.0f}px image diagonal) "
            f"-- {target_cls.name} likely cannot represent {source.name}'s FOV over this "
            f"image region. Set max_fov_deg to restrict the fit to a representable range."
        )
    report["n_restarts"] = int(n_restarts)
    report["profile"] = profile
    report["weighting"] = weighting
    report["domain"] = domain
    report["sampling"] = sampling
    report["region"] = region
    report["loss"] = loss
    report["loss_floor_px"] = float(loss_floor_px)
    report["n_fit"] = int(len(rays))
    report["n_fit_beyond_90deg"] = int((rays[:, 2] <= 0).sum())
    report["source_model"] = source.name
    report["target_model"] = target_cls.name
    return target, report
