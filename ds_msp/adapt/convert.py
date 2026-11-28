"""
Camera model conversion ("adapter").

Converts an already-calibrated source model to a target model **without images or
recalibration**: sample pixels -> unproject with the source -> seed the target ->
refine with Levenberg-Marquardt using each model's **analytic** param Jacobian
(no autodiff). Mirrors the fisheye-calib-adapter pipeline in pure Python.

Global optimum, any scenario
----------------------------
A single linear seed plus one local refine can stall in a poor basin when the
target's shape parameters are far from their seed (e.g. a strong-``xi`` Double
Sphere, or a Kannala-Brandt whose higher coefficients matter). To find the *global* optimum
regardless of the source, the refine runs as a **multi-start**: the linear seed,
a **deterministic sweep** that walks each finitely-bounded shape parameter across
its range, and ``n_restarts`` additional random dispersed seeds — keeping the
lowest-cost fit. The deterministic sweep makes the result reproducible and removes
the random-restart lottery that previously let some targets settle in a wrong
basin and fail even to self-convert. Only the *shape* parameters are seeded; the
intrinsics (fx, fy, cx, cy) start from their closed-form linear seed.

Decoupled by dependency injection: ``convert`` takes the source instance and the
target *class*, so this module imports no concrete model — only the contract and
SciPy. Works with any model satisfying ``CameraModel``.
"""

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

#: Models that divide by depth (pinhole / perspective): a ray at or beyond 90 deg off the
#: optical axis has no image in them.
PERSPECTIVE_MODELS = frozenset({"radtan"})
#: A fit whose RMS exceeds this fraction of the image diagonal is not a fit.
SANE_FIT_FRACTION = 0.25


# Fractions of each finite bound span used for the deterministic shape sweep.
_SWEEP_FRACS = (0.2, 0.5, 0.8)


def _shape_seeds(target_cls: Type[CameraModel], base: np.ndarray,
                 n_restarts: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Linear seed + a deterministic shape sweep + ``n_restarts`` random dispersed seeds.

    The deterministic sweep moves *one* finitely-bounded shape parameter at a time to a few
    fractions of its range (others held at the linear seed). This guarantees a shape optimum
    that sits *far* from the linear seed is reached without relying on the luck of the random
    restarts — e.g. a strong-``xi`` Double Sphere far from its neutral seed would otherwise
    self-convert into a wrong basin. The random restarts are retained on top for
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
        arguments override them). ``"calibration"`` (default) aims at the model a direct
        calibration of ``target_cls`` would give from the same images, using only the source
        lens and the resolution: ``domain="lens", region="disk", loss="cauchy",
        loss_floor_px=0.5``. ``"fca"`` is the original Fisheye-Calib-Adapter behaviour (``"forward"``,
        ``"image"``, ``"linear"``): fit the source's ray map over the whole image.
    domain : {"forward", "lens"}
        ``"forward"`` (default, Fisheye-Calib-Adapter behaviour) keeps only rays with z>0, i.e.
        drops everything beyond 90 deg incidence. ``"lens"`` keeps every ray the source
        unprojects, so a >180 deg lens is fitted over its whole image. Use ``"lens"`` together
        with ``max_fov_deg`` (e.g. from :func:`~ds_msp.adapt.sampling.coverage_fov_deg`) so the
        fit stays where the source calibration had data: a source model extrapolated past its
        data pulls the target away from the real lens.
    region : {"image", "disk"}
        ``"image"`` (default) fits the whole image. ``"disk"`` fits only pixels within
        ``max(width, height)/2`` of the source principal point. A calibration board reaches the
        left/right (or top/bottom) image edges but almost never the image corners, so the
        source model is extrapolated there; fitting it pulls the target away from the real lens.
        Uses only the resolution and the source principal point.
    loss : {"linear", "cauchy"}
        ``"linear"`` (default) is plain least squares. ``"cauchy"`` refines the least-squares
        optimum with a Cauchy loss whose scale is ``1.4826 * MAD`` of the point errors
        (re-estimated 3 times), the same robust kernel ``ds_msp.calib`` calibrates with, so
        regions the target cannot represent are down-weighted as a direct calibration would.
        ``loss_floor_px`` adds a corner-noise floor to that scale,
        ``sqrt((1.4826*MAD)^2 + loss_floor_px^2)``: a conversion has no measurement noise, so
        without a floor the scale collapses where the target fits well and the loss turns
        needlessly aggressive. Recommended for a conversion that should match a direct calibration of the target:
        ``domain="lens", region="disk", loss="cauchy"``.
    weighting : {"uniform", "solid_angle"}
        ``"uniform"``: every pixel sample counts equally. ``"solid_angle"``: each pixel sample is
        weighted by the solid angle its pixel subtends under the source lens (computed from the
        source unprojection alone). Calibration targets are spread roughly evenly over viewing
        directions, so on a fisheye they are denser per pixel near the centre; a direct
        calibration therefore weights the centre more than a uniform pixel grid does.
    sampling : {"pixel", "incidence"}
        ``"pixel"`` (default): uniform pixel grid. ``"incidence"``: rings uniform in incidence
        angle up to ``max_fov_deg/2`` (required), see
        :func:`~ds_msp.adapt.sampling.sample_incidence_rings`.

    Returns
    -------
    (target, report) : the fitted model and a quality report (see
    ``reprojection_report``). ``report["n_restarts"]`` records the restart count.
    ``report["converged"]`` is the optimizer's termination flag **and** a sanity check that
    ``rms_px`` is a physically plausible fraction of the image diagonal -- an optimizer
    "success" at a diverged, unrepresentable-FOV rms is reported as ``converged=False``
    with ``report["convergence_warning"]`` explaining why (see the ``max_fov_deg`` param).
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
    if domain == "forward" or getattr(target_cls, "name", "") in PERSPECTIVE_MODELS:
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
        """Analytic Jacobian of :func:`residual` w.r.t. ``p``, shape
        ``(2*len(rays), len(p))``, from ``target_cls.project_jacobian``. Non-finite
        entries (same out-of-domain rays as :func:`residual`) are zeroed rather than left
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
