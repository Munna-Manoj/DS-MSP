"""Drive the rig calibration on a real MC-Calib dataset, MC-Calib style.

This is the orchestration MC-Calib's ``apps/calibrate`` performs, in DS-MSP terms:
choose a model per camera (the ``camera_models`` config field), optionally optimize
extrinsics-only or intrinsics+extrinsics (``fix_intrinsic``), then write the result in
MC-Calib's exact OpenCV-YAML format. Used by ``scripts/calibrate_rig.py`` and the
cross-dataset validation.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.optimize import CONVERGED, NUMERICAL_FAILURE
from ..io.mccalib import (
    Scenario,
    save_detection_images,
    save_mccalib_results,
    save_reprojection_images,
)
from ..models.registry import FISHEYE_MODELS, PINHOLE_MODELS
from . import bundle, diagnostics
from .accuracy import AccuracyProfile, accuracy_metrics
from .calibrate import (
    _gated_pnp,
    calibrate_rig,
    make_bundle_front_end,
    paraxial_focal,
    resolve_structure_mode,
)
from .params import FixIntrinsics, held_or_bool, is_collection
from .types import RigState

if TYPE_CHECKING:
    from .engine.context import RunContext, SolveOptions


#: 2-DoF 99% chi-squared radius in sigmas: the same inlier band the GNC-TLS solve uses.
TLS_BAND_SIGMAS = bundle.TLS_BAND_SIGMAS
#: Lowest share of a camera's corners the estimate may leave unexplained before the coverage
#: gate acts. On the real-data benchmark the worst camera of 140 model trials is at 0.868 (a
#: wide lens fitted with RadTan), and of the injected faults that changed the data used, at most
#: 0.503. These are few lenses, so it only warns by default, also under the production profile,
#: until it has been checked across fields of view.
DEFAULT_MIN_CAMERA_COVERAGE = 0.75


def random_model_assignment(cam_ids: List[int], *, kind: str = "pinhole",
                            seed: int = 0, allowed=None) -> Dict[int, str]:
    """Assign each camera a random *valid* model name.

    ``kind="pinhole"`` draws from {radtan, ucm, eucm, ds} (KB excluded — it is
    fisheye-only); ``kind="fisheye"`` from {kb, ucm, eucm, ds} (RadTan excluded — it
    cannot represent a fisheye). The sphere models handle both. Pass ``allowed``
    to restrict the pool.
    """
    pool = list(allowed) if allowed is not None else list(
        PINHOLE_MODELS if kind == "pinhole" else FISHEYE_MODELS)
    rng = np.random.default_rng(seed)
    return {c: str(rng.choice(pool)) for c in sorted(cam_ids)}


def make_fixed_intrinsic_front_end(cameras: Dict[int, object]):
    """Use given per-camera intrinsics and estimate object poses with robust gated PnP.

    This front-end never recalibrates the supplied lens models. Subsequent bundle
    adjustment may hold or refine them according to the caller's ``fix_intrinsics``.
    """
    def front_end(obj, obs_by_cam, img_size):
        """Seed per-frame object poses by robust PnP; intrinsics are the fixed ``cameras``.

        Matches the ``front_end(obj, obs_by_cam, img_size) -> {cam_id: CameraModel}``
        signature :func:`~ds_msp.rig.calibrate.calibrate_rig` expects. ``obj`` may be a single
        :class:`Object3D` or a ``{object_id: Object3D}`` map (multi-object rig) — each pose is
        resected against the object *its* observation saw.
        """
        objs = obj if isinstance(obj, dict) else {obj.object_id: obj}
        for cam_id, obs in obs_by_cam.items():
            model = cameras[cam_id]
            for o in obs:
                o.T_c_o = _gated_pnp(model, objs[o.object_id].pts_3d[o.point_rows], o.pts_2d)
        return {c: cameras[c] for c in obs_by_cam}
    return front_end


def make_initialized_front_end(cameras: Dict[int, object], model_spec, *, init_K=None):
    """Use complete supplied lenses; calibrate only cameras missing from the file.

    Supplying a lens is initialization, not a constraint on subsequent bundle
    adjustment. The caller still controls that with ``fix_intrinsics``. Keeping
    the two subsets separate also prevents a focal-consensus reset from replacing
    an independently calibrated lens in a heterogeneous rig.
    """
    supplied = make_fixed_intrinsic_front_end(cameras)
    estimated = make_bundle_front_end(model_spec, init_K=init_K)

    def front_end(obj, obs_by_cam, img_size):
        known = {c: obs for c, obs in obs_by_cam.items() if c in cameras}
        missing = {c: obs for c, obs in obs_by_cam.items() if c not in cameras}
        result = supplied(obj, known, img_size) if known else {}
        report = {c: {"source": "supplied"} for c in known}
        if missing:
            result.update(estimated(obj, missing, img_size))
            report.update(getattr(estimated, "report", {}))
        front_end.report = report
        return result

    return front_end


#: Decision record written instead of the calibration outputs when a refusing gate fires.
REFUSED_FILE = "calibration_refused.json"


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


def _strict_json(x):
    """Recursively replace non-finite floats with ``None`` (strict JSON; an unbounded value is
    recorded as unknown, never as a number)."""
    if isinstance(x, dict):
        return {k: _strict_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_strict_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


class CalibrationRefused(RuntimeError):
    """A gate configured to ``refuse`` fired. Raised only after the acceptance file (and, from
    the CLI, the report) were written, so the reason and the fix are on disk. ``result`` is the
    full :func:`calibrate_scenario` return value; ``reasons`` the refusal messages."""

    def __init__(self, reasons: List[str], result: Dict):
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)
        self.result = result


def _collect(refusals: List[str], gate, *args) -> None:
    """Run a gate function; record a refusal (``RuntimeError``) instead of raising it."""
    try:
        gate(*args)
    except RuntimeError as e:
        refusals.append(str(e))


def _shared_intrinsic_groups(cameras: Optional[Dict[int, object]]) -> List[List[int]]:
    """Cameras whose supplied lenses are numerically identical (copied from one unit)."""
    groups: Dict[tuple, List[int]] = {}
    for c, m in sorted((cameras or {}).items()):
        try:
            key = (type(m).__name__, tuple(np.round(np.asarray(m.params, float), 9)))
        except (AttributeError, TypeError, ValueError):
            continue
        groups.setdefault(key, []).append(int(c))
    return [g for g in groups.values() if len(g) > 1]


def calibrate_scenario(scn: Scenario, model_spec, *, fix_intrinsics: FixIntrinsics = False,
                       init_cameras: Optional[Dict[int, object]] = None,
                       init_K: Optional[Dict[int, object]] = None,
                       save_dir: Optional[str] = None,
                       camera_params_file_name: str = "",
                       image_root: Optional[str] = None,
                       cam_prefix: str = "Cam_", he_approach: int = 0,
                       refine_structure: bool = False,
                       structure_prior_sigma: Optional[float] = None,
                       structure_mode: Optional[str] = None,
                       noise_bound: Optional[float] = None,
                       verbose: bool = False, on_iter=None,
                       objects: Optional[list] = None,
                       reproj_gate_px: Optional[float] = None,
                       bridge_graph: str = "legacy",
                       report_covariance: bool = False,
                       audit_gate: str = "warn", accuracy_gate: str = "off",
                       certify: bool = False,
                       accuracy_profile: Optional[AccuracyProfile] = None,
                       uncertainty_gate: str = "warn", convergence_gate: str = "warn",
                       coverage_gate: str = "warn",
                       min_camera_coverage: float = DEFAULT_MIN_CAMERA_COVERAGE,
                       max_rotation_sigma_deg: Optional[float] = None,
                       max_centre_sigma: Optional[float] = None,
                       config_warnings: Optional[List[str]] = None,
                       excluded_views: Optional[List[str]] = None,
                       profile: str = "default",
                       lens_gate: str = "warn", crossval_gate: str = "off",
                       max_lens_sigma_px: Optional[float] = None,
                       write_lensinfo: bool = True,
                       validate_with: Optional[Scenario] = None,
                       lens_consistency_check: bool = True,
                       pass_px: float = 1.0, warn_px: float = 3.0,
                       stages: Optional[Sequence] = None,
                       solve_stages: Optional[Sequence] = None) -> Dict:
    """Calibrate one loaded :class:`Scenario` and (optionally) write MC-Calib output.

    ``model_spec`` is a single model or a ``{cam_id: model}`` map (names or classes).
    ``fix_intrinsics=True`` requires ``init_cameras`` for every observed camera and
    optimizes extrinsics only. A collection of camera ids holds only those cameras' lenses
    (each needs an ``init_cameras`` entry; the returned lens is that object's values,
    unchanged) and estimates every other camera jointly; naming every observed camera is the
    same as ``True`` and naming none the same as ``False``. Otherwise a partial
    ``init_cameras`` map uses the supplied
    full lens models and calibrates missing cameras from scratch. ``init_K`` (``{cam_id: 3x3}``) seeds the
    refining front-end's focal / principal point from a known intrinsics file (MC-Calib's
    ``cam_params_path`` initialization) — essential for a real strong-fisheye / mixed-resolution
    rig. When ``image_root`` is given, MC-Calib-style reprojection overlay images are written
    too. ``verbose=True`` prints per-stage progress (front-end, groups, each BA pass) as it
    runs instead of staying silent until the final result. ``on_iter(it, max_iter, rms, cost,
    rig_snapshot)`` fires once per solver iteration across every stage, with a real
    ``RigState`` snapshot of the mid-solve geometry — the hook a live progress display (or a
    3D terminal animator) drives from. ``report_covariance=True`` attaches a ``"covariance"`` key
    (:func:`ds_msp.rig.bundle.parameter_covariance`) to the returned dict with per-camera
    extrinsic/intrinsic parameter uncertainty from the frame-clustered sandwich estimator.

    ``audit_gate`` controls the observability audit (:func:`ds_msp.rig.audit.audit_rig`):
    ``"warn"`` (default) runs it and attaches an ``"audit"`` key — default-on because its
    entire value is catching a silently under-constrained capture the user did not suspect,
    and its cost is one eigendecomposition, well under a single BA iteration; ``"refuse"``
    additionally raises :class:`RuntimeError` when a structural weak direction is found (for
    CI/production pipelines, like ``reproj_gate_px``); ``"off"`` skips it.

    ``certify=True`` attaches a ``"certificate"`` key
    (:func:`ds_msp.rig.certify.certify_rotations`): the a-posteriori global-optimality
    certificate of the extrinsic-rotation backbone against the per-view PnP measurement
    graph — opt-in like ``report_covariance``.
    ``accuracy_gate="refuse"`` requires a profile with limits and independent truth;
    incomplete or failing comparisons refuse export. Both refusal gates run before saving.
    ``structure_mode`` (``rigid`` default | ``bend`` | ``free`` | ``off``) selects target
    refinement (see :func:`~ds_msp.rig.calibrate.calibrate_rig`); it acts on multi-board
    targets, and ``bend`` also on a single board; legacy
    ``refine_structure=True`` means ``free``. ``structure_prior_sigma`` specifies free-mode
    target geometry uncertainty in scene length units, fixed across refinement rounds.
    ``uncertainty_gate`` (``warn`` default | ``refuse`` | ``off``) evaluates the
    frame-clustered sandwich covariance of the solved rig (:func:`bundle.shared_covariance`,
    frame and board poses marginalised) and propagates it to every camera pair's 1-sigma
    relative rotation (deg) and camera-centre (scene units). The result is attached as
    ``"uncertainty"`` and recorded in the acceptance file; ``refuse`` blocks export when any
    pair exceeds ``max_rotation_sigma_deg`` / ``max_centre_sigma``. Observations hard-dropped
    by ``reproj_gate_px`` are recorded there too, one ledger entry each.

    Solver termination (:func:`solver_acceptance`) is recorded as ``"solver"`` in the acceptance
    file. A ``NUMERICAL_FAILURE`` in any BA stage always raises :class:`RuntimeError`, because a
    non-finite cost has no meaning. ``convergence_gate`` (``warn`` default | ``refuse`` |
    ``off``) judges the final stage, the one that produced the returned estimate: ``warn``
    raises a ``RuntimeWarning`` when it did not converge, ``refuse`` blocks export. Front-end
    fallbacks and unlinked hand-eye groups always warn.

    ``coverage_gate`` (``warn`` default | ``refuse`` | ``off``) judges each camera's share of
    observed corners that project validly within the GNC-TLS inlier band
    (:func:`bundle.camera_coverage`), against ``min_camera_coverage``. Solver status and RMS
    cannot show a camera or frames lost to the robust solve; this can. Recorded as
    ``"coverage"`` in the acceptance file.

    ``lens_gate`` (``warn`` default | ``refuse`` | ``off``) judges each camera's lens
    (:func:`ds_msp.rig.lens_check.lens_uncertainty`): the widened median pixel sigma of its
    projection against ``max_lens_sigma_px`` (default ``noise_bound``, else 1 px), and lens
    parameters left at an optimizer bound. ``crossval_gate`` (same values, ``off`` by default and
    under ``profile: production``) re-solves the rig on
    two halves of alternate contiguous frame blocks (capture order) and compares each camera's two lenses
    (:func:`ds_msp.rig.lens_check.crossval_lens`) against the same limit; it costs about one
    extra joint BA. Both are skipped when every lens is held (with some held, they judge the
    estimated lenses only), and recorded as ``"lens"`` and
    ``"crossval"``. The observability audit's findings are recorded as ``"observability"`` and,
    under ``audit_gate: warn``, raised as a ``RuntimeWarning``.
    Every check ends in one decision (:func:`ds_msp.rig.decision.decide`), recorded as
    ``"decision"`` in the result and the acceptance file: ``PROCEED``, ``PROCEED_WITH_CAUTION``
    or ``DO_NOT_USE``, with reasons naming the cameras/links and the capture that fixes each.
    A gate set to ``refuse`` that fires makes the decision ``DO_NOT_USE``; the calibration
    outputs are then not written, only ``calibration_refused.json``, and
    :class:`CalibrationRefused` (a ``RuntimeError``) is raised. A ``save_dir`` that already holds
    a result raises :class:`ds_msp.io.results_ledger.ResultExists` before any work: a result is
    never replaced.

    With any lens held and ``lens_consistency_check`` (default), the rig is re-solved once
    with every lens free and each camera's pose shift is compared with its 1-sigma
    (:func:`ds_msp.rig.validate.lens_consistency`). ``validate_with`` (a second capture of the
    same rig) is solved with this solution's lenses held fixed and compared camera by camera
    (:func:`ds_msp.rig.validate.compare_sessions`).

    Returns ``{rig, models, paths, metrics, decision}`` (``+ "covariance"``/``"audit"``/
    ``"certificate"``/``"uncertainty"``/``"lens"``/``"crossval"``/``"validation"`` when enabled).
    ``stages`` replaces the list of stages run (default
    :func:`ds_msp.rig.engine.default.default_scenario_stages`: front-end choice, the solve,
    the checks, then acceptance, decision and output). The solve stage calls
    :func:`~ds_msp.rig.calibrate.calibrate_rig`; ``solve_stages`` replaces the list that call runs
    (default :func:`ds_msp.rig.engine.default.default_solve_stages`). See
    ``docs/process/playbooks/replace-a-rig-stage.md``. The second-capture solve of
    ``validate_with`` runs the default stages.
    """
    from .engine.context import RunContext
    from .engine.default import default_scenario_stages
    from .engine.stage import run_stages

    opts = _scenario_options(
        scn, fix_intrinsics=fix_intrinsics, init_cameras=init_cameras, save_dir=save_dir,
        camera_params_file_name=camera_params_file_name, image_root=image_root,
        cam_prefix=cam_prefix, he_approach=he_approach, refine_structure=refine_structure,
        structure_prior_sigma=structure_prior_sigma, structure_mode=structure_mode,
        noise_bound=noise_bound, verbose=verbose, reproj_gate_px=reproj_gate_px,
        bridge_graph=bridge_graph, report_covariance=report_covariance, audit_gate=audit_gate,
        accuracy_gate=accuracy_gate, certify=certify, accuracy_profile=accuracy_profile,
        uncertainty_gate=uncertainty_gate, convergence_gate=convergence_gate,
        coverage_gate=coverage_gate, min_camera_coverage=min_camera_coverage,
        max_rotation_sigma_deg=max_rotation_sigma_deg, max_centre_sigma=max_centre_sigma,
        profile=profile, lens_gate=lens_gate, crossval_gate=crossval_gate,
        max_lens_sigma_px=max_lens_sigma_px, write_lensinfo=write_lensinfo,
        lens_consistency_check=lens_consistency_check, pass_px=pass_px, warn_px=warn_px)
    ctx = RunContext(opts=opts, obs=scn.object_obs, img_size=scn.img_size,
                     objects=objects if objects is not None else [scn.object],
                     on_iter=on_iter, scenario=scn, model_spec=model_spec,
                     init_cameras=init_cameras, init_K=init_K, objects_arg=objects,
                     accuracy_profile=accuracy_profile, validate_with=validate_with,
                     config_warnings=config_warnings, excluded_views=excluded_views,
                     solve_stages=solve_stages)
    run_stages(default_scenario_stages(opts) if stages is None else stages, ctx)
    return ctx.records


def _scenario_options(scn: Scenario, *, fix_intrinsics: FixIntrinsics, init_cameras, save_dir,
                      camera_params_file_name, image_root, cam_prefix, he_approach,
                      refine_structure, structure_prior_sigma, structure_mode, noise_bound,
                      verbose, reproj_gate_px, bridge_graph, report_covariance, audit_gate,
                      accuracy_gate, certify, accuracy_profile, uncertainty_gate,
                      convergence_gate, coverage_gate, min_camera_coverage,
                      max_rotation_sigma_deg, max_centre_sigma, profile, lens_gate,
                      crossval_gate, max_lens_sigma_px, write_lensinfo, lens_consistency_check,
                      pass_px, warn_px) -> "SolveOptions":
    """Check :func:`calibrate_scenario`'s arguments before any work and return the run's
    options, with ``structure_mode`` resolved and ``fix_intrinsics`` reduced to ``True``,
    ``False`` or the partial held set."""
    from ..io.results_ledger import check_free
    from .engine.context import SolveOptions
    check_free(save_dir, "rig")
    if bridge_graph not in ("legacy", "strict"):
        raise ValueError("bridge_graph must be legacy or strict")
    for name, gate in (("lens_gate", lens_gate), ("crossval_gate", crossval_gate)):
        if gate not in ("off", "warn", "refuse"):
            raise ValueError(f"{name} must be 'off', 'warn' or 'refuse', got {gate!r}")
    if max_lens_sigma_px is not None and not (np.isfinite(max_lens_sigma_px)
                                              and max_lens_sigma_px > 0):
        raise ValueError("max_lens_sigma_px must be positive")
    if uncertainty_gate not in ("off", "warn", "refuse"):
        raise ValueError(f"uncertainty_gate must be 'off', 'warn' or 'refuse', got {uncertainty_gate!r}")
    if uncertainty_gate == "refuse" and (max_rotation_sigma_deg is None or max_centre_sigma is None):
        raise ValueError("uncertainty_gate='refuse' needs max_rotation_sigma_deg and max_centre_sigma")
    if audit_gate not in ("off", "warn", "refuse"):
        raise ValueError(f"audit_gate must be 'off', 'warn' or 'refuse', got {audit_gate!r}")
    if accuracy_gate not in ("off", "refuse"):
        raise ValueError("accuracy_gate must be off or refuse")
    if convergence_gate not in ("off", "warn", "refuse"):
        raise ValueError(f"convergence_gate must be 'off', 'warn' or 'refuse', got {convergence_gate!r}")
    if coverage_gate not in ("off", "warn", "refuse"):
        raise ValueError(f"coverage_gate must be 'off', 'warn' or 'refuse', got {coverage_gate!r}")
    if not 0.0 <= min_camera_coverage <= 1.0:
        raise ValueError("min_camera_coverage must be between 0 and 1")
    if structure_prior_sigma is not None and (
            not np.isfinite(structure_prior_sigma) or structure_prior_sigma <= 0):
        raise ValueError("structure_prior_sigma must be positive in target length units")
    structure_mode = resolve_structure_mode(structure_mode, refine_structure)
    if accuracy_gate == "refuse" and accuracy_profile is None:
        raise ValueError("accuracy_gate='refuse' requires an accuracy profile and independent truth")
    observed = {o.cam_id for o in scn.object_obs}
    held: frozenset = frozenset()
    if is_collection(fix_intrinsics):
        named = sorted({int(c) for c in fix_intrinsics})  # type: ignore[union-attr]
        unsupplied = [c for c in named if c not in (init_cameras or {})]
        if unsupplied:
            raise ValueError("fix_intrinsics holds cameras without a supplied lens "
                             f"(init_cameras); missing: {unsupplied}")
        held = frozenset(named) & observed
        # all held is the bool path, byte for byte; none held likewise
        fix_intrinsics = held_or_bool(held, observed) if observed else False
    elif fix_intrinsics:
        fix_intrinsics = True
    if fix_intrinsics is True:
        missing = sorted(observed - set(init_cameras or {}))
        if init_cameras is None or missing:
            raise ValueError("fix_intrinsics=True needs init_cameras (initial intrinsics) "
                             f"for every observed camera; missing: {missing}")
        held = frozenset(observed)
    return SolveOptions(
        fix_intrinsics=fix_intrinsics, held=held, verbose=verbose, he_approach=he_approach,
        structure_mode=structure_mode, structure_prior_sigma=structure_prior_sigma,
        noise_bound=noise_bound, reproj_gate_px=reproj_gate_px, bridge_graph=bridge_graph,
        report_covariance=report_covariance, audit_gate=audit_gate, accuracy_gate=accuracy_gate,
        certify=certify, uncertainty_gate=uncertainty_gate, convergence_gate=convergence_gate,
        coverage_gate=coverage_gate, min_camera_coverage=min_camera_coverage,
        max_rotation_sigma_deg=max_rotation_sigma_deg, max_centre_sigma=max_centre_sigma,
        profile=profile, lens_gate=lens_gate, crossval_gate=crossval_gate,
        max_lens_sigma_px=max_lens_sigma_px, lens_consistency_check=lens_consistency_check,
        pass_px=pass_px, warn_px=warn_px, save_dir=save_dir,
        camera_params_file_name=camera_params_file_name, image_root=image_root,
        cam_prefix=cam_prefix, write_lensinfo=write_lensinfo)


# -- scenario steps --------------------------------------------------------------------------
# Each step reads and updates one RunContext (ds_msp.rig.engine.context); the default stage
# list (ds_msp.rig.engine.default) runs them in the order below.

#: Where the audit and uncertainty warnings point: the caller of `calibrate_scenario`.
_SCENARIO_CALLER = {("ds_msp.rig.pipeline", "calibrate_scenario"): 1}


def _step_choose_front_end(ctx: "RunContext") -> None:
    """Pick the per-camera lens front end from the held set and the supplied lenses."""
    opts = ctx.opts
    init_cameras = ctx.init_cameras
    if opts.fix_intrinsics is True:
        assert init_cameras is not None
        front_end = make_fixed_intrinsic_front_end(init_cameras)
    elif opts.held:
        # Held cameras get PnP from their supplied lens only; the rest start from a supplied
        # lens when one is given and are calibrated from scratch otherwise.
        assert init_cameras is not None
        front_end = make_initialized_front_end(init_cameras, ctx.model_spec, init_K=ctx.init_K)
    elif init_cameras:
        # Start from the provided per-camera models (MC-Calib's cam_params_path init): the
        # front-end uses them directly instead of a from-scratch re-fit — essential for a
        # wide-FOV fisheye, whose from-scratch model fit can diverge. ``fix_intrinsics`` then
        # decides only whether the joint BA refines these intrinsics or holds them.
        front_end = make_initialized_front_end(init_cameras, ctx.model_spec, init_K=ctx.init_K)
    else:
        front_end = make_bundle_front_end(ctx.model_spec, init_K=ctx.init_K)
    ctx.front_end = front_end


def _step_solve(ctx: "RunContext") -> None:
    """Solve the rig with :func:`~ds_msp.rig.calibrate.calibrate_rig` (its own run context and
    the ``solve_stages`` list, default stages when not given)."""
    scn, opts = ctx.scenario, ctx.opts
    extra: Dict[str, Any] = {} if ctx.solve_stages is None else {"stages": ctx.solve_stages}
    ctx.rig = calibrate_rig(scn.object, scn.object_obs, scn.img_size,
                            fix_intrinsics=opts.fix_intrinsics, front_end=ctx.front_end,
                            he_approach=opts.he_approach, structure_mode=opts.structure_mode,
                            structure_prior_sigma=opts.structure_prior_sigma,
                            noise_bound=opts.noise_bound, verbose=opts.verbose,
                            on_iter=ctx.on_iter, objects=ctx.objects_arg,
                            reproj_gate_px=opts.reproj_gate_px, bridge_graph=opts.bridge_graph,
                            **extra)


def _coverage_band_px(opts) -> float:
    """GNC-TLS inlier band (px) the coverage gate and the diagnostics judge corners by."""
    return TLS_BAND_SIGMAS * (float(opts.noise_bound) if opts.noise_bound else 1.0)


def _lens_limit_px(opts) -> float:
    """Pixel limit of the lens checks: ``max_lens_sigma_px``, else the noise bound, else 1."""
    return float(opts.max_lens_sigma_px if opts.max_lens_sigma_px is not None
                 else opts.noise_bound if opts.noise_bound else 1.0)


def _any_free(opts) -> bool:
    """Some lens is estimated."""
    return opts.fix_intrinsics is not True


def _check_solver(ctx: "RunContext") -> None:
    """Solver termination (`solver_acceptance`) and, for the strict bridge, the retained
    topology; a numerical failure raises, a non-converged final stage warns or refuses."""
    rig, opts = ctx.rig, ctx.opts
    # keep the (possibly structure-refined) object the rig actually solved with
    ctx.refined_object = rig.objects.get(ctx.scenario.object.object_id, ctx.scenario.object)
    solver = solver_acceptance(rig)
    ctx.solver = solver
    if opts.bridge_graph == "strict":
        solver["strict_retained_topology"] = _strict_retained_topology(rig, ctx.obs)
        if not solver["strict_retained_topology"]["connected_to_reference"]:
            raise RuntimeError(
                "strict retained-factor topology refused calibration: "
                f"cameras {solver['strict_retained_topology']['unreachable_cameras']} "
                "lack a connected path of retained observations to the reference")
        if solver["final_status"] != CONVERGED:
            raise RuntimeError("strict retained-factor solver refused calibration: "
                               f"final BA status is {solver['final_status']!r}")
    if solver["numerical_failures"]:
        _gate_solver(solver, opts.convergence_gate)  # no estimate exists: raise, write nothing
    _collect(ctx.refusals, _gate_solver, solver, opts.convergence_gate)


def _check_coverage(ctx: "RunContext") -> None:
    """Each camera's share of corners explained within the inlier band."""
    opts = ctx.opts
    band_px = _coverage_band_px(opts)
    ctx.coverage = bundle.camera_coverage(ctx.rig, ctx.obs, band_px,
                                          rejected=getattr(ctx.rig, "rejected", []))
    _collect(ctx.refusals, _gate_coverage, ctx.coverage, band_px, opts.min_camera_coverage,
             opts.coverage_gate)


def _check_metrics(ctx: "RunContext") -> None:
    """Training-fit and reference-accuracy metrics; starts the result dictionary."""
    rig = ctx.rig
    ctx.metrics = _scenario_metrics(rig, ctx.scenario, accuracy_profile=ctx.accuracy_profile)
    ctx.records.update({"rig": rig, "models": {c: rig.cameras[c].name for c in rig.cameras},
                        "paths": {}, "metrics": ctx.metrics})


def _check_covariance(ctx: "RunContext") -> None:
    """Opt-in per-camera parameter covariance (``report_covariance``)."""
    if ctx.opts.report_covariance:
        ctx.records["covariance"] = bundle.parameter_covariance(
            ctx.rig, ctx.obs, fix_intrinsics=ctx.opts.fix_intrinsics,
            **bundle.covariance_estimator(ctx.rig))


def _check_certify(ctx: "RunContext") -> None:
    """Opt-in rotation-backbone optimality certificate (``certify``)."""
    if ctx.opts.certify:
        from .certify import certify_rotations
        ctx.records["certificate"] = certify_rotations(ctx.rig, ctx.obs)


def _check_audit(ctx: "RunContext") -> None:
    """Observability audit: weak parameter directions warn, refuse, or (strict bridge) raise."""
    from .engine.stage import caller_stacklevel
    opts = ctx.opts
    bridge_graph = opts.bridge_graph
    observability = None
    if opts.audit_gate != "off" or bridge_graph == "strict":
        from .audit import audit_rig
        audit = audit_rig(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics)
        ctx.records["audit"] = audit
        observability = _observability_record(audit)
        if audit["n_weak"] > 0 or not audit["gauge_ok"]:
            details = "; ".join(f["message"] for f in audit["findings"]) or \
                f"{audit['n_weak']} unnamed weak direction(s)"
            if bridge_graph == "strict":
                raise RuntimeError(f"strict retained-factor observability audit refused calibration: {details}")
            if opts.audit_gate == "refuse":
                ctx.refusals.append(f"observability audit refused this calibration "
                                    f"(audit_gate='refuse'): {details}")
            else:
                warnings.warn(f"observability audit: {audit['n_weak']} weakly determined parameter "
                              f"direction(s): {details}", RuntimeWarning,
                              stacklevel=caller_stacklevel(_SCENARIO_CALLER))
        if bridge_graph == "strict":
            ctx.solver["strict_retained_observability"] = {  # type: ignore[index]
                "status": "passed",
                "scope": "final numerical observability audit; not an effective TLS support or physical accuracy certificate",
                "n_weak": audit["n_weak"], "gauge_ok": audit["gauge_ok"],
            }
    ctx.observability = observability


def _check_shared_covariance(ctx: "RunContext") -> None:
    """The frame-clustered sandwich covariance the lens and uncertainty checks share."""
    opts = ctx.opts
    ctx.unc = None
    if opts.uncertainty_gate != "off" or (opts.lens_gate != "off" and _any_free(opts)):
        ctx.unc = bundle.shared_covariance(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics,
                                           refine_boards=opts.structure_mode in ("rigid", "bend"),
                                           bend_boards=opts.structure_mode == "bend",
                                           **bundle.covariance_estimator(ctx.rig))


def _check_lens(ctx: "RunContext") -> None:
    """Per-camera lens sigma and bound check of the estimated lenses (``lens_gate``)."""
    opts = ctx.opts
    ctx.lens = None
    if opts.lens_gate != "off" and _any_free(opts):
        from .lens_check import lens_uncertainty
        assert ctx.unc is not None
        ctx.lens = lens_uncertainty(ctx.rig, ctx.obs, ctx.unc, limit_px=_lens_limit_px(opts))
        ctx.records["lens"] = ctx.lens
        _collect(ctx.refusals, _gate_lens, ctx.lens, opts.lens_gate)


def _check_diagnostics(ctx: "RunContext") -> None:
    """Evidence behind the verdicts, for inspection tools (read only; the solve is unchanged)."""
    rig, opts = ctx.rig, ctx.opts
    band_px = _coverage_band_px(opts)
    corner_res = diagnostics.corner_residuals(rig, ctx.obs, band_px)
    lens_grids = None
    if ctx.unc is not None and _any_free(opts):
        from .lens_check import lens_sigma_grids
        lens_grids = lens_sigma_grids(rig, ctx.obs, ctx.unc)
    diag = {"outliers": diagnostics.outlier_summary(corner_res, band_px),
            "board_flatness": diagnostics.board_flatness(rig),
            "files": {}}
    ctx.corner_res, ctx.lens_grids, ctx.diag = corner_res, lens_grids, diag
    ctx.records["diagnostics"] = diag


def _check_crossval(ctx: "RunContext") -> None:
    """Split-data lens cross-validation of the estimated lenses (``crossval_gate``)."""
    opts = ctx.opts
    ctx.crossval = None
    if opts.crossval_gate != "off" and _any_free(opts):
        from .lens_check import crossval_lens
        scn = ctx.scenario
        crossval = crossval_lens(ctx.rig, ctx.obs, structure_mode=opts.structure_mode,
                                 limit_px=_lens_limit_px(opts), lens=ctx.lens,
                                 initial_objects={o.object_id: o
                                                  for o in (ctx.objects_arg or [scn.object])},
                                 structure_prior_sigma=opts.structure_prior_sigma,
                                 held=opts.held)
        ctx.crossval = crossval
        ctx.records["crossval"] = crossval
        _collect(ctx.refusals, _gate_crossval, crossval, opts.crossval_gate)


def _check_uncertainty(ctx: "RunContext") -> None:
    """Per camera-pair extrinsic 1-sigma, warned when unbounded, gated by the limits."""
    from .engine.stage import caller_stacklevel
    opts = ctx.opts
    uncertainty = None
    if opts.uncertainty_gate != "off":
        max_rotation_sigma_deg, max_centre_sigma = opts.max_rotation_sigma_deg, opts.max_centre_sigma
        uncertainty = extrinsic_uncertainty(ctx.rig, ctx.obs, fix_intrinsics=opts.fix_intrinsics,
                                            structure_mode=opts.structure_mode,
                                            max_rotation_sigma_deg=max_rotation_sigma_deg,
                                            max_centre_sigma=max_centre_sigma, unc=ctx.unc)
        ctx.records["uncertainty"] = uncertainty
        if not uncertainty["identifiable"]:
            bad = [k for k, p in uncertainty["pairs"].items() if not p["identifiable"]]
            warnings.warn(f"extrinsic uncertainty is unbounded (not identifiable) for camera "
                          f"pair(s) {', '.join(bad) or 'all'}: the data or the chosen camera "
                          f"models do not constrain these extrinsics", RuntimeWarning,
                          stacklevel=caller_stacklevel(_SCENARIO_CALLER))
        if opts.uncertainty_gate == "refuse" and not uncertainty["within_limits"]:
            worst = uncertainty["worst"]
            ctx.refusals.append(
                f"uncertainty gate refused this calibration (uncertainty_gate='refuse'): pair "
                f"{worst['pair']} 1-sigma rotation {worst['rotation_sigma_deg_t'] or float('inf'):.4f} "
                f"deg / centre {worst['centre_sigma_t'] or float('inf'):.4g} (small-sample widened) "
                f"exceed limits "
                f"{max_rotation_sigma_deg} deg / {max_centre_sigma}; capture more varied views")
    ctx.uncertainty = uncertainty


def _check_lens_consistency(ctx: "RunContext") -> None:
    """With held lenses: re-solve with every lens free and compare each camera's pose shift."""
    opts = ctx.opts
    ctx.lens_cons = None
    if (opts.held and opts.lens_consistency_check and ctx.uncertainty is not None
            and len(ctx.rig.cameras) > 1):
        from .validate import lens_consistency
        ctx.lens_cons = lens_consistency(ctx.rig, ctx.obs, ctx.uncertainty,
                                         noise_bound=opts.noise_bound,
                                         refine_boards=opts.structure_mode in ("rigid", "bend"),
                                         bend_boards=opts.structure_mode == "bend",
                                         held=None if opts.fix_intrinsics is True else opts.held)
        ctx.records["lens_consistency"] = ctx.lens_cons


def _check_second_session(ctx: "RunContext") -> None:
    """``validate_with``: solve the second capture with these lenses held and compare."""
    opts, rig = ctx.opts, ctx.rig
    validation = None
    if ctx.validate_with is not None:
        from .validate import compare_sessions
        check = calibrate_scenario(
            ctx.validate_with, ctx.model_spec, fix_intrinsics=True,
            init_cameras={c: rig.cameras[c] for c in rig.cameras}, he_approach=opts.he_approach,
            structure_mode=opts.structure_mode, structure_prior_sigma=opts.structure_prior_sigma,
            noise_bound=opts.noise_bound, bridge_graph=opts.bridge_graph, audit_gate="off",
            uncertainty_gate="warn", convergence_gate="warn", coverage_gate="warn",
            lens_gate="off", crossval_gate="off", lens_consistency_check=False,
            write_lensinfo=False)
        u_check = check.get("uncertainty") or {}
        validation = compare_sessions(rig.T_c_g, (ctx.uncertainty or {}).get("pairs") or {},
                                      check["rig"].T_c_g, u_check.get("pairs") or {},
                                      rig.ref_cam_id)
        validation["second_session_fit_median_px"] = float(
            check["decision"]["fit_median_px"]) if check.get("decision") else None
        ctx.records["validation"] = validation
    ctx.validation = validation


def _step_acceptance(ctx: "RunContext") -> None:
    """Assemble the acceptance record (``calibration_acceptance.json``) from every check."""
    opts, rig = ctx.opts, ctx.rig
    truth = ctx.metrics["accuracy"]["ground_truth"]  # type: ignore[index]
    physical_pass = (truth.get("status") == "EVALUATED"
                     and truth.get("limit_checks", {}).get("all_pass") is True)
    ctx.truth, ctx.physical_pass = truth, physical_pass
    accuracy_profile = ctx.accuracy_profile
    acceptance = {
        "accuracy_status": "PASS" if physical_pass else "NOT_ACCEPTED",
        "accuracy_gate": opts.accuracy_gate, "observability_gate": opts.audit_gate,
        "fit_scope": "training reprojection only; not physical accuracy",
        "structure_mode": opts.structure_mode,
        "structure_refined": opts.structure_mode != "off",
        "structure_prior_sigma": opts.structure_prior_sigma,
        "accuracy_evaluation_status": truth.get("status"),
        "limit_checks": truth.get("limit_checks"),
        "accuracy_profile": accuracy_profile.to_dict() if accuracy_profile is not None else None,
        "profile": opts.profile,
        "uncertainty_gate": opts.uncertainty_gate,
        "extrinsic_uncertainty": ctx.uncertainty,
        "convergence_gate": opts.convergence_gate,
        "solver": ctx.solver,
        "coverage_gate": opts.coverage_gate,
        "min_camera_coverage": opts.min_camera_coverage,
        "coverage_band_px": _coverage_band_px(opts),
        "coverage": {str(c): v for c, v in ctx.coverage.items()},  # type: ignore[union-attr]
        "outlier_gate_px": opts.reproj_gate_px,
        "rejected_observations": list(getattr(rig, "rejected", [])),
        "excluded_views": list(ctx.excluded_views or []),
        "config_warnings": list(ctx.config_warnings or []),
        "observability": ctx.observability,
        "lens_gate": opts.lens_gate,
        "lens": ctx.lens,
        "crossval_gate": opts.crossval_gate,
        "crossval": ctx.crossval,
        "diagnostics": ctx.diag,
    }
    ctx.records["acceptance"] = acceptance
    held = opts.held
    if opts.fix_intrinsics is not True and held:
        # only a partial set is recorded: all-held / none-held records stay as they were
        acceptance["fixed_intrinsics"] = sorted(int(c) for c in held)
    if opts.accuracy_gate == "refuse" and not physical_pass:
        ctx.refusals.append("accuracy gate refused calibration: independent truth must cover "
                            "required pairs and pass every configured physical limit")
    acceptance["lens_consistency"] = ctx.lens_cons
    acceptance["validation"] = ctx.validation
    acceptance["refusals"] = list(ctx.refusals)


def _step_decide(ctx: "RunContext") -> None:
    """The one decision (``PROCEED`` / ``PROCEED_WITH_CAUTION`` / ``DO_NOT_USE``)."""
    opts = ctx.opts
    held, init_cameras = opts.held, ctx.init_cameras
    ctx.records["decision"] = _decide(
        ctx.rig, ctx.scenario, solver=ctx.solver, coverage=ctx.coverage,
        min_camera_coverage=opts.min_camera_coverage, observability=ctx.observability,
        audit=ctx.records.get("audit"), uncertainty=ctx.uncertainty, lens=ctx.lens,
        crossval=ctx.crossval, truth=ctx.truth, validation=ctx.validation,
        lens_cons=ctx.lens_cons, refusals=ctx.refusals,
        gates={"audit_gate": opts.audit_gate, "coverage_gate": opts.coverage_gate,
               "lens_gate": opts.lens_gate, "crossval_gate": opts.crossval_gate,
               "uncertainty_gate": opts.uncertainty_gate,
               "convergence_gate": opts.convergence_gate},
        fix_intrinsics=opts.fix_intrinsics,
        shared=(_shared_intrinsic_groups(init_cameras)
                if opts.fix_intrinsics is True else
                _shared_intrinsic_groups({c: init_cameras[c] for c in held})
                if held and init_cameras else []),
        config_warnings=ctx.config_warnings or [],
        pass_px=opts.pass_px, warn_px=opts.warn_px)
    ctx.records["acceptance"]["decision"] = ctx.records["decision"]


def _step_write(ctx: "RunContext") -> None:
    """Write the outputs, or, when a gate refused, only the decision record, then raise
    `CalibrationRefused`."""
    opts, rig, scn, on_iter = ctx.opts, ctx.rig, ctx.scenario, ctx.on_iter
    out, refusals, diag = ctx.records, ctx.refusals, ctx.diag
    save_dir, cam_prefix, image_root = opts.save_dir, opts.cam_prefix, opts.image_root
    paths = {}
    if refusals:
        # A refused calibration writes no calibration outputs. Only the decision record is
        # written, so the reason and the fix are on disk.
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            refused_path = Path(save_dir) / REFUSED_FILE
            refused_path.write_text(json.dumps(_strict_json(acceptance_document(out["acceptance"], scn)),
                                               indent=2, allow_nan=False,
                                               default=_json_default) + "\n")
            paths["refused"] = str(refused_path)
        out["paths"] = paths
        raise CalibrationRefused(refusals, out)
    if save_dir is not None:
        if on_iter is not None and hasattr(on_iter, "set_stage"):
            on_iter.set_stage("(save) writing MC-Calib output")
        paths = save_mccalib_results(rig, save_dir, object3d=ctx.refined_object,
                                     object_obs=ctx.obs,
                                     camera_params_file_name=opts.camera_params_file_name,
                                     image_root=image_root, cam_prefix=cam_prefix,
                                     camera_names=_file_names(scn, cam_prefix))
        if image_root is not None:
            # both used to run fully serially, silently, *after* the BA had already
            # converged. Now parallel (see io/mccalib.py) and, if the caller carries a
            # save_progress hook (progress.ProgressLog), reported instead of going dark.
            save_cb = getattr(on_iter, "save_progress", None)
            if on_iter is not None and hasattr(on_iter, "set_stage"):
                on_iter.set_stage("(save) reprojection overlays")
            nr = save_reprojection_images(rig, ctx.obs, image_root, save_dir,
                                          cam_prefix=cam_prefix, progress_cb=save_cb)
            if on_iter is not None and hasattr(on_iter, "set_stage"):
                on_iter.set_stage("(save) detection overlays")
            nd = save_detection_images(ctx.obs, image_root, save_dir,
                                       cam_prefix=cam_prefix, progress_cb=save_cb)
            paths["reprojection_images"] = f"Reprojection/ ({nr} images)"
            paths["detection_images"] = f"Detection/ ({nd} images)"
    if save_dir is not None and opts.write_lensinfo:
        # per-camera conversion-ready export (ds_msp.io.lensinfo): `ds-msp convert --lensinfo`
        from .lensinfo_export import write_rig_lensinfo
        if on_iter is not None and hasattr(on_iter, "set_stage"):
            on_iter.set_stage("(save) lensinfo export")
        for cam, path in write_rig_lensinfo(rig, ctx.obs, save_dir, cam_prefix=cam_prefix,
                                            camera_names=_file_names(scn, cam_prefix) or None).items():
            paths[f"lensinfo_cam{cam}"] = path
    if save_dir is not None:
        diag["files"] = diagnostics.write_diagnostics(save_dir, ctx.corner_res, ctx.lens_grids)  # type: ignore[index]
        paths.update({f"diagnostics_{k}": str(Path(save_dir) / v) for k, v in diag["files"].items()})  # type: ignore[index]
        acceptance_path = Path(save_dir) / "calibration_acceptance.json"
        acceptance_path.write_text(json.dumps(_strict_json(acceptance_document(out["acceptance"], scn)),
                                              indent=2, allow_nan=False,
                                              default=_json_default) + "\n")
        paths["acceptance"] = str(acceptance_path)
    out["paths"] = paths


def _file_names(scn: Scenario, cam_prefix: str) -> Dict[int, str]:
    """Camera names for per-camera file names and the ``camera_name`` field; empty when they
    are just the MC-Calib folders (those files keep their established names)."""
    from .camera_names import file_stems, is_default

    names = getattr(scn, "camera_names", None) or {}
    return {} if not names or is_default(names, cam_prefix) else file_stems(names)


def acceptance_document(acceptance: Dict, scn: Optional[Scenario]) -> Dict:
    """The acceptance record as written to disk: its person-facing texts name cameras by the
    scenario's camera names, beside a ``camera_names`` map (keys stay camera numbers)."""
    from .camera_names import label_tree, names_record

    names = getattr(scn, "camera_names", None) or {}
    frames = getattr(scn, "frame_names", None) or {}
    if not (names or frames):
        return acceptance
    return {**label_tree(acceptance, names, frames), "camera_names": names_record(names)}


def _decide(rig: RigState, scn: Scenario, *, solver, coverage, min_camera_coverage, observability,
            audit, uncertainty, lens, crossval, truth, validation, lens_cons, refusals, gates,
            fix_intrinsics, shared, config_warnings, pass_px, warn_px) -> Dict:
    """Assemble :func:`ds_msp.rig.decision.decide`'s inputs from the solved rig."""
    from .audit import camera_components
    from .decision import decide
    from .report import camera_and_overall_stats

    per_cam, overall = camera_and_overall_stats(rig, scn.object_obs)
    corners: Dict[int, list] = {}
    seen: Dict[tuple, set] = {}
    for o in scn.object_obs:
        corners.setdefault(o.cam_id, []).append(np.asarray(o.pts_2d, float).reshape(-1, 2))
        seen.setdefault((o.object_id, o.frame_id), set()).add(o.cam_id)
    shared_frames: Dict[str, int] = {}
    for cams in seen.values():
        cs = sorted(cams)
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                shared_frames[f"{a}-{b}"] = shared_frames.get(f"{a}-{b}", 0) + 1
    ref = rig.ref_cam_id
    poses = {c: np.linalg.inv(np.asarray(T)) @ np.asarray(rig.T_c_g[ref])
             for c, T in rig.T_c_g.items()}
    comps = (audit or {}).get("components") or camera_components(rig, scn.object_obs)
    # refusals that decide() models itself (gate modes) are not repeated as separate reasons
    modelled = ("convergence gate", "coverage gate", "lens gate", "cross-validation gate",
                "uncertainty gate", "observability audit", "calibration failed")
    extra = [r for r in refusals if not r.startswith(modelled)]
    d = decide(per_camera={c: s.to_dict() for c, s in per_cam.items()},
               img_size=scn.img_size,
               corners_by_cam={c: np.concatenate(v) for c, v in corners.items()},
               shared_frames=shared_frames, poses_cam_to_ref=poses, ref_cam=ref,
               solver=solver, gates=gates, pass_px=pass_px, warn_px=warn_px,
               coverage={str(c): v for c, v in coverage.items()},
               min_camera_coverage=min_camera_coverage, observability=observability,
               uncertainty=uncertainty, lens=lens, crossval=crossval, truth=truth,
               validation=validation, shared_intrinsics=shared,
               config_warnings=config_warnings, fix_intrinsics=fix_intrinsics,
               components=comps, lens_consistency=lens_cons, refusals=extra,
               gate_refusals=[r for r in refusals if r.startswith(modelled)])
    d["fit_median_px"] = overall.median
    d["fit_p95_px"] = overall.p95
    return d


def _strict_retained_topology(rig: RigState, observations) -> Dict:
    """Connectivity of final, explicitly retained valid observation factors.

    Do not infer numerical observability from topological connectivity alone.
    This does not threshold the optimizer's effective robust corner weights.
    """
    from collections import defaultdict

    by_object_frame = defaultdict(set)
    kept = 0
    for o in observations:
        key = (o.object_id, o.frame_id)
        if o.cam_id not in rig.cameras or key not in rig.object_poses:
            continue
        obj = rig.objects[o.object_id]
        points = obj.pts_3d[o.point_rows]
        pose = rig.T_c_g[o.cam_id] @ rig.object_poses[key]
        with np.errstate(all="ignore"):
            uv, valid = rig.cameras[o.cam_id].project(points @ pose[:3, :3].T + pose[:3, 3])
        n_valid = int(np.count_nonzero(np.asarray(valid).ravel()
                                      & np.all(np.isfinite(uv), axis=1)
                                      & np.all(np.isfinite(o.pts_2d), axis=1)))
        if n_valid >= 4:
            by_object_frame[key].add(o.cam_id)
            kept += 1
    graph = defaultdict(set)
    for cs in by_object_frame.values():
        for c in cs:
            graph[c].update(cs - {c})
    seen = {rig.ref_cam_id}
    queue = [rig.ref_cam_id]
    for c in queue:
        for d in sorted(graph[c] - seen):
            seen.add(d)
            queue.append(d)
    missing = sorted(set(rig.cameras) - seen)
    return {"connected_to_reference": not missing,
            "reference_camera": int(rig.ref_cam_id),
            "unreachable_cameras": [int(x) for x in missing],
            "valid_observation_factors": kept,
            "threshold_valid_corners_per_observation": 4,
            "scope": "explicit retained observations and projection validity; no robust-weight threshold"}


def solver_acceptance(rig: RigState) -> Dict:
    """Acceptance summary of how the calibration's solves ended, from ``rig.solver_report``
    (:func:`~ds_msp.rig.calibrate.calibrate_rig`).

    Returns the report (``stages``, ``front_end``, ``links``) plus ``final_stage`` and
    ``final_status`` (the last BA solve, which produced the estimate),
    ``numerical_failures`` (stages that hit a non-finite cost or linearisation),
    ``front_end_fallbacks`` (``{cam: reason}``) and ``unlinked_groups``."""
    rep = getattr(rig, "solver_report", None) or {}
    stages = list(rep.get("stages", []))
    final = stages[-1] if stages else None
    front = rep.get("front_end")
    return {
        "bridge_graph": rep.get("bridge_graph", "legacy"),
        "final_stage": final.get("stage") if final else None,
        "final_status": final["status"] if final else None,
        "numerical_failures": [s.get("stage") for s in stages if s["status"] == NUMERICAL_FAILURE],
        "front_end_fallbacks": {c: f["fallback"] for c, f in (front or {}).items()
                                if f.get("fallback")},
        "unlinked_groups": [ln["group"] for ln in rep.get("links", []) if "group" in ln and not ln["linked"]],
        "stages": stages, "front_end": front, "links": list(rep.get("links", [])),
        "pose_recovery": list(rep.get("pose_recovery", [])),
        "frame_support": list(rep.get("frame_support", [])),
    }


def _gate_solver(solver: Dict, convergence_gate: str) -> None:
    """Apply decision rules to :func:`solver_acceptance`: numerical failure always refuses;
    a non-converged final stage warns or refuses per ``convergence_gate``; fallbacks warn."""
    if solver["numerical_failures"]:
        raise RuntimeError(
            f"calibration failed: non-finite cost or linearisation in BA stage(s) "
            f"{', '.join(map(str, solver['numerical_failures']))}; check the observations and "
            f"camera models for NaN/inf or points outside the model's valid domain")
    if solver["front_end_fallbacks"]:
        warnings.warn("front-end intrinsics fell back for camera(s) "
                      + ", ".join(f"{c} ({r})" for c, r in solver["front_end_fallbacks"].items())
                      + "; the global BA starts these cameras from a seed, not a fit",
                      RuntimeWarning, stacklevel=3)
    unresolved = [r for r in solver.get("frame_support", []) if not r["supported"]]
    if unresolved:
        warnings.warn(f"{len(unresolved)} object-frame pose(s) remain below the recovery "
                      "support threshold; inspect solver.frame_support before accepting "
                      "the rig. A small global median does not validate these frames.",
                      RuntimeWarning, stacklevel=3)
    if solver["final_status"] not in (None, CONVERGED) and convergence_gate != "off":
        msg = (f"the final BA stage ({solver['final_stage']}) ended {solver['final_status']} "
               f"after {solver['stages'][-1]['iterations']} iterations "
               f"(gradient ratio {solver['stages'][-1]['gradient_ratio']}); the estimate may "
               f"not be at the optimum")
        if convergence_gate == "refuse":
            raise RuntimeError(f"convergence gate refused this calibration "
                               f"(convergence_gate='refuse'): {msg}")
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _gate_coverage(coverage: Dict[int, dict], band_px: float, minimum: float, gate: str) -> None:
    """Warn or refuse when a camera's data is not explained by the estimate."""
    low = {c: v for c, v in coverage.items() if v["coverage"] < minimum}
    if not low or gate == "off":
        return
    detail = ", ".join(f"camera {c} {v['coverage']:.1%} ({v['n_within']}/{v['n_observed']})"
                       for c, v in sorted(low.items()))
    msg = (f"too few observed corners project within {band_px:.2f} px: {detail}; the minimum is "
           f"{minimum:.0%}. The solve dropped this data or diverged, so its status and RMS do "
           f"not describe these cameras")
    if gate == "refuse":
        raise RuntimeError(f"coverage gate refused this calibration (coverage_gate='refuse'): {msg}")
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _observability_record(audit: Dict) -> Dict:
    """The JSON-safe part of an audit for the acceptance file."""
    def num(x):
        return None if x is None or not np.isfinite(x) else float(x)
    findings = []
    for f in audit.get("findings", []):
        findings.append({"kind": f.get("kind"), "cam": f.get("cam"), "cams": f.get("cams"),
                         "frames": list(f["frames"]) if f.get("frames") else None,
                         "params": [str(p) for p in f.get("params", ())],
                         "variance_share": f.get("variance_share"),
                         "ratio": num(f.get("ratio")), "message": f.get("message")})
    return {"n_weak": int(audit.get("n_weak", 0)), "n_soft": int(audit.get("n_soft", 0)),
            "gauge_ok": bool(audit.get("gauge_ok", True)), "cond": num(audit.get("cond")),
            "gap": num(audit.get("gap")), "findings": findings}


def _gate_lens(lens: Dict, gate: str) -> None:
    """Warn or refuse when a camera's lens is not determined to the pixel limit."""
    if not lens["failed"] or gate == "off":
        return
    parts = []
    for c in lens["failed"]:
        v = lens["cameras"][c]
        why = []
        if "sigma" in v["reasons"]:
            s = v["sigma_median_widened_px"]
            why.append(f"lens 1-sigma {'unbounded' if s is None else f'{s:.2f} px'} "
                       f"from {v['frames']} frame(s)")
        if "at_bound" in v["reasons"]:
            why.append(f"{', '.join(v['params_at_bound'])} at an optimizer bound")
        parts.append(f"camera {c}: {'; '.join(why)}")
    msg = (f"lens not determined to {lens['limit_px']:.2f} px: {' | '.join(parts)}. Add views "
           f"of these cameras that cover their image")
    if gate == "refuse":
        raise RuntimeError(f"lens gate refused this calibration (lens_gate='refuse'): {msg}")
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _gate_crossval(cv: Dict, gate: str) -> None:
    """Warn or refuse when the two half-data solves disagree on a camera's lens."""
    if not cv.get("failed") or gate == "off":
        return
    parts = []
    for c in cv["failed"]:
        v = cv["cameras"][c]
        d = v["diff_median_observed_px"]
        exp = v.get("expected_from_noise_px")
        parts.append(f"camera {c}: halves differ by {'unbounded' if d is None else f'{d:.2f} px'}"
                     + (f", noise alone predicts {exp:.2f} px" if exp is not None else ""))
    msg = (f"lens cross-validation: re-solving on two halves of alternate frame blocks gives lenses "
           f"whose difference implies a full-data lens error above {cv['limit_px']:.2f} px over the "
           f"cells both halves observed ({'; '.join(parts)}). The data do not determine these lenses; add "
           f"views, check the camera model and the detections, or validate on a second capture")
    if gate == "refuse":
        raise RuntimeError(f"cross-validation gate refused this calibration "
                           f"(crossval_gate='refuse'): {msg}")
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def extrinsic_uncertainty(rig: RigState, object_obs, *, fix_intrinsics: FixIntrinsics,
                          structure_mode: str = "rigid",
                          max_rotation_sigma_deg: Optional[float] = None,
                          max_centre_sigma: Optional[float] = None,
                          unc: Optional[Dict] = None) -> Dict:
    """Per camera-pair 1-sigma extrinsic uncertainty from the frame-clustered sandwich
    covariance (:func:`bundle.shared_covariance` -> :func:`bundle.pair_uncertainty`), with
    board poses/bows marginalised when the target was refined rigidly. JSON-safe; pair keys
    are ``"a-b"``. Free per-point (``structure_mode="free"``) target motion is not modelled,
    so its sigmas are optimistic and flagged.

    With ``G`` frame clusters the sigma is itself estimated from ~``G`` effective samples, so
    error/sigma follows Student-t with ``G - 1`` degrees of freedom: the reported ``k``-sigma
    intervals are widened by ``t_factor = t_{0.975, G-1} / z_{0.975}`` (1.15 at 10 frames, 1.04 at
    30) and the gate compares the widened sigma with the limits. Measured on 200-capture Monte
    Carlo per condition: 2-sigma coverage 0.913 -> 0.942 at 10 frames, 0.94-0.97 elsewhere."""
    from scipy import stats

    if unc is None:
        unc = bundle.shared_covariance(rig, object_obs, fix_intrinsics=fix_intrinsics,
                                       refine_boards=structure_mode in ("rigid", "bend"),
                                       bend_boards=structure_mode == "bend",
                                       **bundle.covariance_estimator(rig))
    pairs = bundle.pair_uncertainty(rig, unc)
    dof = unc["n_clusters"] - 1
    # one frame cluster leaves no degrees of freedom: no interval, and any limit is exceeded
    t_factor = float(stats.t.ppf(0.975, dof) / stats.norm.ppf(0.975)) if dof >= 1 else None
    table = {}
    for (a, b), p in pairs.items():
        row = dict(p)
        row["rotation_sigma_deg_t"] = None if t_factor is None else p["rotation_sigma_deg"] * t_factor
        row["centre_sigma_t"] = None if t_factor is None else p["centre_sigma"] * t_factor
        table[f"{a}-{b}"] = row

    def unbounded(x):                    # unidentified (inf) or missing; NaN never passes a gate
        return x is None or not np.isfinite(x)

    def over(p):
        if t_factor is None or not p["identifiable"]:
            return max_rotation_sigma_deg is not None or max_centre_sigma is not None
        return ((max_rotation_sigma_deg is not None
                 and (unbounded(p["rotation_sigma_deg_t"])
                      or p["rotation_sigma_deg_t"] > max_rotation_sigma_deg))
                or (max_centre_sigma is not None
                    and (unbounded(p["centre_sigma_t"]) or p["centre_sigma_t"] > max_centre_sigma)))

    def rank(k):
        x = table[k]["rotation_sigma_deg"]
        return np.inf if unbounded(x) else x
    within = not any(over(p) for p in table.values())
    worst_key = max(table, key=rank) if table else None
    # strict JSON for the acceptance file: an unidentified sigma is recorded as null
    for row in table.values():
        for k, x in row.items():
            if isinstance(x, float) and not np.isfinite(x):
                row[k] = None
    return {
        "estimator": "frame-clustered M-estimator sandwich (Schur-marginalised)",
        "kernel": unc.get("kernel"),
        "kernel_scale": unc.get("scale"),
        "units": {"rotation": "deg", "centre": "scene length units (square_size)"},
        "n_frame_clusters": unc["n_clusters"],
        "dof": dof,
        "t_factor": t_factor,
        "interval_note": "k-sigma intervals use sigma * t_factor (Student-t, dof = frames - 1)",
        "structure_mode": structure_mode,
        "structure_modelled": structure_mode != "free",
        "pairs": table,
        "limits": {"max_rotation_sigma_deg": max_rotation_sigma_deg,
                   "max_centre_sigma": max_centre_sigma},
        "identifiable": bool(unc["identifiable"]) and all(p["identifiable"] for p in table.values()),
        "within_limits": within,
        "worst": None if worst_key is None else {"pair": worst_key, **{
            k: table[worst_key][k] for k in ("rotation_sigma_deg", "centre_sigma",
                                             "rotation_sigma_deg_t", "centre_sigma_t")}},
    }


def intrinsics_error(rig: RigState, ref_K: Dict[int, np.ndarray]) -> Dict[int, Dict[str, float]]:
    """Per-camera intrinsic error vs a reference ``K`` per camera, model-independent.

    Compares the **paraxial focal** ``f_eff`` (the focal that means the same in every model,
    so a camera calibrated with DS / UCM / EUCM is checked against the same physical lens) and
    the principal point. Returns ``{ref_fx, ref_fy, opt_fx, opt_fy, focal_pct, cx_pct, cy_pct}``.
    """
    out = {}
    for c in rig.cameras:
        if c not in ref_K or ref_K[c] is None:
            continue
        Kr = np.asarray(ref_K[c], float)
        rfx, rfy, rcx, rcy = Kr[0, 0], Kr[1, 1], Kr[0, 2], Kr[1, 2]
        fx, fy = paraxial_focal(rig.cameras[c])
        Kc = rig.cameras[c].K
        out[c] = {
            "ref_fx": float(rfx), "ref_fy": float(rfy), "opt_fx": float(fx), "opt_fy": float(fy),
            "focal_pct": 100.0 * max(abs(fx - rfx) / rfx, abs(fy - rfy) / rfy),
            "cx_pct": 100.0 * abs(Kc[0, 2] - rcx) / abs(rcx) if rcx else float("nan"),
            "cy_pct": 100.0 * abs(Kc[1, 2] - rcy) / abs(rcy) if rcy else float("nan"),
        }
    return out


def _rel(Tref, Ti):
    return Ti @ np.linalg.inv(Tref)


def baseline_error_per_camera(rig: RigState, scn: Scenario) -> Dict[int, float]:
    """Deprecated baseline-length-only diagnostic vs GT, retained for compatibility.

    It is not an extrinsic-accuracy metric: it cannot observe rotation or translation
    direction.  New callers should use ``metrics["accuracy"]["ground_truth"]``.
    Blender GT poses are world->camera, matching ``T_c_g``.
    """
    ref = rig.ref_cam_id
    gt = scn.gt
    if ref not in gt:
        return {}
    out = {}
    for c in rig.T_c_g:
        if c == ref or c not in gt:
            continue
        mine = _rel(rig.T_c_g[ref], rig.T_c_g[c])
        other = _rel(gt[ref].pose, gt[c].pose)
        b_other = np.linalg.norm(other[:3, 3])
        out[c] = 100.0 * abs(np.linalg.norm(mine[:3, 3]) - b_other) / b_other if b_other > 1e-9 \
            else float("nan")
    return out


def _scenario_metrics(rig: RigState, scn: Scenario,
                      accuracy_profile: Optional[AccuracyProfile] = None) -> Dict:
    """Training-fit metrics plus full-pose accuracy vs available references.

    Blender GT stores world->camera while MC-Calib output stores camera->world. Legacy baseline
    fields remain temporarily as deprecated compatibility output; they must not be interpreted
    as pose accuracy.
    """
    rms = bundle.reprojection_rms(rig, scn.object_obs)
    ref = rig.ref_cam_id

    def worst_baseline(ref_poses: Dict[int, np.ndarray], invert: bool) -> Optional[float]:
        """Largest inter-camera baseline error (%) vs a reference pose set.

        Compares each non-reference camera's baseline relative to ``ref`` (from
        ``rig.T_c_g``) against the same relative baseline in ``ref_poses``.
        ``invert=True`` treats ``ref_poses`` as camera->world (GT/MC-Calib
        convention) and inverts before comparing. Returns ``None`` if ``ref`` has
        no entry in ``ref_poses`` or there is no overlapping camera to compare.
        """
        common = [c for c in rig.T_c_g if c in ref_poses and c != ref] if ref in ref_poses else []
        if not common:
            return None
        out = 0.0
        for c in common:
            mine = _rel(rig.T_c_g[ref], rig.T_c_g[c])
            R = ref_poses
            other = _rel(R[ref], R[c]) if not invert else _rel(np.linalg.inv(R[ref]),
                                                               np.linalg.inv(R[c]))
            b_mine = np.linalg.norm(mine[:3, 3])
            b_other = np.linalg.norm(other[:3, 3])
            if b_other > 1e-9:
                out = max(out, abs(b_mine - b_other) / b_other)
        return 100.0 * out

    gt_poses = {c: g.pose for c, g in scn.gt.items()} if scn.gt else {}
    mc_poses = {c: m.pose for c, m in scn.mccalib.items()} if scn.mccalib else {}
    full_accuracy = accuracy_metrics(
        rig.T_c_g,
        ground_truth_world_to_camera=gt_poses,
        mccalib_camera_to_world=mc_poses,
        profile=accuracy_profile,
    )
    return {
        "rms_px": {c: float(rms[c]) for c in rms},
        "max_rms_px": float(max(rms.values())) if rms else float("nan"),
        # Blender GroundTruth.yml P_i is world->camera, matching T_c_g.
        "worst_baseline_pct_vs_gt": worst_baseline(gt_poses, invert=False),
        "worst_baseline_pct_vs_mccalib": worst_baseline(mc_poses, invert=True),
        "accuracy": full_accuracy,
        "compatibility": {
            "deprecated_fields": {
                "worst_baseline_pct_vs_gt":
                    "baseline length only; use accuracy.ground_truth",
                "worst_baseline_pct_vs_mccalib":
                    "baseline length only; use accuracy.mccalib_reference",
            },
            "removal": "next major release",
        },
    }
