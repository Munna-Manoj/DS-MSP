"""The two objects every rig stage sees: frozen run options and the mutable run state.

`SolveOptions` holds the knobs a run was started with (which lenses are held, the noise
bound, the target refinement mode, every gate and limit, the output folder). A stage reads
them and never changes them. `RunContext` carries everything a stage reads or produces: the
inputs (correspondences, targets, image sizes, the front end), the solve state (camera
groups, the `RigState`), the BA log that becomes ``rig.solver_report``, the check results and
the result dictionary :func:`ds_msp.rig.pipeline.calibrate_scenario` returns.

Nothing here is specific to printed boards. ``obs`` is a list of 2-D/3-D correspondence
records and ``objects`` the 3-D point sets they index; today these are
:class:`~ds_msp.rig.types.ObjectObs` and :class:`~ds_msp.rig.types.Object3D` from board
detection, and a stage that produces correspondences another way fills the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

#: Same value as :data:`ds_msp.rig.pipeline.DEFAULT_MIN_CAMERA_COVERAGE` (checked by a test);
#: duplicated so this module imports nothing from the solver.
_DEFAULT_MIN_CAMERA_COVERAGE = 0.75


@dataclass(frozen=True)
class SolveOptions:
    """Knobs of one rig run. Built once by the entry point, read by every stage.

    The solve fields are the keyword arguments of :func:`ds_msp.rig.calibrate.calibrate_rig`
    after normalisation (``structure_mode`` resolved, ``fix_intrinsics`` reduced to ``True``,
    ``False`` or the partial set). ``held`` is the set of observed cameras whose lenses are held
    (empty when none are, every observed camera when all are); only the scenario entry fills it.
    The check and output fields are the matching keyword arguments of
    :func:`ds_msp.rig.pipeline.calibrate_scenario`; `calibrate_rig` leaves them at their
    defaults and runs no check stage.
    """

    # --- solve
    fix_intrinsics: Any = False
    held: frozenset = frozenset()
    verbose: bool = False
    he_approach: int = 0
    structure_mode: str = "rigid"
    structure_rounds: int = 6
    structure_prior_sigma: Optional[float] = None
    gnc_iters: int = 5
    gnc_start: float = 4.0
    noise_bound: Optional[float] = None
    reproj_gate_px: Optional[float] = None
    bridge_graph: str = "legacy"
    # --- checks
    report_covariance: bool = False
    audit_gate: str = "warn"
    accuracy_gate: str = "off"
    certify: bool = False
    uncertainty_gate: str = "warn"
    convergence_gate: str = "warn"
    coverage_gate: str = "warn"
    min_camera_coverage: float = _DEFAULT_MIN_CAMERA_COVERAGE
    max_rotation_sigma_deg: Optional[float] = None
    max_centre_sigma: Optional[float] = None
    profile: str = "default"
    lens_gate: str = "warn"
    crossval_gate: str = "off"
    max_lens_sigma_px: Optional[float] = None
    lens_consistency_check: bool = True
    pass_px: float = 1.0
    warn_px: float = 3.0
    # --- outputs
    save_dir: Optional[str] = None
    camera_params_file_name: str = ""
    image_root: Optional[str] = None
    cam_prefix: str = "Cam_"
    write_lensinfo: bool = True


@dataclass(eq=False)
class RunContext:
    """Mutable state of one rig run, passed to every stage's ``run``.

    Field groups, in the order the default stages fill them:

    * **inputs** -- ``obs`` is the caller's correspondence list and is changed in place
      (front ends write per-view poses, the multi-object merge relabels records, outlier
      rejection removes records); ``objects`` the 3-D point sets; ``img_size`` per camera;
      ``front_end`` the per-camera lens front end (``None`` selects the default);
      ``on_iter`` the progress callback; ``scenario`` and the other scenario inputs are set
      only by :func:`ds_msp.rig.pipeline.calibrate_scenario`, whose ``solve`` stage runs
      :func:`ds_msp.rig.calibrate.calibrate_rig` (with ``solve_stages``) in a context of its own
      and keeps only the returned ``rig``.
    * **solve state** -- ``cameras`` from the front end, ``groups``/``extr``/``ref_cam`` from
      extrinsic initialisation, ``rig`` the `RigState` every BA stage replaces, ``ba_log`` one
      solve record per BA pass (``rig.solver_report["stages"]``), ``links`` the hand-eye
      records, ``recovery`` every pose-recovery record, ``last_recovery`` the most recent pass.
    * **check state and result** -- ``records`` is the dictionary the scenario entry returns,
      ``refusals`` the messages of gates set to refuse, and the named fields hold each check's
      result for the later checks and the decision.
    * ``stages_run`` lists each stage name as it starts; ``extras`` is free space for a stage a
      contributor adds, so it can pass data to a later stage without a new field here.
    """

    opts: SolveOptions
    obs: List[Any]
    img_size: Dict[int, Tuple[int, int]]
    objects: List[Any]
    front_end: Optional[Callable] = None
    on_iter: Any = None
    # --- scenario inputs (calibrate_scenario only)
    scenario: Any = None
    model_spec: Any = None
    init_cameras: Optional[Dict[int, Any]] = None
    init_K: Optional[Dict[int, Any]] = None
    objects_arg: Optional[List[Any]] = None
    accuracy_profile: Any = None
    validate_with: Any = None
    config_warnings: Optional[List[str]] = None
    excluded_views: Optional[List[str]] = None
    solve_stages: Optional[Sequence[Any]] = None
    # --- solve state
    objects_by_id: Dict[int, Any] = field(default_factory=dict)
    obs_by_cam: Dict[int, List[Any]] = field(default_factory=dict)
    cam_ids: List[int] = field(default_factory=list)
    cameras: Optional[Dict[int, Any]] = None
    groups: Optional[List[List[int]]] = None
    extr: Optional[Dict[int, Any]] = None
    ref_cam: Optional[int] = None
    primary_object: Any = None
    rig: Any = None
    ba_log: List[Dict] = field(default_factory=list)
    links: List[Dict] = field(default_factory=list)
    recovery: List[Dict] = field(default_factory=list)
    last_recovery: List[Dict] = field(default_factory=list)
    dropped: List[Dict] = field(default_factory=list)
    multi_board: Optional[bool] = None
    # --- check state
    records: Dict[str, Any] = field(default_factory=dict)
    refusals: List[str] = field(default_factory=list)
    refined_object: Any = None
    solver: Optional[Dict] = None
    coverage: Optional[Dict] = None
    metrics: Optional[Dict] = None
    observability: Optional[Dict] = None
    unc: Optional[Dict] = None
    lens: Optional[Dict] = None
    corner_res: Any = None
    lens_grids: Any = None
    diag: Optional[Dict] = None
    crossval: Optional[Dict] = None
    uncertainty: Optional[Dict] = None
    lens_cons: Optional[Dict] = None
    validation: Optional[Dict] = None
    truth: Optional[Dict] = None
    physical_pass: Optional[bool] = None
    # --- bookkeeping
    stages_run: List[str] = field(default_factory=list)
    extras: Dict[str, Any] = field(default_factory=dict)

    def set_stage(self, label: str) -> None:
        """Forward a stage label to a progress callback that accepts one."""
        if self.on_iter is not None and hasattr(self.on_iter, "set_stage"):
            self.on_iter.set_stage(label)

    def label_since(self, name: str, start: int) -> None:
        """Label every BA record logged since index ``start`` with stage ``name``."""
        for rec in self.ba_log[start:]:
            rec["stage"] = name
