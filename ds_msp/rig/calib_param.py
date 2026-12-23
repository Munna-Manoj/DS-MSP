"""Single-file, MC-Calib-compatible entry point — ``calibrate_from_config(calib_param.yml)``.

MC-Calib is driven by exactly one config file: you edit ``calib_param.yml`` and run
``./calibrate calib_param.yml``. This module reads that *same* file (every key MC-Calib
reads, parsed with ``cv2.FileStorage`` so ``%YAML:1.0`` works) and runs the whole DS-MSP[rig]
pipeline from it — raw images or pre-detected keypoints in, MC-Calib-format results out —
so the tool is as easy to use as MC-Calib, with one extension: a *per-camera camera model*.

Config keys (MC-Calib's, plus the ``camera_models`` extension):

* board geometry — ``number_x_square``, ``number_y_square``, ``length_square``,
  ``length_marker``, ``square_size``, ``number_board`` (+ ``*_per_board`` overrides);
* models — ``distortion_model`` (0 Brown→``radtan``, 1 Kannala→``kb``; a mode *selector*, not
  a flag, so it stays numeric), ``distortion_per_camera`` (per-camera selector, same 0/1
  encoding as ``distortion_model``), and the DS-MSP extension ``camera_models`` (per-camera
  model name from {radtan,ucm,eucm,ds,kb}, highest precedence);
* input — ``number_camera``, ``root_path`` + ``cam_prefix`` (raw images) or
  ``keypoints_path`` (pre-detected; ``"None"`` ⇒ detect from images);
* intrinsics — ``fix_intrinsic`` (``true``/``false``), ``cam_params_path`` (initial
  intrinsics), and ``fix_intrinsic_per_camera`` (one ``0``/``1`` per camera, MC-Calib style:
  hold the lenses marked ``1`` at their ``cam_params_path`` values and estimate the rest
  jointly; ``fix_intrinsic: true`` with a ``0`` in the list is an error);
* output — ``save_path``, ``camera_params_file_name``, ``save_detection``,
  ``save_reprojection`` (``true``/``false``);
* accuracy — DS-MSP extension ``accuracy_profile_path``: strict JSON units, operating-volume
  ROI, required camera pairs, and optional limits for independent truth evaluation;
* ``webviewer`` — deprecated and ignored: the live browser 3D view was removed (ADR-0043).
  The key is still read so older config files load; an explicit ``webviewer: true`` prints
  a ``FutureWarning``. Terminal progress is ``verbose``.

Every genuinely boolean field above (``fix_intrinsic``, ``save_detection``,
``save_reprojection``, ``verbose``, ``webviewer``) accepts ``true``/``false`` (also
``yes``/``no``) in the YAML, and, for backward compatibility with older config files, still
accepts the previous ``0``/``1`` numeric form (see :func:`_bool_field`). Fields that pick
between more than two named modes (``distortion_model``, ``distortion_per_camera``,
``he_approach``) are not booleans and stay as documented integer selectors.

Relative paths resolve against the config file's directory; pass ``overrides`` to retarget
them (e.g. point ``root_path`` at the real dataset). Single-board objects are built from
config. Multi-board *fused-object* geometry (MC-Calib's board-group reconstruction) is
**reconstructed from the detections** (:mod:`ds_msp.rig.reconstruct`) when no pre-built
``object_path`` / ``calibrated_objects_data.yml`` is supplied — so a multi-board rig also
calibrates straight from a raw image folder.
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..detect.charuco import BoardSpec, detect_rig, detector_level, single_board_object
from ..markers import dictionary_name
from .config_schema import RIG_CHARUCO_DETECTOR_DEFAULT
from ..io.mccalib import (
    Scenario,
    _load_cameras,
    _load_detections,
    _load_groundtruth,
    _load_object,
    radtan_from_cameragt,
)
from ..models.kb import KannalaBrandtModel
from ..models.registry import canonical_name, model_class
from ..rig.types import ObjectObs
from .accuracy import load_accuracy_profile
from .calibrate import _seed_from_K, resolve_structure_mode
from .pipeline import calibrate_scenario

_BROWN, _KANNALA = 0, 1
_DIST_TO_MODEL = {_BROWN: "radtan", _KANNALA: "kb"}


def _provided_model_name(cam) -> str:
    """Canonical model the provided intrinsics are stored in.

    Uses the model the file explicitly states (``camera_model`` string or ``distortion_type``
    int, parsed into ``cam.model_name``) when present — this is the only reliable signal for the
    sphere models (ucm/eucm/ds) whose distortion length overlaps. For a
    plain MC-Calib file that states nothing, falls back to the historical length heuristic:
    4 coeffs ⇒ KB (fisheye), anything else ⇒ RadTan/Brown."""
    if getattr(cam, "model_name", None):
        return canonical_name(cam.model_name)
    d = np.asarray(cam.dist, float).ravel() if cam.dist is not None else np.zeros(5)
    return "kb" if d.size == 4 else "radtan"


def _model_from_K_dist(name: str, K, dist):
    """Reconstruct a camera model from an MC-Calib ``camera_matrix`` + ``distortion_vector``.

    The inverse of how :func:`ds_msp.io.mccalib.save_mccalib_cameras` serializes a model, so a
    DS-MSP-written intrinsics file round-trips to the exact same parameters. Every model stores
    its intrinsic vector as ``[fx, fy, cx, cy, *distortion]``."""
    name = canonical_name(name)
    cls = model_class(name)
    d = np.asarray(dist, float).ravel() if dist is not None else np.zeros(0)
    K = np.asarray(K, float)
    n_dist = len(cls.param_names) - 4
    if d.size != n_dist:
        raise ValueError(f"{name} intrinsics need {n_dist} distortion coeffs "
                         f"{cls.param_names[4:]}, file has {d.size}")
    return cls.from_params([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *d])


def _source_model(cam):
    """The camera model the provided intrinsics are stored in, built exactly from the file.

    An explicitly stated model is authoritative: malformed parameters raise instead of
    silently reinterpreting the lens. Only a legacy file with no model statement uses the
    KB/RadTan length heuristic and historical RadTan coefficient padding/truncation."""
    name = _provided_model_name(cam)
    try:
        return _model_from_K_dist(name, cam.K, cam.dist)
    except (ValueError, KeyError):
        if getattr(cam, "model_name", None):
            raise
        # Preserve historical behavior only when the file did not state a model.
        d = np.asarray(cam.dist, float).ravel() if cam.dist is not None else np.zeros(5)
        if d.size == 4:
            return KannalaBrandtModel(cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2], *d[:4])
        return radtan_from_cameragt(cam)


def _init_model(cam, model_name, wh):
    """Build the chosen camera model from the provided intrinsics for the fixed-intrinsic path.

    If the chosen model is the file's native one (KB↔fisheye, RadTan↔Brown) the exact stored
    parameters are used. Otherwise the *same physical lens* is converted into the chosen model:
    a pixel grid is unprojected through the provided model and the chosen model fits its native
    distortion to those identical ray↔pixel pairs (the "two models, one camera" identity), so a
    DS / UCM / EUCM camera is held at intrinsics that represent the same lens as the reference.
    """
    name = canonical_name(model_name)
    src = _source_model(cam)
    if name == src.name:
        return src
    w, h = wh
    uu, vv = np.meshgrid(np.linspace(0.04 * w, 0.96 * w, 48),
                         np.linspace(0.04 * h, 0.96 * h, 48))
    pix = np.column_stack([uu.ravel(), vv.ravel()])
    rays, valid = src.unproject(pix)
    rays, pix = np.asarray(rays, float), np.asarray(pix, float)
    if valid is not None:
        valid = np.asarray(valid).ravel().astype(bool)
        rays, pix = rays[valid], pix[valid]
    cls = model_class(name)
    tgt = _seed_from_K(cls, cam.K)
    # Refine the chosen model's full intrinsic vector to reproduce the source lens (minimize the
    # reprojection of the source rays onto the source pixels). Bounded TRF keeps the sphere /
    # polynomial shape parameters in their valid range (an unbounded LM lets DS slide to a
    # non-physical xi and diverge). A wide-FOV lens is only approximated by a 1-2 parameter model
    # — that irreducible residual is a model-expressiveness limit, surfaced by the caller.
    lo, hi = _param_bounds(cls)

    def _resid(p):
        uv, ok = cls.from_params(p).project(rays)
        r = uv - pix
        if ok is not None:
            r = r * np.asarray(ok, float).reshape(-1, 1)
        return np.nan_to_num(r, nan=1e3).ravel()

    try:
        sol = least_squares(_resid, tgt.params.astype(float), bounds=(lo, hi),
                            method="trf", x_scale="jac", max_nfev=300)
        cand = cls.from_params(sol.x)
        if np.isfinite(cand.params).all():
            tgt = cand
    except (np.linalg.LinAlgError, ValueError):
        pass
    return tgt


def _param_bounds(cls):
    """(lower, upper) bounds for a model's intrinsic vector, used when converting a provided
    lens into the model. Focal / principal point are left free; the distortion-shape parameters
    are held to their physically valid ranges so the bounded fit cannot diverge."""
    rng = {"fx": (1.0, 1e5), "fy": (1.0, 1e5), "cx": (-1e4, 1e4), "cy": (-1e4, 1e4),
           "alpha": (0.0, 1.0), "beta": (0.05, 20.0), "xi": (-1.0, 1.0)}
    lo, hi = [], []
    for n in cls.param_names:
        a, b = rng.get(n, (-10.0, 10.0))            # radtan k/p terms: a generous symmetric band
        lo.append(a)
        hi.append(b)
    return lo, hi


class _OverrideNode:
    """A ``--set``/``overrides`` value standing in for a ``cv2.FileNode``: a scalar string or
    number, or a sequence (a list, or a ``"[a, b]"`` string)."""

    def __init__(self, value):
        if isinstance(value, str) and value.strip().startswith("["):
            inner = value.strip()[1:-1].strip() if value.strip().endswith("]") else None
            if inner is None:
                raise ValueError(f"override {value!r}: unterminated sequence")
            value = [s.strip().strip("\"'") for s in inner.split(",")] if inner else []
        self.value = value

    def empty(self):
        return self.value is None

    def isSeq(self):
        return isinstance(self.value, (list, tuple))

    def isString(self):
        if not isinstance(self.value, str):
            return False
        try:
            float(self.value)
            return False
        except ValueError:
            return True

    def isMap(self):
        return False

    def string(self):
        return str(self.value)

    def real(self):
        return float(self.value)

    def size(self):
        return len(self.value) if self.isSeq() else 1

    def at(self, i):
        return _OverrideNode(self.value[i])


class _OverriddenStorage:
    """``cv2.FileStorage`` view where every key in ``overrides`` replaces the file's value, so
    each field parser -- board geometry, camera models, sequences -- honours ``--set``."""

    def __init__(self, fs, overrides: Dict):
        self.fs, self.ov = fs, overrides

    def getNode(self, name):
        return _OverrideNode(self.ov[name]) if name in self.ov else self.fs.getNode(name)

    def root(self):
        return self.fs.root()

    def release(self):
        self.fs.release()


def _node(fs, name, default=None):
    n = fs.getNode(name)
    return n if not n.empty() else None


def _scalar(fs, name, default):
    n = fs.getNode(name)
    if n is None or n.empty():
        return default
    if n.isString():
        return n.string()
    return n.real()


def _bool_field(ov: Dict, fs, name: str, default: int) -> bool:
    """Parse a config boolean. ``cv2.FileStorage`` has no native YAML boolean type -- a bare
    ``true``/``false`` token comes back from ``_scalar`` as the *string* ``"true"``/``"false"``
    (verified against the real parser: ``isString()`` is true, ``.real()`` is a DBL_MAX
    sentinel, not 0/1) -- so this accepts that string form, plus ``yes``/``no``, plus the older
    ``0``/``1`` numeric form still used by some config files, from both the YAML file itself and
    a ``--set name=value`` override (which always arrives as a raw string).

    Two more ``cv2.FileStorage`` quirks verified directly against the real parser, both only for
    an *unquoted* bareword value (quoting sidesteps both -- ``fix_intrinsic: "false"`` is always
    safe regardless of what the trailing comment says, which is why every DS-MSP-authored
    template quotes it):

    1. A trailing ``# comment`` on the same line is NOT stripped the way it is for a numeric 0/1
       value -- the whole rest of the line becomes part of the string. Stripped here explicitly.
    2. If that comment contains a ``:`` (e.g. ``# false: refine // true: hold fixed``), the
       parser misreads the *value* as a nested YAML mapping (``isMap()`` true, not
       ``isString()``) and ``_scalar`` silently falls through to ``.real()``'s DBL_MAX sentinel
       -- which ``bool(int(...))`` then turns into a wrong ``True`` with **no error at all**.
       Detected explicitly below and raised as a clear, actionable error instead of a silent
       wrong answer.
    """
    if name in ov:
        raw = ov[name]
    else:
        n = fs.getNode(name)
        if n is None or n.empty():
            raw = default
        elif n.isString():
            raw = n.string()
        elif n.isMap():
            raise ValueError(
                f"config field {name!r}: could not be parsed as a plain value. This usually "
                f"means an unquoted true/false has a ':' inside its trailing comment, which "
                f"this YAML parser misreads as a nested mapping -- quote the value instead, "
                f"e.g. {name}: \"true\"  # a colon: in a comment is safe once quoted.")
        else:
            raw = n.real()
    if isinstance(raw, str):
        s = raw.split("#", 1)[0].strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
        raise ValueError(f"config field {name!r}: expected true/false, got {raw!r}")
    return bool(int(raw))


def _noise_bound_field(ov: Dict, fs) -> Optional[float]:
    """Parse ``noise_bound`` (per-corner reprojection sigma, pixels) as ``Optional[float]``,
    honoring ``--set noise_bound=...`` like every other override-able field (previously it did
    not, unlike ``_bool_field``/``path_key`` -- a real gap, not by design).

    ``noise_bound<=0`` -- physically meaningless as a pixel sigma -- is the config-layer sentinel
    for ``None`` (GNC-TLS disabled): ``bundle.refine`` treats any non-``None`` ``noise_bound``
    as "run GNC-TLS, ignore ``robust_kernel``/``gnc_*`` entirely" (see its docstring), and
    before this there was no way to express "plain robust IRLS, no GNC-TLS" from a config file
    at all (FR-RIG-019). Default ``1.0`` (GNC-TLS on) is unchanged for every existing config,
    so no prior calibration's behavior moves.
    """
    raw = ov["noise_bound"] if "noise_bound" in ov else _scalar(fs, "noise_bound", 1.0)
    nb = float(raw)
    return None if nb <= 0 else nb


def _audit_gate_field(ov: Dict, fs) -> str:
    """Parse ``audit_gate`` (observability audit mode, FR-RIG-021): ``off`` | ``warn`` |
    ``refuse``. Default ``warn`` — the audit is default-on because its whole value is
    surfacing a silently under-constrained capture, and its cost is one eigendecomposition;
    ``refuse`` (hard failure on a structural weak direction, for CI pipelines) is opt-in,
    matching ``reproj_gate_px``'s opt-in hard-gate precedent."""
    if "audit_gate" in ov:
        raw = str(ov["audit_gate"])
    else:
        n = fs.getNode("audit_gate")
        raw = n.string() if n is not None and not n.empty() and n.isString() else "warn"
    s = raw.split("#", 1)[0].strip().lower()
    if s not in ("off", "warn", "refuse"):
        raise ValueError(f"config field 'audit_gate': expected off/warn/refuse, got {raw!r}")
    return s


def _int_seq(fs, name) -> List[int]:
    n = fs.getNode(name)
    if n is None or n.empty() or not n.isSeq():
        return []
    return [int(n.at(i).real()) for i in range(n.size())]


def _size_field(ov: Dict, fs, name: str) -> List[int]:
    """An optional ``[width, height]``: from the file's sequence or ``--set name=W,H``.
    Empty means "the camera's own size"."""
    raw = ov.get(name)
    if raw is None:
        values = _int_seq(fs, name)
    elif isinstance(raw, (list, tuple)):
        values = [int(v) for v in raw]
    else:
        text = str(raw).strip().strip("[]")
        values = [int(v) for v in text.replace("x", ",").split(",") if v.strip()]
    if values and (len(values) != 2 or min(values) <= 0):
        raise ValueError(f"{name} must be two positive numbers, width and height")
    return values


def _exclude_field(ov: Dict, fs) -> List[str]:
    """``exclude_views`` as a checked, sorted list: from ``--set exclude_views=0:3,1:4`` (or a
    list) or the file's sequence. A malformed entry is an error here, before anything runs."""
    raw = ov.get("exclude_views")
    if raw is None:
        raw = _str_seq(fs, "exclude_views")
    elif isinstance(raw, str):
        raw = [s for s in (p.strip() for p in raw.replace(";", ",").split(",")) if s]
    return [str(s).strip() for s in raw or [] if str(s).strip()]   # checked with the names


def _camera_names_field(ov: Dict, fs, cfg: "RigConfig") -> List[str]:
    """One name per camera (:mod:`ds_msp.rig.camera_names`): ``camera_names`` from the
    overrides (a list, or ``a,b,c`` from ``--set``) or the file, else the folders the camera
    lineup links, else the camera folder names."""
    from .camera_names import resolve_names

    raw = ov.get("camera_names")
    if isinstance(raw, str):
        raw = [s.strip() for s in raw.split(",") if s.strip()]
    if raw is None:
        raw = _str_seq(fs, "camera_names")
    return resolve_names(cfg.number_camera, explicit=raw or None, root_path=cfg.root_path,
                         cam_prefix=cfg.cam_prefix)


def _str_seq(fs, name) -> List[str]:
    n = fs.getNode(name)
    if n is None or n.empty() or not n.isSeq():
        return []
    return [n.at(i).string() for i in range(n.size())]


def _flag(raw, name: str) -> int:
    """One ``0``/``1`` (also ``true``/``false``, ``yes``/``no``) of a per-camera flag list."""
    if isinstance(raw, str):
        s = raw.split("#", 1)[0].strip().strip("\"'").lower()
        if s in ("1", "true", "yes"):
            return 1
        if s in ("0", "false", "no"):
            return 0
    elif isinstance(raw, (int, float)) and float(raw) in (0.0, 1.0):
        return int(raw)
    raise ValueError(f"config field {name!r}: every entry must be 0 or 1, got {raw!r}")


def _fix_per_camera_field(ov: Dict, fs, n_cam: int) -> List[int]:
    """``fix_intrinsic_per_camera``: one 0/1 per camera (1 = hold that lens fixed), from the
    file's sequence or ``--set fix_intrinsic_per_camera=1,0,1``. Empty when not set (an empty
    override also means not set)."""
    name = "fix_intrinsic_per_camera"
    if name in ov:
        raw = ov[name]
        if isinstance(raw, str):
            raw = [s for s in (p.strip() for p in raw.strip().strip("[]").split(",")) if s]
        values = list(raw or [])
    else:
        n = fs.getNode(name)
        if n is None or n.empty():
            return []
        if not n.isSeq():
            raise ValueError(f"config field {name!r}: expected a list with one 0/1 per camera")
        values = []
        for i in range(n.size()):
            item = n.at(i)
            values.append(item.string() if item.isString() else item.real())
    if not values:
        return []
    flags = [_flag(v, name) for v in values]
    if len(flags) != n_cam:
        raise ValueError(f"{name} has {len(flags)} entries but number_camera is {n_cam}")
    return flags


@dataclass
class RigConfig:
    """Parsed MC-Calib ``calib_param.yml`` (paths already resolved to absolute)."""
    boards: List[BoardSpec]
    number_camera: int
    camera_models: List[str]                    # one per camera, canonical names
    root_path: Optional[str]
    cam_prefix: str
    keypoints_path: Optional[str]
    fix_intrinsic: bool
    cam_params_path: Optional[str]
    save_path: Optional[str]
    camera_params_file_name: str
    save_detection: bool
    save_reprojection: bool
    ransac_threshold: float
    number_iterations: int
    he_approach: int
    noise_bound: Optional[float] = 1.0
    verbose: bool = True
    webviewer: bool = False                     # deprecated and ignored (live view removed)
    length_unit: str = ""                       # unit of square_size (m|cm|mm) for the evaluation
    object_path: Optional[str] = None
    report_covariance: bool = False              # opt-in parameter-uncertainty report (FR-RIG-020)
    audit_gate: str = "warn"                     # observability audit: off|warn|refuse (FR-RIG-021)
    certify: bool = False                        # rotation-backbone certificate (FR-RIG-022)
    accuracy_profile_path: Optional[str] = None  # task-space ROI, units, pairs, limits (FR-RIG-024)
    refine_structure: bool = False              # legacy alias: true -> structure_mode "free"
    structure_prior_sigma: Optional[float] = None
    structure_mode: str = "rigid"               # multi-board target refinement: rigid|bend|free|off
    frame_pattern: Optional[str] = None         # regex; group "frame" = frame number in filename
    exclude_views: List[str] = field(default_factory=list)  # "cam:frame[:board]" left out (FR-RIG-034)
    keypoints_pixel_convention: Optional[str] = None  # pixel_center|opencv4_charuco (else file label)
    charuco_detector: str = RIG_CHARUCO_DETECTOR_DEFAULT  # standard|refined|edge (FR-CALIB-012)
    charuco_legacy: bool = True                 # pre-OpenCV-4.7 ChArUco corner pattern
    accuracy_gate: str = "off"
    profile: str = "default"                    # default|production (strict gates, FR-RIG-028)
    uncertainty_gate: str = "warn"              # extrinsic 1-sigma limits: off|warn|refuse
    convergence_gate: str = "warn"              # final BA stage converged: off|warn|refuse
    coverage_gate: str = "warn"                 # per-camera data explained: off|warn|refuse
    min_camera_coverage: float = 0.75           # lowest allowed share of a camera's corners
    max_rotation_sigma_deg: Optional[float] = None
    max_centre_sigma: Optional[float] = None    # scene length units (square_size units)
    reject_outliers: bool = False               # hard-drop board observations > ransac_threshold
    lens_gate: str = "warn"                     # per-camera lens sigma / bounds: off|warn|refuse
    crossval_gate: str = "off"                  # opt-in block-split cross-validation lens check: off|warn|refuse
    max_lens_sigma_px: Optional[float] = None   # lens limit in px (default: noise_bound)
    validate_config: str = ""                   # second session's calib_param.yml: validation
    export_ldc: bool = False                    # write a TI LDC mesh per camera (FR-INTEROP-005)
    ldc_output_size: List[int] = field(default_factory=list)  # [w, h]; empty = camera size
    ldc_downsample_factor: int = 4              # mesh node every 2**n output pixels
    ldc_balance: float = 0.5                    # 0 widest view .. 1 tightest crop
    export_isaac_lut: bool = False              # write an Isaac Sim LUT per camera
    fix_intrinsic_per_camera: List[int] = field(default_factory=list)  # 0/1 per camera; empty: unset
    isaac_lut_texture_size: List[int] = field(default_factory=list)  # [w, h]; empty = camera size
    camera_names: List[str] = field(default_factory=list)  # as configured (empty: folder names)
    display_names: List[str] = field(default_factory=list)  # resolved: one per camera, on every result
    config_warnings: List[str] = field(default_factory=list)
    raw: Dict = field(default_factory=dict)

    @property
    def number_board(self) -> int:
        """Number of calibration boards, i.e. ``len(self.boards)``."""
        return len(self.boards)

    @property
    def held_intrinsics(self):
        """The ``fix_intrinsics`` argument of :func:`~ds_msp.rig.pipeline.calibrate_scenario`:
        the camera ids marked ``1`` in ``fix_intrinsic_per_camera`` when it is set, else the
        ``fix_intrinsic`` bool."""
        if self.fix_intrinsic_per_camera:
            return [c for c, v in enumerate(self.fix_intrinsic_per_camera) if v]
        return self.fix_intrinsic

    def holds(self, cam: int) -> bool:
        """Whether camera ``cam``'s lens is held fixed."""
        if self.fix_intrinsic_per_camera:
            return bool(cam < len(self.fix_intrinsic_per_camera)
                        and self.fix_intrinsic_per_camera[cam])
        return bool(self.fix_intrinsic)


def config_record(cfg: "RigConfig") -> Dict:
    """``dataclasses.asdict(cfg)`` for manifests and result keys, without
    ``fix_intrinsic_per_camera`` when it is unset, so records of runs that do not use it are
    unchanged."""
    import dataclasses

    doc = dataclasses.asdict(cfg)
    if not doc.get("fix_intrinsic_per_camera"):
        doc.pop("fix_intrinsic_per_camera", None)
    return doc


def _resolve(base_dir: str, path: Optional[str]) -> Optional[str]:
    if path is None or str(path).strip() in ("", "None"):
        return None
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base_dir, path))


def _board_specs(fs) -> List[BoardSpec]:
    nb = int(_scalar(fs, "number_board", 1))
    nx = int(_scalar(fs, "number_x_square", 5))
    ny = int(_scalar(fs, "number_y_square", 5))
    ls = float(_scalar(fs, "length_square", 0.04))
    lm = float(_scalar(fs, "length_marker", 0.03))
    sq = float(_scalar(fs, "square_size", 1.0))
    nx_pb, ny_pb = _int_seq(fs, "number_x_square_per_board"), _int_seq(fs, "number_y_square_per_board")
    sq_pb = _int_seq(fs, "square_size_per_board")            # rarely set; falls back to sq
    # DS-MSP keys (MC-Calib boards are always DICT_6X6_1000): one marker dictionary for every
    # board, and optionally one per board.
    dictionary = dictionary_name(_scalar(fs, "charuco_dictionary", "") or None)
    dict_pb = [dictionary_name(d) for d in _str_seq(fs, "charuco_dictionary_per_board")]
    if dict_pb and len(dict_pb) != nb:
        raise ValueError(f"charuco_dictionary_per_board has {len(dict_pb)} entries but "
                         f"number_board is {nb}")
    specs = []
    for b in range(nb):
        specs.append(BoardSpec(
            n_x=nx_pb[b] if b < len(nx_pb) else nx,
            n_y=ny_pb[b] if b < len(ny_pb) else ny,
            length_square=ls, length_marker=lm,
            square_size=float(sq_pb[b]) if b < len(sq_pb) else sq,
            dictionary=dict_pb[b] if dict_pb else dictionary))
    # MC-Calib ``boards_index``: the boards in use are physical boards ``boards_index[k]`` of a
    # larger printed set, whose marker ids start after every lower-indexed board's markers
    # (createCharucoBoards). Earlier boards share the default geometry.
    index = _int_seq(fs, "boards_index")
    if index:
        if len(index) != nb:
            raise ValueError(f"boards_index has {len(index)} entries but number_board is {nb}")
        per_board = (nx * ny) // 2
        for spec, phys in zip(specs, index):
            spec.id_offset = int(phys) * per_board
    return specs


def _camera_models(fs, n_cam: int) -> List[str]:
    """Per-camera model: ``camera_models`` (extension) > ``distortion_per_camera`` > global
    ``distortion_model``. Names are canonicalized through the model registry."""
    names = _str_seq(fs, "camera_models")
    if names:
        if len(names) == 1:
            names = names * n_cam
        return [canonical_name(s) for s in names]
    per = _int_seq(fs, "distortion_per_camera")
    glob = int(_scalar(fs, "distortion_model", _BROWN))
    return [_DIST_TO_MODEL.get(per[c] if c < len(per) else glob, "radtan") for c in range(n_cam)]


#: Keys DS-MSP reads (besides the per-board/per-camera sequences parsed above).
def _length_unit_field(ov, fs) -> str:
    """``length_unit``: the unit square_size is written in (m, cm or mm), or empty."""
    raw = ov["length_unit"] if "length_unit" in ov else _scalar(fs, "length_unit", "")
    v = str(raw or "").strip().lower()
    if v not in ("", "m", "cm", "mm"):
        raise ValueError(f"length_unit must be m, cm or mm, not {v!r}")
    return v


_KNOWN_KEYS = {
    "number_x_square", "number_y_square", "length_square", "length_marker", "number_board",
    "boards_index", "square_size", "number_x_square_per_board", "number_y_square_per_board",
    "square_size_per_board", "distortion_model", "distortion_per_camera", "camera_models",
    "number_camera", "cam_params_path", "fix_intrinsic", "root_path", "cam_prefix",
    "keypoints_path", "ransac_threshold", "number_iterations", "he_approach", "save_path",
    "save_detection", "save_reprojection", "camera_params_file_name", "noise_bound", "verbose",
    "webviewer", "length_unit", "object_path", "report_covariance", "audit_gate", "certify",
    "accuracy_profile_path", "refine_structure", "structure_prior_sigma", "structure_mode",
    "frame_pattern", "keypoints_pixel_convention", "accuracy_gate", "profile",
    "uncertainty_gate", "convergence_gate", "coverage_gate", "min_camera_coverage",
    "max_rotation_sigma_deg", "max_centre_sigma", "reject_outliers",
    "lens_gate", "crossval_gate", "max_lens_sigma_px", "exclude_views", "validate_config",
    "export_ldc", "ldc_output_size", "ldc_downsample_factor", "ldc_balance",
    "export_isaac_lut", "isaac_lut_texture_size", "charuco_detector", "charuco_legacy",
    "camera_names", "charuco_dictionary", "charuco_dictionary_per_board", "board_file",
    "fix_intrinsic_per_camera",
}
#: MC-Calib keys DS-MSP accepts but does not act on, with what happens instead.
_IGNORED_MCCALIB_KEYS = {
    "refine_corner": "ChArUco corners are not re-refined with cornerSubPix",
    "min_perc_pts": "a board observation needs a minimum corner count (6-8), not a visible fraction",
    "quaternion_averaging": "rotations are always averaged with Markley quaternion averaging "
                            "(MC-Calib's quaternion_averaging: 1)",
    "camera_board_poses_index": "per-board pose export is not produced",
    "board_poses_file_name": "per-board pose export is not produced",
    "enable_rigidity_check": "no rigidity check; target refinement is set by structure_mode",
    "rigidity_threshold": "no rigidity check; target refinement is set by structure_mode",
    "resolution_x": "board image size is only used to generate printable boards",
    "resolution_y": "board image size is only used to generate printable boards",
    "resolution_x_per_board": "board image size is only used to generate printable boards",
    "resolution_y_per_board": "board image size is only used to generate printable boards",
}
#: ``profile: production`` defaults for fields the config does not set explicitly.
_PRODUCTION = {"audit_gate": "refuse", "uncertainty_gate": "refuse", "convergence_gate": "refuse",
               "reject_outliers": True, "lens_gate": "refuse"}


def _config_key_warnings(fs, profile: str, overrides: Optional[Dict] = None) -> List[str]:
    """Unknown keys (typos) and MC-Calib keys DS-MSP ignores, in the file and in ``overrides``.
    A production profile refuses unknown keys outright -- a misspelt gate must not silently
    fall back to its default."""
    root = fs.root()
    keys = [k for k in root.keys()] if root is not None and root.isMap() else []
    keys += [k for k in (overrides or {}) if k not in keys]
    out = []
    for k in keys:
        if k in _KNOWN_KEYS:
            continue
        if k in _IGNORED_MCCALIB_KEYS:
            out.append(f"config key {k!r} is accepted for MC-Calib compatibility but ignored: "
                       f"{_IGNORED_MCCALIB_KEYS[k]}")
        elif profile == "production":
            raise ValueError(f"unknown config key {k!r} (profile: production refuses unknown keys)")
        else:
            out.append(f"unknown config key {k!r} is ignored")
    return out


def _explicit(ov: Dict, fs, name: str) -> bool:
    if name in ov:
        return True
    n = fs.getNode(name)
    return n is not None and not n.empty()


#: The board keys a ``board_file`` may set: what ``ds-msp board`` writes in its ``rig`` section.
BOARD_FILE_KEYS = ("number_board", "boards_index", "number_x_square", "number_y_square",
                   "square_size", "length_square", "length_marker", "length_unit",
                   "charuco_legacy", "charuco_dictionary")


def _same(node, value) -> bool:
    """Whether a config file's value is the board file's value."""
    if isinstance(value, (list, tuple)):
        return node.isSeq() and [node.at(i).real() for i in range(node.size())] == \
            [float(v) for v in value]
    if isinstance(value, bool):
        text = node.string().strip().lower() if node.isString() else str(int(node.real()))
        return text in (("true", "1", "yes") if value else ("false", "0", "no"))
    if isinstance(value, (int, float)):
        return not node.isString() and abs(node.real() - float(value)) <= 1e-12 * max(1.0, abs(value))
    return node.isString() and node.string().strip().lower() == str(value).strip().lower()


def _board_file_keys(base: str, fs, ov: Dict) -> Dict:
    """The board keys of ``board_file``: the ``rig`` section of a ``board.yml`` that
    ``ds-msp board`` (or Studio's board designer) wrote, relative to this config. A key the
    config also sets must have the same value; ``--set`` still wins."""
    import yaml

    raw = ov.get("board_file") if "board_file" in ov else _scalar(fs, "board_file", "")
    if not raw:
        return {}
    path = _resolve(base, str(raw))
    try:
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
    except OSError as exc:
        raise ValueError(f"board_file {path}: {exc.strerror or exc}") from None
    section = doc.get("rig") if isinstance(doc, dict) else None
    if not isinstance(section, dict):
        kind = (doc.get("board") or {}).get("type") if isinstance(doc, dict) else None
        raise ValueError(f"board_file {path} has no rig section. ds-msp board writes one for "
                         "ChArUco boards" + (f"; this board is a {kind}, which the rig "
                                             "calibrator does not read yet" if kind else ""))
    out = {}
    for key, value in section.items():
        if key not in BOARD_FILE_KEYS:
            raise ValueError(f"board_file {path}: {key} is not a board key")
        if key in ov:
            continue
        node = fs.getNode(key)
        if node is not None and not node.empty() and not _same(node, value):
            raise ValueError(f"{key} is set in both the config and its board_file {path}, "
                             "with different values; remove it from the config")
        out[key] = ("true" if value else "false") if isinstance(value, bool) else value
    return out


def load_config(config_path: str, overrides: Optional[Dict] = None) -> RigConfig:
    """Parse a ``calib_param.yml`` into a :class:`RigConfig`. ``overrides`` replaces raw
    config values *before* path resolution (e.g. ``{"root_path": "/abs/Images"}``)."""
    base = os.path.dirname(os.path.abspath(config_path))
    fs = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(config_path)
    ov = dict(overrides or {})
    ov = {**_board_file_keys(base, fs, ov), **ov}
    fs = _OverriddenStorage(fs, ov)
    n_cam = int(_scalar(fs, "number_camera", 1))

    def path_key(name, default=None):
        """Resolve config field ``name`` to an absolute path, preferring ``overrides``."""
        if name in ov:
            return _resolve(base, ov[name])
        return _resolve(base, _scalar(fs, name, default))

    cfg = RigConfig(
        boards=_board_specs(fs),
        number_camera=n_cam,
        camera_models=ov.get("camera_models") or _camera_models(fs, n_cam),
        root_path=path_key("root_path", "None"),
        cam_prefix=str(_scalar(fs, "cam_prefix", "Cam_")),
        keypoints_path=path_key("keypoints_path", "None"),
        fix_intrinsic=_bool_field(ov, fs, "fix_intrinsic", 0),
        cam_params_path=path_key("cam_params_path", "None"),
        save_path=path_key("save_path", "None"),
        camera_params_file_name=str(_scalar(fs, "camera_params_file_name", "")),
        save_detection=_bool_field(ov, fs, "save_detection", 0),
        save_reprojection=_bool_field(ov, fs, "save_reprojection", 0),
        ransac_threshold=float(_scalar(fs, "ransac_threshold", 10.0)),
        number_iterations=int(_scalar(fs, "number_iterations", 1000)),
        he_approach=int(_scalar(fs, "he_approach", 0)),
        noise_bound=_noise_bound_field(ov, fs),
        verbose=_bool_field(ov, fs, "verbose", 1),
        webviewer=_bool_field(ov, fs, "webviewer", 0),
        length_unit=_length_unit_field(ov, fs),
        object_path=path_key("object_path", "None"),
        report_covariance=_bool_field(ov, fs, "report_covariance", 0),
        audit_gate=_audit_gate_field(ov, fs),
        certify=_bool_field(ov, fs, "certify", 0),
        accuracy_profile_path=path_key("accuracy_profile_path", "None"),
        refine_structure=_bool_field(ov, fs, "refine_structure", 0),
        structure_prior_sigma=ov.get("structure_prior_sigma", _scalar(fs, "structure_prior_sigma", None)),
        structure_mode=ov.get("structure_mode", _scalar(fs, "structure_mode", None)),
        frame_pattern=ov.get("frame_pattern", _scalar(fs, "frame_pattern", None)) or None,
        exclude_views=_exclude_field(ov, fs),
        charuco_detector=detector_level(
            ov.get("charuco_detector", _scalar(fs, "charuco_detector", None))
            or RIG_CHARUCO_DETECTOR_DEFAULT),
        charuco_legacy=_bool_field(ov, fs, "charuco_legacy", 1),
        keypoints_pixel_convention=ov.get("keypoints_pixel_convention",
                                          _scalar(fs, "keypoints_pixel_convention", None)) or None,
        accuracy_gate=str(ov.get("accuracy_gate", _scalar(fs, "accuracy_gate", "off"))),
        profile=str(ov.get("profile", _scalar(fs, "profile", "default"))),
        uncertainty_gate=str(ov.get("uncertainty_gate", _scalar(fs, "uncertainty_gate", "warn"))),
        convergence_gate=str(ov.get("convergence_gate", _scalar(fs, "convergence_gate", "warn"))),
        coverage_gate=str(ov.get("coverage_gate", _scalar(fs, "coverage_gate", "warn"))),
        min_camera_coverage=float(ov.get("min_camera_coverage",
                                         _scalar(fs, "min_camera_coverage", 0.75))),
        max_rotation_sigma_deg=ov.get("max_rotation_sigma_deg",
                                      _scalar(fs, "max_rotation_sigma_deg", None)),
        max_centre_sigma=ov.get("max_centre_sigma", _scalar(fs, "max_centre_sigma", None)),
        reject_outliers=_bool_field(ov, fs, "reject_outliers", 0),
        lens_gate=str(ov.get("lens_gate", _scalar(fs, "lens_gate", "warn"))),
        crossval_gate=str(ov.get("crossval_gate", _scalar(fs, "crossval_gate", "off"))),
        max_lens_sigma_px=ov.get("max_lens_sigma_px", _scalar(fs, "max_lens_sigma_px", None)),
        validate_config=str(ov.get("validate_config", _scalar(fs, "validate_config", "")) or ""),
        export_ldc=_bool_field(ov, fs, "export_ldc", 0),
        ldc_output_size=_size_field(ov, fs, "ldc_output_size"),
        ldc_downsample_factor=int(float(ov.get("ldc_downsample_factor",
                                               _scalar(fs, "ldc_downsample_factor", 4)))),
        ldc_balance=float(ov.get("ldc_balance", _scalar(fs, "ldc_balance", 0.5))),
        export_isaac_lut=_bool_field(ov, fs, "export_isaac_lut", 0),
        isaac_lut_texture_size=_size_field(ov, fs, "isaac_lut_texture_size"),
        raw={"path": config_path},
    )
    if cfg.profile not in ("default", "production"):
        raise ValueError(f"profile must be default or production, got {cfg.profile!r}")
    cfg.config_warnings = _config_key_warnings(fs, cfg.profile, ov)
    cfg.fix_intrinsic_per_camera = _fix_per_camera_field(ov, fs, n_cam)
    cfg.display_names = _camera_names_field(ov, fs, cfg)
    if cfg.fix_intrinsic and cfg.fix_intrinsic_per_camera and not all(cfg.fix_intrinsic_per_camera):
        free = [cfg.display_names[c] for c, v in enumerate(cfg.fix_intrinsic_per_camera) if not v]
        raise ValueError(f"fix_intrinsic: true holds every lens, but fix_intrinsic_per_camera "
                         f"marks {', '.join(free)} as estimated; set fix_intrinsic: false to "
                         f"hold only the cameras marked 1")
    from .exclude import describe, parse_exclusions        # cameras may be given by name
    cfg.exclude_views = describe(parse_exclusions(cfg.exclude_views, cfg.display_names))
    if ov.get("camera_names") or _str_seq(fs, "camera_names"):    # named explicitly
        cfg.camera_names = list(cfg.display_names)
    if cfg.profile == "production":
        for name, value in _PRODUCTION.items():
            if not _explicit(ov, fs, name):
                setattr(cfg, name, value)
    fs.release()
    for w in cfg.config_warnings:
        warnings.warn(w, UserWarning, stacklevel=2)
    if cfg.webviewer:                       # explicit `webviewer: true`; the default is false
        warnings.warn(f"webviewer: {VIEW_REMOVED}", FutureWarning, stacklevel=2)
    for name in ("max_rotation_sigma_deg", "max_centre_sigma", "max_lens_sigma_px"):
        v = getattr(cfg, name)
        if v is not None:
            v = float(v)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be positive")
            setattr(cfg, name, v)
    if cfg.validate_config and cfg.uncertainty_gate == "off":
        # validation compares poses under each session's covariance: it needs one
        cfg.uncertainty_gate = "warn"
    if cfg.uncertainty_gate not in ("off", "warn", "refuse"):
        raise ValueError("uncertainty_gate must be off, warn or refuse")
    if cfg.convergence_gate not in ("off", "warn", "refuse"):
        raise ValueError("convergence_gate must be off, warn or refuse")
    if cfg.coverage_gate not in ("off", "warn", "refuse"):
        raise ValueError("coverage_gate must be off, warn or refuse")
    for name in ("lens_gate", "crossval_gate"):
        if getattr(cfg, name) not in ("off", "warn", "refuse"):
            raise ValueError(f"{name} must be off, warn or refuse")
    if not 0.0 <= cfg.min_camera_coverage <= 1.0:
        raise ValueError("min_camera_coverage must be between 0 and 1")
    if cfg.uncertainty_gate == "refuse" and (cfg.max_rotation_sigma_deg is None
                                             or cfg.max_centre_sigma is None):
        raise ValueError("uncertainty_gate: refuse (and profile: production) needs "
                         "max_rotation_sigma_deg and max_centre_sigma")
    cfg.structure_mode = resolve_structure_mode(cfg.structure_mode, cfg.refine_structure)
    if cfg.structure_prior_sigma is not None:
        cfg.structure_prior_sigma = float(cfg.structure_prior_sigma)
        if not np.isfinite(cfg.structure_prior_sigma) or cfg.structure_prior_sigma <= 0:
            raise ValueError("structure_prior_sigma must be positive in target length units")
    if cfg.accuracy_gate not in ("off", "refuse"):
        raise ValueError("accuracy_gate must be off or refuse")
    if not 0 <= cfg.ldc_downsample_factor <= 7:
        raise ValueError("ldc_downsample_factor must be between 0 and 7")
    if not 0.0 <= cfg.ldc_balance <= 1.0:
        raise ValueError("ldc_balance must be between 0 and 1")
    if (cfg.export_ldc or cfg.export_isaac_lut) and not cfg.save_path:
        raise ValueError("export_ldc and export_isaac_lut write into save_path; set save_path")
    return cfg


def _try_load_object(cfg: RigConfig):
    """Return a pre-built fused object if one is explicitly requested (``object_path``, or a
    ``calibrated_objects_data.yml`` next to ``keypoints_path``), else ``None`` so the fused
    multi-board geometry is reconstructed fresh from the detections
    (:func:`rig.reconstruct.reconstruct_object`).

    Deliberately does **not** also check ``save_path`` -- that directory is this run's own
    *output* location, and a prior run (of this config or any other with the same
    ``save_path``) leaves a ``calibrated_objects_data.yml`` there as a side effect. Treating
    it as an implicit cache made ``object_path: None`` / ``keypoints_path: None`` (an explicit
    "reconstruct from scratch" declaration) silently non-reproducible: the same config would
    warm-start from whatever happened to already be sitting in ``save_path`` and skip
    reconstruction entirely, with no indication in the config or the run's output that this
    happened. Reuse is opt-in only, via ``object_path``/``keypoints_path`` -- see
    the "Reusing detections" pattern in the rig config reference.
    """
    for cand in (cfg.object_path,
                 os.path.join(os.path.dirname(cfg.keypoints_path or ""), "calibrated_objects_data.yml")
                 if cfg.keypoints_path else None):
        if cand and os.path.exists(cand):
            if cand != cfg.object_path:
                # Easy to trigger by pointing at an earlier run's output, and it changes the result.
                _warn(f"using the target in {cand} found next to keypoints_path; reconstruction is "
                      f"skipped. Set object_path or move the keypoints to reconstruct from them.")
            return _load_object(cand)
    return None


def _detect_obs(cfg: RigConfig, obj, *, animator=None):
    """Object observations from a known object — keypoints if given, else raw images."""
    if cfg.keypoints_path:
        return _obs_from_keypoints(cfg, obj)
    if cfg.root_path:
        cam_ids = list(range(cfg.number_camera))
        progress_cb = _compose_progress(cfg, animator)
        return detect_rig(cfg.root_path, cam_ids, cfg.boards, obj,
                          cam_prefix=cfg.cam_prefix, min_corners=8, progress_cb=progress_cb,
                          frame_pattern=cfg.frame_pattern, detector=cfg.charuco_detector,
                          legacy=cfg.charuco_legacy)
    raise ValueError("config has neither keypoints_path nor root_path")


def _detect_progress_printer():
    """A ``detect_rig`` ``progress_cb`` that live-updates one terminal line per image —
    the per-image OpenCV detection pass otherwise runs silently for minutes on a large
    image set (the #1 source of "the script tells the user nothing")."""
    from .report import end_live, live_line

    def cb(cam_id: int, i: int, n: int, path: str) -> None:
        """``detect_rig`` progress callback: overwrite one live terminal line."""
        live_line(f"[detect] cam {cam_id}: {i}/{n}  {os.path.basename(path)}",
                  force=i in (1, n))
        if i == n:
            end_live()
    return cb


def _compose_progress(cfg: RigConfig, animator):
    """Combine the terminal detect-progress printer with the progress receiver's own
    ``detect_progress`` (if one is given) into one ``progress_cb`` — both should see
    every image as it completes, not just one or the other."""
    cbs = []
    if cfg.verbose:
        cbs.append(_detect_progress_printer())
    if animator is not None:
        cbs.append(animator.detect_progress)
    if not cbs:
        return None
    if len(cbs) == 1:
        return cbs[0]

    def cb(cam_id: int, i: int, n: int, path: str) -> None:
        """``detect_rig`` progress callback: fan out to every combined callback."""
        for c in cbs:
            c(cam_id, i, n, path)
    return cb


def _reconstruct(cfg: RigConfig, *, animator=None, exclude: Optional[set] = None):
    """Reconstruct the multi-board object(s) from raw detections, then map observations onto
    them — MC-Calib's ``calibrate3DObjects`` (no pre-built object file needed).

    Returns **every** covisibility component (``List[Object3D]``), not just the largest: boards
    that are never co-observed form separate objects, later fused by the multi-object merge
    stage (MC-Calib ``merge3DObjects``) instead of being dropped — this is what lets a
    non-overlapping rig (each camera sees a different board) calibrate.

    When ``cam_params_path`` is given, boards are resected with each camera's **native model**
    (built from the provided intrinsics) so a wide-FOV fisheye is reconstructed correctly — the
    default Brown bootstrap cannot model it and corrupts the fused geometry."""
    from .reconstruct import reconstruct_objects_from_images, reconstruct_objects_from_keypoints

    init_models = None
    if cfg.cam_params_path and os.path.exists(cfg.cam_params_path):
        cams = _load_cameras(cfg.cam_params_path)[0]
        init_models = {c: _source_model(cams[c]) for c in range(cfg.number_camera)
                       if c in cams and cams[c].K is not None}
    # The configured lens of each camera, so boards are resected with it and not with a pinhole.
    model_spec = {c: cfg.camera_models[c] if c < len(cfg.camera_models) else cfg.camera_models[-1]
                  for c in range(cfg.number_camera)}
    if cfg.keypoints_path:
        objects, obs, img_size = reconstruct_objects_from_keypoints(
            cfg.keypoints_path, cfg.boards, init_models=init_models,
            pixel_convention=cfg.keypoints_pixel_convention, model_spec=model_spec,
            exclude=exclude)
    elif cfg.root_path:
        cam_ids = list(range(cfg.number_camera))
        progress_cb = _compose_progress(cfg, animator)
        objects, obs, img_size = reconstruct_objects_from_images(
            cfg.root_path, cam_ids, cfg.boards, cam_prefix=cfg.cam_prefix,
            init_models=init_models, progress_cb=progress_cb, frame_pattern=cfg.frame_pattern,
            model_spec=model_spec, exclude=exclude, detector=cfg.charuco_detector,
            legacy=cfg.charuco_legacy)
    else:
        raise ValueError("config has neither keypoints_path nor root_path")
    return objects, obs, img_size


def _obs_from_keypoints(cfg: RigConfig, obj):
    per_cam, img_size = _load_detections(cfg.keypoints_path, obj, include_covariances=True,
                                         pixel_convention=cfg.keypoints_pixel_convention)
    obs: List[ObjectObs] = []
    for cam_id, frames in per_cam.items():
        for frame_id, (rows, uvs, cov) in frames.items():
            if rows:
                obs.append(ObjectObs(cam_id=cam_id, frame_id=frame_id, object_id=0,
                                     point_rows=np.array(rows, int),
                                     pts_2d=np.array(uvs, float), pixel_covariances=cov))
    return obs, img_size


def _gt_and_mccalib(cfg: RigConfig):
    """Best-effort GroundTruth.yml / calibrated_cameras for metrics; empty if absent."""
    anchor = cfg.root_path or cfg.keypoints_path or cfg.save_path or ""
    scn_dir = anchor
    for _ in range(3):                              # walk up to the scenario root
        scn_dir = os.path.dirname(scn_dir.rstrip("/"))
        if os.path.exists(os.path.join(scn_dir, "GroundTruth.yml")):
            break
    gt_path = os.path.join(scn_dir, "GroundTruth.yml")
    gt = _load_groundtruth(gt_path) if os.path.exists(gt_path) else {}
    mc_path = os.path.join(scn_dir, "Results", "calibrated_cameras_data.yml")
    mccalib = _load_cameras(mc_path)[0] if os.path.exists(mc_path) else {}
    return gt, mccalib


def _no_board_message(cfg: RigConfig) -> str:
    """What to check when detection found the board in no image at all."""
    sizes = ", ".join(f"{b.n_x} x {b.n_y}" for b in cfg.boards[:4])
    source = (f"the keypoints file {cfg.keypoints_path}" if cfg.keypoints_path
              else f"any image under {cfg.root_path} (camera folders {cfg.cam_prefix}001, ...)")
    return (f"the calibration board was not found in {source}. Check the board description "
            f"(number_x_square x number_y_square = {sizes} squares, {cfg.number_board} board"
            f"{'s' if cfg.number_board != 1 else ''}): "
            f"it must match the printed target, a ChArUco board with "
            f"{' or '.join(sorted({dictionary_name(getattr(b, 'dictionary', None)) for b in cfg.boards}))} markers "
            "(charuco_dictionary)")


#: Note printed when a config or the CLI still asks for the removed live 3D view.
VIEW_REMOVED = "the live 3D view was removed; this setting is ignored"


def _warn(msg: str) -> None:
    print(f"[ds-msp][rig] WARNING: {msg}", file=sys.stderr)


def _resolve_init_intrinsics(cfg: RigConfig, cam_ids: List[int], spec: Dict[int, str],
                             img_size: Dict[int, tuple]):
    """Turn ``cam_params_path`` (if any) into ``(init_cameras, init_K)`` for the BA, enforcing the
    intrinsics policy:

    * **No intrinsics file** — ``fix_intrinsic=true`` is an error (nothing to hold fixed);
      otherwise every camera initializes from scratch (front-end estimate, MC-Calib-style with
      DS-MSP's wider model set), returning ``(None, None)``.
    * **Intrinsics given** — each camera's stored model is read from the file (explicit
      ``camera_model``/``distortion_type``, else inferred from the distortion length). For every
      camera:

      - *missing from the file* — error if ``fix_intrinsic`` (the intrinsics it must hold are
        absent); otherwise that camera initializes from scratch.
      - *model matches the config's chosen model* — built natively and used as-is.
      - *model differs from the config's chosen model* — error if ``fix_intrinsic`` (you cannot
        hold a camera fixed in a model it was not provided in); otherwise a WARNING is shown and
        the same physical lens is carried into the chosen model via the ``convert()`` identity
        (unproject a pixel grid through the provided model, fit the chosen model to the identical
        ray↔pixel pairs) so the BA still starts from the real lens.

    With ``fix_intrinsic_per_camera`` the errors above apply to the cameras it marks ``1``
    (held) only; every other camera follows the ``fix_intrinsic=false`` rules.
    """
    per = getattr(cfg, "fix_intrinsic_per_camera", None) or []
    held = [c for c, v in enumerate(per) if v]
    names = list(getattr(cfg, "display_names", None) or [])

    def name(c: int) -> str:
        return names[c] if c < len(names) else str(c)

    if not (cfg.cam_params_path and os.path.exists(cfg.cam_params_path)):
        if cfg.fix_intrinsic:
            raise FileNotFoundError(
                "fix_intrinsic=true needs cam_params_path with initial intrinsics for every camera")
        if held:
            raise FileNotFoundError(
                "fix_intrinsic_per_camera holds the lenses of "
                f"{', '.join(name(c) for c in held)}: it needs cam_params_path with their intrinsics")
        return None, None

    cams = _load_cameras(cfg.cam_params_path)[0]
    init_K: Dict[int, np.ndarray] = {}
    init_cameras: Dict[int, object] = {}
    for c in cam_ids:
        cam = cams.get(c)
        strict = bool(cfg.fix_intrinsic) or c in held     # this camera's lens is held
        if cam is None or cam.K is None:
            if cfg.fix_intrinsic:
                raise ValueError(
                    f"fix_intrinsic=true but camera {c} has no intrinsics in {cfg.cam_params_path}")
            if strict:
                raise ValueError(
                    f"fix_intrinsic_per_camera holds camera {name(c)}, but it has no intrinsics "
                    f"in {cfg.cam_params_path}")
            _warn(f"camera {c}: no intrinsics in {os.path.basename(cfg.cam_params_path)}; "
                  f"initializing '{spec[c]}' from scratch")
            continue
        provided = _provided_model_name(cam)
        chosen = canonical_name(spec[c])
        if provided != chosen:
            if strict and not cfg.fix_intrinsic:
                raise ValueError(
                    f"camera {name(c)}: config selects '{chosen}' but provided intrinsics are "
                    f"'{provided}'. fix_intrinsic_per_camera holds this lens, so the model must "
                    f"match: set camera_models[{c}]='{provided}', or mark it 0 to convert+refine "
                    f"into '{chosen}'.")
            if cfg.fix_intrinsic:
                raise ValueError(
                    f"camera {c}: config selects '{chosen}' but provided intrinsics are '{provided}'. "
                    f"With fix_intrinsic=true the model must match — set camera_models[{c}]='{provided}' "
                    f"to hold them fixed, or set fix_intrinsic=false to convert+refine into '{chosen}'.")
            _warn(f"camera {c}: config selects '{chosen}' but provided intrinsics are '{provided}'. "
                  f"Using convert() to seed '{chosen}' from the '{provided}' lens, then refining "
                  f"it in the bundle adjustment.")
        init_K[c] = cam.K
        init_cameras[c] = _init_model(cam, chosen, img_size[c])
    return (init_cameras or None), (init_K or None)


def calibrate_from_config(config_path: str, overrides: Optional[Dict] = None, *,
                          progress_path: Optional[str] = None,
                          bridge_graph: str = "legacy") -> Dict:
    """Run the full rig calibration from one MC-Calib ``calib_param.yml``.

    Detects ChArUco corners from ``root_path`` (or loads ``keypoints_path``), builds the
    per-camera model map, optimizes extrinsics-only (``fix_intrinsic=true``) or
    intrinsics+extrinsics, and writes MC-Calib-format results to ``save_path``. Returns the
    :func:`~ds_msp.rig.pipeline.calibrate_scenario` result dict plus the parsed ``config``.
    ``progress_path`` also appends progress as JSON lines to that file
    (:class:`ds_msp.rig.progress.ProgressLog`); it only listens and does not affect the result.
    ``bridge_graph="strict"`` refuses a camera group whose cameras are not joined to the
    reference by validated rigid bridges (:mod:`ds_msp.rig.bridge_graph`); it needs a new
    ``save_path`` so a refusal never overwrites earlier results.

    Raises :class:`ds_msp.io.results_ledger.ResultExists` before any work when ``save_path``
    already holds a result: a result is never replaced.
    """
    cfg = load_config(config_path, overrides)
    from ..io.results_ledger import check_free
    check_free(cfg.save_path, "rig")                 # a result is never replaced
    if bridge_graph not in ("legacy", "strict"):
        raise ValueError("bridge_graph must be legacy or strict")
    if bridge_graph == "strict" and cfg.save_path:
        try:
            os.makedirs(cfg.save_path, exist_ok=False)
        except FileExistsError:
            raise ValueError("strict camera-group calibration needs a new save_path") from None
    bridge_opt = {"bridge_graph": bridge_graph} if bridge_graph != "legacy" else {}

    # Progress receiver for the whole run (detection, stages, solver iterations, overlays):
    # the --progress-file log, or a no-op. Terminal progress is printed separately (verbose).
    from .progress import NullProgress, ProgressLog
    animator = ProgressLog(progress_path) if progress_path else NullProgress()

    from .camera_names import frame_labels, recorded_frame_names
    from .exclude import (describe, describe_named, drop_object_obs, name_recorded_frames,
                          parse_exclusions)

    exclude = parse_exclusions(cfg.exclude_views,                       # views left out
                               getattr(cfg, "display_names", None))
    exclude = name_recorded_frames(exclude, recorded_frame_names(getattr(cfg, "keypoints_path", None)))
    unmatched = set(exclude)
    if cfg.number_board == 1:
        obj = single_board_object(cfg.boards[0])
        object_obs, img_size = _detect_obs(cfg, obj, animator=animator)
        objects = [obj]
    else:
        obj = _try_load_object(cfg)
        if obj is not None:                         # pre-built fused object: fast path
            object_obs, img_size = _detect_obs(cfg, obj, animator=animator)
            objects = [obj]
        else:                                       # reconstruct the object(s) (MC-Calib
            from .reconstruct import NoBoardDetected
            try:
                objects, object_obs, img_size = _reconstruct(      # calibrate3DObjects)
                    cfg, animator=animator, exclude=unmatched)     # removes what it matched
            except NoBoardDetected:
                raise ValueError(_no_board_message(cfg)) from None
            obj = objects[0]                        # primary (largest) object for the Scenario
    if not object_obs and not exclude:
        raise ValueError(_no_board_message(cfg))
    if unmatched:                                   # paths that built their observations whole
        object_obs, used = drop_object_obs(object_obs, {o.object_id: o for o in objects}, unmatched)
        unmatched -= used
    names = list(getattr(cfg, "display_names", None) or [])
    for key in describe_named(unmatched, names):
        _warn(f"exclude_views entry {key} matches no view of the target; nothing was left out for it")
    if exclude:
        if not object_obs:
            raise ValueError("exclude_views leaves no view of the target to calibrate from")
        n_left = len(exclude) - len(unmatched)
        if cfg.verbose and n_left:                  # none matched: the warnings above say so
            words = "view or board" if n_left == 1 else "views or boards"
            frames = (frame_labels(object_obs, getattr(cfg, "root_path", None))
                      or recorded_frame_names(getattr(cfg, "keypoints_path", None)))
            print(f"[exclude] left out {n_left} {words}: "
                  f"{', '.join(describe_named(exclude - unmatched, names, frames))}")
    seen = {o.cam_id for o in object_obs}
    for c in range(cfg.number_camera):
        if c not in seen:
            _warn(f"camera {cfg.display_names[c]} ({cfg.cam_prefix}{c + 1:03d}): the board was not found in any of "
                  f"its images; this camera is left out of the result")
    animator.bind_scene(obj, object_obs)

    cam_ids = sorted({o.cam_id for o in object_obs})
    spec = {c: cfg.camera_models[c] if c < len(cfg.camera_models) else cfg.camera_models[-1]
            for c in cam_ids}

    # Initial intrinsics from cam_params_path (MC-Calib's intrinsic init), with the policy in
    # _resolve_init_intrinsics: native when the provided model matches the chosen one, convert()
    # (+warning) when it differs and intrinsics are being refined, and a hard error when
    # fix_intrinsic demands an intrinsic that is absent or of the wrong model. The file also
    # seeds each camera's focal / principal point (init_K) so a strong-fisheye / mixed-resolution
    # rig starts in the right basin even when intrinsics are refined.
    init_cameras, init_K = _resolve_init_intrinsics(cfg, cam_ids, spec, img_size)

    gt, mccalib = _gt_and_mccalib(cfg)
    accuracy_profile = (load_accuracy_profile(cfg.accuracy_profile_path)
                        if cfg.accuracy_profile_path else None)
    scn = Scenario(name=os.path.basename(os.path.dirname(config_path)) or "rig", object=obj,
                   object_obs=object_obs, cam_ids=cam_ids, img_size=img_size,
                   gt=gt, mccalib=mccalib, mccalib_rms={},
                   camera_names=dict(enumerate(cfg.display_names)),
                   frame_names=(frame_labels(object_obs, cfg.root_path)
                                or recorded_frame_names(cfg.keypoints_path)))
    image_root = cfg.root_path if (cfg.save_reprojection and cfg.root_path) else None
    from .pipeline import CalibrationRefused
    try:
        res = calibrate_scenario(scn, spec, fix_intrinsics=cfg.held_intrinsics,
                                 init_cameras=init_cameras, init_K=init_K, save_dir=cfg.save_path,
                                 camera_params_file_name=cfg.camera_params_file_name,
                                 image_root=image_root, cam_prefix=cfg.cam_prefix,
                                 he_approach=cfg.he_approach,
                                 structure_mode=cfg.structure_mode,
                                 structure_prior_sigma=cfg.structure_prior_sigma,
                                 noise_bound=cfg.noise_bound, verbose=cfg.verbose,
                                 on_iter=animator, objects=objects,
                                 report_covariance=cfg.report_covariance,
                                 audit_gate=cfg.audit_gate, accuracy_gate=cfg.accuracy_gate, certify=cfg.certify,
                                 accuracy_profile=accuracy_profile,
                                 reproj_gate_px=cfg.ransac_threshold if cfg.reject_outliers else None,
                                 uncertainty_gate=cfg.uncertainty_gate,
                                 convergence_gate=cfg.convergence_gate,
                                 coverage_gate=cfg.coverage_gate,
                                 min_camera_coverage=cfg.min_camera_coverage,
                                 max_rotation_sigma_deg=cfg.max_rotation_sigma_deg,
                                 max_centre_sigma=cfg.max_centre_sigma,
                                 config_warnings=cfg.config_warnings, profile=cfg.profile,
                                 excluded_views=describe(exclude - unmatched),
                                 lens_gate=cfg.lens_gate, crossval_gate=cfg.crossval_gate,
                                 max_lens_sigma_px=cfg.max_lens_sigma_px, **bridge_opt)
    except CalibrationRefused as exc:
        res = exc.result
        res["refused"] = exc.reasons
    # NB: gross mis-detections are handled by *down-weighting* (GNC-TLS / Cauchy in the BA) plus
    # *robust reporting* (report.py's inlier_rms / n_gross note), NOT by hard-dropping — the
    # estimate is unchanged whether a blunder is dropped or down-weighted (verified: identical
    # intrinsics, extrinsic within 0.1deg/3.5mm), so we keep every observation and report the
    # robust picture, honouring the "down-weight, don't drop" philosophy. The hard-drop path
    # (``calibrate_rig(reproj_gate_px=cfg.ransac_threshold)``) remains available for callers
    # wanting MC-Calib's ``ransac_threshold`` rejection semantics explicitly.
    res["scenario"] = scn                           # its camera names label every result file
    animator.finish(res["rig"], rms=res["metrics"]["max_rms_px"])
    if (cfg.export_ldc or cfg.export_isaac_lut) and not res.get("refused"):
        res.setdefault("paths", {}).update(write_exports(res["rig"], cfg))
    if cfg.save_path and not res.get("refused"):
        # Kept out of ``paths`` (the manifest outputs): each record carries its creation time,
        # so it would never hash the same in a repeated run.
        res["intrinsics_records"] = write_intrinsics_records(
            res["rig"], object_obs, cfg, lens=res.get("lens"), crossval=res.get("crossval"))
    missing = [c for c in range(cfg.number_camera) if c not in seen]
    if missing and res.get("decision") is not None:
        from .decision import add_missing_cameras
        res["decision"] = add_missing_cameras(res["decision"], missing)
        res["missing_cameras"] = missing
        _rewrite_acceptance(res)
    if cfg.validate_config and not res.get("refused"):
        _validate_on_second_session(cfg, res, bridge_graph)
    res["config"] = cfg
    res["scenario"] = scn
    # Preserve the pre-optimization target geometry for the run manifest.  The calibrated rig may
    # hold a structure-refined copy; provenance must identify the prior/input, not only the result.
    res["input_objects"] = objects
    return res


def _validate_on_second_session(cfg: RigConfig, res: Dict, bridge_graph: str) -> None:
    """Solve the second capture named by ``validate_config`` with this run's lenses held fixed
    (its ``calibrated_cameras_data.yml`` as ``cam_params_path``) and compare every camera's pose
    with :func:`ds_msp.rig.validate.compare_sessions`; the result joins the decision and the
    acceptance file. The check run writes its own outputs under ``<save_path>/validation/``."""
    from .decision import add_validation
    from .validate import compare_sessions

    if not cfg.save_path:
        raise ValueError("validate_config needs a save_path (the check reuses this run's lenses)")
    lenses = os.path.join(cfg.save_path, "calibrated_cameras_data.yml")
    sub = os.path.join(cfg.save_path, "validation") + os.sep
    check = calibrate_from_config(cfg.validate_config, {
        "cam_params_path": lenses, "fix_intrinsic": "true", "fix_intrinsic_per_camera": "",
        "save_path": sub,
        "validate_config": "", "audit_gate": "off", "lens_gate": "off",
        "crossval_gate": "off", "uncertainty_gate": "warn", "profile": "default",
        "verbose": "true" if cfg.verbose else "false",
        "camera_models": [res["models"][c] for c in sorted(res["models"])]},
        bridge_graph=bridge_graph)
    pairs_main = ((res.get("uncertainty") or {}).get("pairs")) or {}
    pairs_check = ((check.get("uncertainty") or {}).get("pairs")) or {}
    ncl = [u.get("n_frame_clusters") for u in (res.get("uncertainty") or {},
                                              check.get("uncertainty") or {})]
    ncl = min(n for n in ncl if n) if all(ncl) else None
    val = compare_sessions(res["rig"].T_c_g, pairs_main, check["rig"].T_c_g, pairs_check,
                           res["rig"].ref_cam_id, n_clusters=ncl, cams=list(res["rig"].T_c_g))
    val["config"] = os.path.basename(cfg.validate_config)
    val["second_session_decision"] = (check.get("decision") or {}).get("decision")
    res["validation"] = val
    if res.get("decision") is not None:
        res["decision"] = add_validation(res["decision"], val)
    acc = res.get("acceptance")
    if acc is not None:
        acc["validation"] = val
    _rewrite_acceptance(res)


def _rewrite_acceptance(res: Dict) -> None:
    """Store the (updated) decision in the acceptance file already written by the pipeline."""
    import json as _json

    acc = res.get("acceptance")
    if acc is None:
        return
    acc["decision"] = res.get("decision")
    path = (res.get("paths") or {}).get("acceptance")
    if path:
        from .pipeline import _json_default, _strict_json
        from .pipeline import acceptance_document
        with open(path, "w") as f:
            f.write(_json.dumps(_strict_json(acceptance_document(acc, res.get("scenario"))),
                                indent=2, allow_nan=False,
                                default=_json_default) + "\n")



def _camera_images(cfg: RigConfig, cam: int, object_obs) -> List[str]:
    """The image files a camera was calibrated from: its folder under ``root_path``, else the
    images its observations name (none for a run from saved keypoints)."""
    if cfg.root_path:
        d = os.path.join(cfg.root_path, f"{cfg.cam_prefix}{cam + 1:03d}")
        if os.path.isdir(d):
            from ..detect.photo_set import split_folder
            return split_folder(d)[0]
    return sorted({o.image_path for o in object_obs
                   if o.cam_id == cam and getattr(o, "image_path", None)})


def _camera_quality(cam: int, lens: Optional[Dict], crossval: Optional[Dict]) -> Optional[Dict]:
    """The record's ``heldout`` block for one camera: the block-split cross-validation (the
    held-out check; ``passed`` is its verdict) and the lens-uncertainty check (median, widened
    median and p95 sigma), when the run made them. ``passed`` stays ``None`` without a
    cross-validation, so the record is ``provisional``."""
    key = str(cam)
    lens_row = (lens or {}).get("cameras", {}).get(key)
    cv_row = (crossval or {}).get("cameras", {}).get(key) if crossval and \
        crossval.get("applicable") else None
    if lens_row is None and cv_row is None:
        return None
    out: Dict = {"passed": bool(cv_row["ok"]) if cv_row and cv_row.get("applicable") else None}
    if cv_row is not None:
        out["crossval"] = {"method": crossval.get("method"), "limit_px": crossval.get("limit_px"),
                           **{k: cv_row.get(k) for k in ("ok", "error_estimate_px",
                                                         "diff_median_observed_px",
                                                         "diff_p95_observed_px")}}
    if lens_row is not None:
        out["lens_check"] = {"limit_px": lens.get("limit_px"),
                             **{k: lens_row.get(k) for k in ("ok", "frames", "sigma_median_px",
                                                             "sigma_median_widened_px",
                                                             "sigma_p95_px", "reasons")}}
    return out


def _named_files(cfg: RigConfig) -> Dict[int, str]:
    """Per-camera file name stems from the user's camera names; empty when the cameras are
    just the MC-Calib folders ``Cam_001``..., whose files keep their established names."""
    from .camera_names import file_stems, is_default

    names = dict(enumerate(cfg.display_names))
    return {} if is_default(names, cfg.cam_prefix) else file_stems(names)


def write_intrinsics_records(rig, object_obs, cfg: RigConfig, *, lens: Optional[Dict] = None,
                             crossval: Optional[Dict] = None) -> Dict[str, str]:
    """One ``intrinsics.json`` (``ds_msp.intrinsics.v1``, FR-CALIB-011) per calibrated camera
    in ``<save_path>/intrinsics/<camera name>.intrinsics.json``: the lens, that
    camera's reprojection statistics, the lens checks (``heldout``), the board and detector
    settings, and the SHA-256 of that camera's images. Returns ``{"intrinsics_camera_<i>":
    path}``."""
    from dataclasses import asdict

    from ..io.intrinsics_record import IntrinsicsRecord, source_commit, write_intrinsics_record
    from .report import camera_and_overall_stats

    per_cam, _ = camera_and_overall_stats(rig, object_obs)
    frames: Dict[int, set] = {}
    for o in object_obs:
        frames.setdefault(o.cam_id, set()).add(o.frame_id)
    board = {"type": "charuco", "boards": [asdict(b) for b in cfg.boards]}
    detector = {"charuco_detector": cfg.charuco_detector, "legacy": bool(cfg.charuco_legacy)}
    commit = source_commit()
    out_dir = os.path.join(cfg.save_path, "intrinsics")
    stems = _named_files(cfg)
    paths: Dict[str, str] = {}
    for c in sorted(rig.cameras):
        st = per_cam.get(c)
        if st is None or st.n == 0:
            continue
        stats = {"mean_px": st.mean, "median_px": st.median, "p95_px": st.p95,
                 "rms_px": st.rms, "n_frames": len(frames.get(c, ())), "n_corners": st.n}
        w, h = (int(v) for v in rig.img_size[c])
        record = IntrinsicsRecord.from_model(
            rig.cameras[c], w, h, stats=stats, board=board, detector=detector,
            heldout=_camera_quality(c, lens, crossval),
            images=_camera_images(cfg, c, object_obs), source_commit=commit)
        path = os.path.join(out_dir, f"{stems.get(c, cfg.cam_prefix + format(c + 1, '03d'))}.intrinsics.json")
        paths[f"intrinsics_camera_{c}"] = str(write_intrinsics_record(record, path))
    return paths


def write_exports(rig, cfg: RigConfig) -> Dict[str, str]:
    """Write the LDC meshes and Isaac Sim LUTs a config asks for, one per calibrated camera,
    named after the camera (:mod:`ds_msp.rig.camera_names`), into ``save_path`` (:func:`ds_msp.exports.write_exports`). A camera
    whose export fails is reported and skipped; the calibration itself stands."""
    from ..exports import ExportCamera, LdcSettings, LutSettings
    from ..exports import write_exports as _write

    source_file = cfg.camera_params_file_name or "calibrated_cameras_data.yml"
    stems = _named_files(cfg)
    cameras = [
        ExportCamera(stems.get(c, f"camera_{c}"), rig.cameras[c], tuple(int(v) for v in rig.img_size[c]),
                     {"file": source_file, "format": "mccalib", "camera": f"camera_{c}"})
        for c in sorted(rig.cameras)
    ]
    ldc = LdcSettings(tuple(cfg.ldc_output_size), cfg.ldc_downsample_factor,
                      cfg.ldc_balance) if cfg.export_ldc else None
    lut = LutSettings(tuple(cfg.isaac_lut_texture_size)) if cfg.export_isaac_lut else None
    return _write(cameras, cfg.save_path, ldc=ldc, lut=lut, overwrite=True)
