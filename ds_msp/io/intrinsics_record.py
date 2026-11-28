"""The saved lens record ``intrinsics.json`` (schema ``ds_msp.intrinsics.v1``, ADR-0038).

One record holds one calibrated lens: the model and its parameters in the model class's
``param_names`` order, the image size, the board and detector settings that produced it, the
reprojection statistics, an optional held-out check, and provenance (DS-MSP version, source
commit when known, creation time, SHA-256 of every image used). ``status`` is ``validated``
only when a held-out check passed; otherwise it is ``provisional``.

``ds-msp-calibrate`` writes one beside its camchain, every rig run writes one per camera, and
:func:`ds_msp.io.camera_file.load_calibration` reads it like any other calibration file.
Changing the layout needs a new schema id.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from ..core.contracts import CameraModel
from ..models.registry import canonical_name, model_class

SCHEMA = "ds_msp.intrinsics.v1"
STATUSES = ("provisional", "validated")
FILE_NAME = "intrinsics.json"
STAT_KEYS = ("mean_px", "median_px", "p95_px", "rms_px", "n_frames", "n_corners")


@dataclass
class IntrinsicsRecord:
    """One calibrated lens, as stored in ``intrinsics.json``."""

    model: str
    parameter_names: List[str]
    parameters: List[float]
    width: int
    height: int
    stats: Dict[str, Any]
    board: Dict[str, Any] = field(default_factory=dict)
    detector: Dict[str, Any] = field(default_factory=dict)
    heldout: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    status: str = "provisional"
    schema: str = SCHEMA

    def to_model(self) -> CameraModel:
        """The camera model this record describes."""
        import numpy as np

        return model_class(self.model).from_params(np.asarray(self.parameters, dtype=float))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready dict, ``schema`` first."""
        d = asdict(self)
        return {"schema": d.pop("schema"), **d}

    @classmethod
    def from_model(cls, model: CameraModel, width: int, height: int, *,
                   stats: Mapping[str, Any], board: Optional[Mapping[str, Any]] = None,
                   detector: Optional[Mapping[str, Any]] = None,
                   heldout: Optional[Mapping[str, Any]] = None,
                   images: Iterable[os.PathLike | str] = (),
                   source_commit: Optional[str] = None) -> "IntrinsicsRecord":
        """Build a record for ``model``. ``images`` are hashed into the provenance;
        ``status`` is ``validated`` only when ``heldout`` says ``passed: true``."""
        heldout = dict(heldout) if heldout is not None else None
        record = cls(
            model=canonical_name(model.name),
            parameter_names=list(type(model).param_names),
            parameters=[float(v) for v in model.params],
            width=int(width), height=int(height),
            stats={k: (int(stats[k]) if k.startswith("n_") else float(stats[k]))
                   for k in STAT_KEYS},
            board=_plain(dict(board or {})), detector=_plain(dict(detector or {})),
            heldout=_plain(heldout) if heldout is not None else None,
            provenance=provenance(images, source_commit=source_commit),
            status="validated" if heldout and heldout.get("passed") is True else "provisional",
        )
        validate(record.to_dict())
        return record


def _plain(value: Any) -> Any:
    """Make settings JSON-safe (tuples to lists, numpy scalars to Python numbers)."""
    return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                 else list(o) if hasattr(o, "__iter__") else str(o)))


def sha256_file(path: os.PathLike | str) -> str:
    """Hex SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_commit() -> Optional[str]:
    """The git commit of the installed DS-MSP source, when it is a git checkout."""
    try:
        p = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse",
                            "HEAD"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = p.stdout.strip()
    return out if p.returncode == 0 and len(out) == 40 else None


def _version() -> str:
    # Read from the installed metadata, not ``ds_msp.__version__``: importing the package root
    # would pull every capability into this I/O module.
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ds_msp")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def provenance(images: Iterable[os.PathLike | str] = (), *,
               source_commit: Optional[str] = None) -> Dict[str, Any]:
    """DS-MSP version, source commit, UTC creation time and ``[{file, sha256}]`` per image
    (file names only, so the record carries no local directory layout)."""
    return {
        "ds_msp_version": _version(),
        "source_commit": source_commit,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "images": [{"file": os.path.basename(str(p)), "sha256": sha256_file(p)}
                   for p in images],
    }


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(data: Mapping[str, Any], *, source: str = "intrinsics record") -> IntrinsicsRecord:
    """Check a parsed record and return it; raises ``ValueError`` naming the first problem."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{source}: the root must be a JSON object")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{source}: schema is {data.get('schema')!r}, expected {SCHEMA!r}")
    known = {f for f in IntrinsicsRecord.__dataclass_fields__}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{source}: unknown field(s) {', '.join(unknown)}")
    for key in ("model", "parameter_names", "parameters", "width", "height", "stats"):
        if key not in data:
            raise ValueError(f"{source}: missing field {key!r}")
    try:
        cls = model_class(data["model"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{source}: unknown model {data['model']!r}") from exc
    names, values = data["parameter_names"], data["parameters"]
    if list(names) != list(cls.param_names):
        raise ValueError(f"{source}: parameter_names {list(names)} do not match model "
                         f"{cls.name!r} ({list(cls.param_names)})")
    if not isinstance(values, list) or len(values) != len(names):
        raise ValueError(f"{source}: parameters must be a list of {len(names)} numbers")
    for n, v in zip(names, values):
        if not _finite(v):
            raise ValueError(f"{source}: parameter {n} is not a finite number ({v!r})")
    for n in ("fx", "fy"):
        if n in names and values[names.index(n)] <= 0:
            raise ValueError(f"{source}: focal length {n} must be positive")
    for n in ("width", "height"):
        v = data[n]
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"{source}: {n} must be a positive integer, got {v!r}")
    stats = data["stats"]
    if not isinstance(stats, Mapping):
        raise ValueError(f"{source}: stats must be an object")
    for k in STAT_KEYS:
        if k not in stats or not _finite(stats[k]) or stats[k] < 0:
            raise ValueError(f"{source}: stats.{k} must be a non-negative number")
    for key in ("board", "detector", "provenance"):
        if not isinstance(data.get(key, {}), Mapping):
            raise ValueError(f"{source}: {key} must be an object")
    heldout = data.get("heldout")
    if heldout is not None and not isinstance(heldout, Mapping):
        raise ValueError(f"{source}: heldout must be an object or null")
    status = data.get("status", "provisional")
    if status not in STATUSES:
        raise ValueError(f"{source}: status must be one of {STATUSES}, got {status!r}")
    if status == "validated" and not (heldout and heldout.get("passed") is True):
        raise ValueError(f"{source}: status validated needs a held-out check that passed")
    for img in data.get("provenance", {}).get("images", []):
        digest = img.get("sha256") if isinstance(img, Mapping) else None
        if not (isinstance(digest, str) and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest)):
            raise ValueError(f"{source}: provenance image entry {img!r} has no valid sha256")
    return IntrinsicsRecord(**{k: data[k] for k in data if k in known})


def is_intrinsics_record(data: Any) -> bool:
    """True when ``data`` claims this schema (validity is checked by :func:`validate`)."""
    return isinstance(data, Mapping) and data.get("schema") == SCHEMA


def write_intrinsics_record(record: IntrinsicsRecord, path: os.PathLike | str) -> Path:
    """Validate and write ``record`` as JSON (atomically: a reader never sees half a file)."""
    data = record.to_dict()
    validate(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def read_intrinsics_record(path: os.PathLike | str) -> IntrinsicsRecord:
    """Read and strictly validate an ``intrinsics.json``; ``ValueError`` on any problem."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    return validate(data, source=str(path))


__all__ = [
    "FILE_NAME", "IntrinsicsRecord", "SCHEMA", "STATUSES", "is_intrinsics_record",
    "provenance", "read_intrinsics_record", "sha256_file", "source_commit", "validate",
    "write_intrinsics_record",
]
