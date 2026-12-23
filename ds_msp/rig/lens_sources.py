"""Per-camera starting lenses for a rig (FR-RIG-036, ADR-0038).

Each camera's starting lens comes from one of three sources:

* ``saved`` -- an ``intrinsics.json`` lens record (:mod:`ds_msp.io.intrinsics_record`);
* ``file`` -- one camera of any calibration file the FR-IO-005 reader lists
  (:func:`ds_msp.io.camera_file.list_cameras`: MC-Calib, Kalibr or DS-MSP camchain, ...),
  picked by its position ``index`` in that list;
* ``estimate`` -- no starting lens; the rig calibrates it from scratch.

A ``saved`` or ``file`` entry may also carry ``"hold": true``: that camera's lens is then held
at those values through the rig solve (``fix_intrinsic_per_camera``), while the other lenses
are estimated. An ``estimate`` entry cannot be held: it has no values to hold.

:func:`resolve_lens_sources` turns the assignments into the one MC-Calib camera file the solver
already reads (``cam_params_path``), leaving ``estimate`` cameras out (a camera missing from
that file starts from scratch), and writes ``intrinsics_sources.json`` beside it with each
camera's source and the SHA-256 of the file read. The solver itself is unchanged. Studio
resolves the assignments before it starts a rig job; there is no config key for them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..io.camera_file import list_cameras
from ..io.intrinsics_record import read_intrinsics_record, sha256_file
from ..io.mccalib import _load_cameras, load_camera, save_mccalib_cameras

KINDS = ("saved", "file", "estimate")
CAMERAS_FILE = "initial_cameras_data.yml"
SOURCES_FILE = "intrinsics_sources.json"
SOURCES_SCHEMA = "ds_msp.intrinsics_sources.v1"


def normalize_assignments(assignments: Iterable[Mapping[str, Any]], *,
                          count: int) -> Dict[int, Dict[str, Any]]:
    """Check the assignments and return one entry per camera ``0..count-1`` (a camera with
    no assignment is ``estimate``). Raises ``ValueError`` for an unknown kind, a camera out of
    range or assigned twice, a ``saved``/``file`` entry without a path, or a held
    (``"hold": true``) ``estimate`` entry. ``"hold"`` is kept in the entry only when true."""
    if count < 1:
        raise ValueError(f"a rig needs at least one camera, got count={count}")
    out: Dict[int, Dict[str, Any]] = {}
    for a in assignments:
        if not isinstance(a, Mapping):
            raise ValueError(f"lens assignment must be a mapping, got {a!r}")
        cam = a.get("camera")
        if isinstance(cam, bool) or not isinstance(cam, int) or not 0 <= cam < count:
            raise ValueError(f"lens assignment camera must be an integer 0..{count - 1}, "
                             f"got {cam!r}")
        if cam in out:
            raise ValueError(f"camera {cam} has more than one lens assignment")
        kind = a.get("kind")
        if kind not in KINDS:
            raise ValueError(f"camera {cam}: lens source kind must be one of "
                             f"{', '.join(KINDS)}, got {kind!r}")
        entry: Dict[str, Any] = {"camera": cam, "kind": kind}
        if kind != "estimate":
            path = a.get("path")
            if not path:
                raise ValueError(f"camera {cam}: a {kind!r} lens source needs a path")
            entry["path"] = str(path)
        if kind == "file":
            index = a.get("index", 0)
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(f"camera {cam}: index must be a non-negative integer, "
                                 f"got {index!r}")
            entry["index"] = index
        hold = a.get("hold", False)
        if not isinstance(hold, bool):
            raise ValueError(f"camera {cam}: hold must be true or false, got {hold!r}")
        if hold and kind == "estimate":
            raise ValueError(f"camera {cam}: an estimated lens cannot be held fixed; give it "
                             f"a saved lens or a calibration file, or do not hold it")
        if hold:
            entry["hold"] = True
        out[cam] = entry
    for cam in range(count):
        out.setdefault(cam, {"camera": cam, "kind": "estimate"})
    return dict(sorted(out.items()))


def held_cameras(assignments: Iterable[Mapping[str, Any]], *, count: int) -> list:
    """Cameras whose entry holds its lens (``"hold": true``), sorted."""
    norm = normalize_assignments(assignments, count=count)
    return [c for c, e in norm.items() if e.get("hold")]


def fix_per_camera(assignments: Iterable[Mapping[str, Any]], *, count: int) -> list:
    """The ``fix_intrinsic_per_camera`` list (one 0/1 per camera) the entries ask for, or
    ``[]`` when none is held."""
    held = held_cameras(assignments, count=count)
    return [1 if c in held else 0 for c in range(count)] if held else []


def check_fix_allowed(assignments: Iterable[Mapping[str, Any]], *, count: int,
                      fix_intrinsic: bool) -> None:
    """``fix_intrinsic`` holds every lens fixed, so it is allowed only when no camera is
    ``estimate``; raises ``ValueError`` naming those cameras otherwise. Each entry's own
    ``hold`` is checked by :func:`normalize_assignments` (an estimated lens cannot be held)."""
    norm = normalize_assignments(assignments, count=count)
    if not fix_intrinsic:
        return
    est = [c for c, e in norm.items() if e["kind"] == "estimate"]
    if est:
        raise ValueError(f"fix_intrinsic holds every lens fixed, but camera(s) "
                         f"{', '.join(map(str, est))} are set to estimate; give them a lens "
                         f"or turn fix_intrinsic off")


def _size_of(sizes, cam: int) -> Optional[Tuple[int, int]]:
    if sizes is None:
        return None
    try:
        s = sizes[cam]
    except (KeyError, IndexError):
        return None
    return None if s is None else (int(s[0]), int(s[1]))


def _read(entry: Dict[str, Any]):
    """``(model, (w, h), label)`` for a ``saved`` or ``file`` entry."""
    path = Path(entry["path"]).expanduser()
    if not path.exists():
        raise ValueError(f"camera {entry['camera']}: lens file {path} does not exist")
    if entry["kind"] == "saved":
        rec = read_intrinsics_record(path)
        return rec.to_model(), (rec.width, rec.height), f"saved lens {path.name}"
    found = list_cameras(path)
    index = entry["index"]
    if index >= len(found):
        raise ValueError(f"camera {entry['camera']}: {path.name} lists {len(found)} camera(s), "
                         f"index {index} is out of range")
    item = found[index]
    if item.loaded is None:
        raise ValueError(f"camera {entry['camera']}: {item.camera} in {path.name} cannot be "
                         f"read: {item.problem}")
    return item.loaded.model, tuple(int(v) for v in item.loaded.resolution), \
        f"{item.camera} of {path.name}"


def resolve_lens_sources(assignments: Iterable[Mapping[str, Any]], *, count: int,
                         sizes: Optional[Mapping[int, Sequence[int]] | Sequence] = None,
                         out_dir: os.PathLike | str, fix_intrinsic: bool = False,
                         file_name: str = CAMERAS_FILE) -> Path:
    """Resolve per-camera lens assignments into one MC-Calib camera file and return its path.

    ``assignments`` is a list of ``{"camera": int, "kind": "saved"|"file"|"estimate",
    "path": str, "index": int}`` (``index`` only for ``file``); cameras not listed are
    ``estimate``. ``sizes`` maps each camera to the ``(width, height)`` of its images; a lens
    stored for another image size is refused (a camera with no known size is not checked). The
    written file holds every non-``estimate`` camera under its own ``camera_<i>`` key with
    ``nb_camera: count``, and is read back and compared parameter by parameter before it is
    returned. ``intrinsics_sources.json`` beside it records each camera's kind, path, index and
    the SHA-256 of the file read."""
    norm = normalize_assignments(assignments, count=count)
    check_fix_allowed(norm.values(), count=count, fix_intrinsic=fix_intrinsic)
    models: Dict[int, Any] = {}
    img_size: Dict[int, Tuple[int, int]] = {}
    sources = []
    for cam, entry in norm.items():
        row = dict(entry)
        if entry["kind"] != "estimate":
            model, res, label = _read(entry)
            want = _size_of(sizes, cam)
            if want is not None:
                if res[0] <= 0 or res[1] <= 0:
                    raise ValueError(f"camera {cam}: {label} states no image size, so it cannot "
                                     f"be checked against the {want[0]}x{want[1]} images")
                if res != want:
                    raise ValueError(f"camera {cam}: {label} is for {res[0]}x{res[1]} images, "
                                     f"but the camera images are {want[0]}x{want[1]}")
            models[cam], img_size[cam] = model, res
            row["path"] = str(Path(entry["path"]).expanduser().resolve())
            row["sha256"] = sha256_file(row["path"])
            row["model"] = model.name
        sources.append(row)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cam_path = out / file_name
    rig = SimpleNamespace(cameras=models, img_size=img_size,
                          T_c_g={c: np.eye(4) for c in models})
    save_mccalib_cameras(rig, str(cam_path), nb_camera=count)
    loaded = _load_cameras(str(cam_path))[0]
    if sorted(c for c, g in loaded.items() if g.K is not None) != sorted(models):
        raise ValueError(f"{cam_path} did not read back with cameras {sorted(models)}")
    for cam, model in models.items():
        back = load_camera(str(cam_path), cam)
        if back.name != model.name or not np.allclose(back.params, model.params,
                                                       rtol=1e-12, atol=1e-9):
            raise ValueError(f"camera {cam}: the lens written to {cam_path.name} does not read "
                             f"back unchanged")
    (out / SOURCES_FILE).write_text(json.dumps(
        {"schema": SOURCES_SCHEMA, "cam_params_file": cam_path.name, "nb_camera": count,
         "cameras": sources}, indent=2) + "\n")
    return cam_path


__all__ = ["CAMERAS_FILE", "KINDS", "SOURCES_FILE", "SOURCES_SCHEMA", "check_fix_allowed",
           "fix_per_camera", "held_cameras", "normalize_assignments", "resolve_lens_sources"]
