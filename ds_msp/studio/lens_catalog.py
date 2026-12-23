"""Lenses from earlier results that a new calibration can start from (ADR-0038, FR-UI-028).

Every camera of every finished result under the served folders is a saved lens. A camera is
offered from the result's ``intrinsics.json`` record (``ds_msp.intrinsics.v1``) when the result
has one for it, and otherwise from the result's ``calibrated_cameras_data.yml`` with its camera
index, read by the same reader as any other calibration file (FR-IO-005).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .runs import iter_run_dirs, summarize_run

RECORD_SCHEMA = "ds_msp.intrinsics.v1"
CAMERAS_FILE = "calibrated_cameras_data.yml"
_MAX_RECORDS = 256


def _camera_of(doc: Dict[str, Any]) -> Optional[int]:
    for key in ("camera", "camera_index", "cam_id", "index"):
        value = doc.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, dict):
            inner = _camera_of(value)
            if inner is not None:
                return inner
    return None


def _records(folder: Path) -> Dict[int, Tuple[Path, Dict[str, Any]]]:
    """The ``intrinsics.json`` records of a result, by camera index."""
    out: Dict[int, Tuple[Path, Dict[str, Any]]] = {}
    paths: List[Path] = []
    for pattern in ("intrinsics*.json", "*/intrinsics*.json"):
        paths.extend(sorted(folder.glob(pattern))[:_MAX_RECORDS])
    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or doc.get("schema") != RECORD_SCHEMA:
            continue
        cam = _camera_of(doc)
        if cam is None and path.name == "intrinsics.json" and path.parent == folder:
            cam = 0
        if cam is not None and cam not in out:
            out[cam] = (path, doc)
    return out


def _record_lens(doc: Dict[str, Any]) -> Dict[str, Any]:
    lens = doc.get("lens") if isinstance(doc.get("lens"), dict) else doc
    size = lens.get("image_size") or doc.get("image_size")
    if isinstance(size, dict):
        size = [size.get("width"), size.get("height")]
    stats = doc.get("reprojection") or doc.get("stats") or {}
    return {"model": lens.get("model"), "size": size if isinstance(size, list) else None,
            "median_px": stats.get("median") if isinstance(stats, dict) else None,
            "status": doc.get("status")}


def cameras_of(folder: Path) -> List[Dict[str, Any]]:
    """The saved lenses of one result folder, one per camera."""
    from .sources import scan_intrinsics

    records = _records(folder)
    listed: Dict[int, Dict[str, Any]] = {}
    cams_file = folder / CAMERAS_FILE
    if cams_file.is_file():
        try:
            for c in scan_intrinsics(cams_file)["cameras"]:
                listed[c["index"]] = {
                    "camera": c["index"], "model": c["model"],
                    "size": [c["width"], c["height"]] if c["width"] else None,
                    "fx": c["fx"], "kind": "file", "path": str(cams_file.resolve()),
                    "index": c["index"], "status": None}
        except ValueError:
            pass
    for cam, (path, doc) in records.items():
        row = listed.get(cam, {"camera": cam, "fx": None})
        row.update({k: v for k, v in _record_lens(doc).items() if v is not None})
        row.update(kind="saved", path=str(path.resolve()), index=cam)
        listed[cam] = row
    return [listed[k] for k in sorted(listed)]


def _camera_names(folder: Path) -> Dict[int, str]:
    """The user's camera names of a result (its report's ``camera_names``), or none."""
    from ..rig.camera_names import as_map

    try:
        doc = json.loads((folder / "calibration_report.json").read_text(encoding="utf-8"))
        return as_map(doc.get("camera_names"))
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def catalog(roots: Sequence[Path], *, max_depth: int = 6) -> List[Dict[str, Any]]:
    """Every finished result under ``roots`` with its saved lenses, newest first.

    Each camera carries ``name``: the user's name for it in that result, or ``None``.
    """
    out: List[Dict[str, Any]] = []
    seen = set()
    for k, root in enumerate(roots):
        for folder in iter_run_dirs(root, max_depth=max_depth):
            if folder in seen:
                continue
            seen.add(folder)
            cameras = cameras_of(folder)
            if not cameras:
                continue
            try:
                summary = summarize_run(folder)
            except Exception:  # noqa: BLE001 - an unreadable report still has its lenses
                summary = {}
            names = _camera_names(folder)
            for cam in cameras:
                cam["name"] = names.get(cam["camera"])
            rel = folder.relative_to(root).as_posix()
            out.append({"id": f"{k}:{'' if rel == '.' else rel}", "name": folder.name,
                        "path": "" if rel == "." else rel,
                        "created_utc": summary.get("created_utc"),
                        "median_px": summary.get("median_px"),
                        "fit_level": summary.get("fit_level"), "cameras": cameras})
    out.sort(key=lambda r: r.get("created_utc") or "", reverse=True)
    return out
