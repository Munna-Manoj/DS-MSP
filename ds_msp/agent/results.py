"""Short answers from a result folder, so an assistant never reads the raw result files.

A large rig run writes tens of kilobytes of ``calibration_report.json`` and hundreds of kilobytes of
``calibration_acceptance.json``. :func:`rig_summary` gives the decision, its reasons with their
fixes and one row per camera in a few kB; :func:`camera_detail` gives one camera's lens, error
and evidence. Values are read from the files the run wrote, never recomputed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .protocol import ToolError

REPORT = "calibration_report.json"
ACCEPTANCE = "calibration_acceptance.json"
REFUSED = "calibration_refused.json"
INTRINSICS_RECORD = "intrinsics.json"


def _json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def _r(x: Any, nd: int = 3) -> Any:
    return round(x, nd) if isinstance(x, float) else x


def kind(folder: Path) -> str:
    """``rig``, ``refused``, ``camera`` (ds-msp-calibrate) or ``none``."""
    if (folder / REPORT).is_file():
        return "rig"
    if (folder / REFUSED).is_file():
        return "refused"
    if (folder / INTRINSICS_RECORD).is_file() or (folder / "camchain.yaml").is_file():
        return "camera"
    return "none"


def _files(folder: Path) -> Dict[str, str]:
    """The files a person or a program usually wants next, with what each holds."""
    known = {
        "calibrated_cameras_data.yml": "intrinsics + camera_pose_matrix (camera to reference) per camera, OpenCV YAML",
        "calibration_report.txt": "full text report",
        "evaluation.txt": "one-page evaluation (same as the terminal summary)",
        "report.html": "report for a browser",
        "calib_param.yml": "the config this run used; rerun with ds-msp-calibrate-rig --config",
        "lensinfo": "one .dsl lens file per camera: input of ds-msp convert / export",
        "intrinsics": "one intrinsics.json record per camera",
        "camchain.yaml": "Kalibr camchain (single-camera run)",
        INTRINSICS_RECORD: "lens, board, statistics and image hashes (single-camera run)",
        "lensinfo.dsl": "lens file: input of ds-msp convert / export",
        "lens.png": "lens picture (shareable, holds the lens file)",
    }
    return {name: what for name, what in known.items() if (folder / name).exists()}


def rig_summary(folder: Path, *, max_reasons: int = 8) -> Dict[str, Any]:
    """Decision, reasons (with fixes), per-camera rows and overall error of a rig result."""
    from ..rig.evaluation import _length, evaluation_rows

    report = _json(folder / REPORT)
    if report is None:
        raise ToolError(f"{folder} has no {REPORT}")
    acceptance = _json(folder / ACCEPTANCE)
    unit = report.get("length_unit")
    _, unit_label = _length(unit)
    decision = report.get("decision") or {}
    capture = report.get("capture") or {}
    overall = report.get("overall_errors_px") or {}
    models = report.get("models") or {}
    names = _names(report)
    rows = []
    for r in evaluation_rows(report, acceptance, unit):
        c = r["cam"]
        rows.append({
            "camera": names.get(c, str(c)), "status": r["status"], "model": models.get(str(c), models.get(c)),
            "xyz": None if r["x"] is None else [_r(r["x"], 1), _r(r["y"], 1), _r(r["z"], 1)],
            "dist": _r(r["distance"], 1), "turn_deg": _r(r["turn_deg"], 2),
            "sigma_pos": _r(r["sigma_pos"], 2), "sigma_rot_deg": _r(r["sigma_rot_deg"], 4),
            "fit_median_px": _r(r["fit_median_px"], 3),
            **({"repeat_pos": _r(r["repeat_pos"], 2), "repeat_rot_deg": _r(r["repeat_rot_deg"], 4),
                "repeat_status": r["repeat_status"]} if r["repeat_status"] else {}),
        })
    reasons = decision.get("reasons") or []
    out: Dict[str, Any] = {
        "result": str(folder),
        "decision": decision.get("decision") or "none recorded (release older than 0.30)",
        "exit_code": decision.get("exit_code"),
        "headline": decision.get("headline"),
        "capture": {**{k: capture.get(k) for k in ("n_cameras", "n_frames", "n_observations",
                                                   "n_corners") if k in capture},
                    "reference_camera": names.get(capture.get("ref_cam_id", 0),
                                                  str(capture.get("ref_cam_id", 0)))},
        "fit_px": {k: _r(overall.get(k)) for k in ("median", "p95", "max", "rms", "inlier_frac")
                   if k in overall},
        "units": {"position": unit_label, "rotation": "deg",
                  "pose": "xyz = camera centre in the reference camera's frame"},
        "cameras": rows,
        "reasons": [_reason(r, names) for r in reasons[:max_reasons]],
        "files": _files(folder),
    }
    if len(reasons) > max_reasons:
        out["more_reasons"] = len(reasons) - max_reasons
    if acceptance:
        solver = acceptance.get("solver") or {}
        out["solver_status"] = solver.get("final_status")
    val = report.get("validation")
    if isinstance(val, dict) and val:
        out["validation"] = {k: val.get(k) for k in ("decision", "threshold", "n_cameras") if k in val}
    return out


def _names(report: Dict[str, Any]) -> Dict[int, str]:
    """``{camera number: the user's name}`` of a report (numbers as text for older results)."""
    return {int(k): str(v) for k, v in (report.get("camera_names") or {}).items()}


def _reason(r: Dict[str, Any], names: Dict[int, str]) -> Dict[str, Any]:
    out = {k: r.get(k) for k in ("level", "code", "what", "fix") if r.get(k) not in (None, "")}
    if r.get("cams"):
        out["cameras"] = [names.get(int(c), str(c)) for c in r["cams"]]
    return out


def _camera_number(report: Dict[str, Any], camera: Any) -> int:
    """A camera of a result by its name, else by its number from 0."""
    names = _names(report)
    text = str(camera).strip()
    for c, name in sorted(names.items()):
        if name == text:
            return c
    if text.isdigit():
        return int(text)
    known = ", ".join(names.values()) or "numbers from 0"
    raise ToolError(f"no camera {text!r} in this result (cameras: {known})")


def camera_detail(folder: Path, camera: Any) -> Dict[str, Any]:
    """One camera of a rig result, by name or number: lens parameters, error statistics,
    coverage and evidence."""
    report = _json(folder / REPORT)
    if report is None:
        raise ToolError(f"{folder} has no {REPORT}")
    cam = _camera_number(report, camera)
    names = _names(report)
    intr = next((i for i in report.get("intrinsics") or [] if int(i.get("cam_id", -1)) == cam), None)
    if intr is None:
        raise ToolError(f"camera {names.get(cam, cam)} is not in this result")
    errors = (report.get("per_camera_errors_px") or {}).get(str(cam)) or {}
    out: Dict[str, Any] = {
        "camera": names.get(cam, str(cam)), "model": intr.get("model"), "size": [intr.get("width"), intr.get("height")],
        "params": {p.get("name"): _r(p.get("value"), 6) for p in intr.get("params") or []}
        if intr.get("params") else intr.get("parameters"),
        "errors_px": {k: _r(v) for k, v in errors.items()},
        "status": ((report.get("decision") or {}).get("cameras") or {}).get(str(cam)),
        "reasons": [_reason(r, names)
                    for r in (report.get("decision") or {}).get("reasons") or []
                    if cam in (r.get("cams") or [])],
    }
    lens = ((report.get("lens") or {}).get("cameras") or {}).get(str(cam))
    if isinstance(lens, dict):
        out["lens_uncertainty"] = {k: _r(v) for k, v in lens.items() if not isinstance(v, (list, dict))}
    acc = _json(folder / ACCEPTANCE) or {}
    cov = (acc.get("coverage") or {}).get(str(cam))
    if isinstance(cov, dict):
        out["coverage"] = {k: _r(v) for k, v in cov.items() if not isinstance(v, (list, dict))}
    try:
        from ..studio.runs import load_diagnostics
        diag = load_diagnostics(folder, cam)
    except (OSError, ValueError, KeyError):
        diag = {}
    if diag.get("worst_frames"):
        out["worst_frames"] = [{k: _r(v) for k, v in f.items()} for f in diag["worst_frames"][:5]]
    if diag.get("pattern"):
        out["error_pattern"] = diag["pattern"]
    if (diag.get("lens") or {}).get("zones"):
        out["lens_zones"] = diag["lens"]["zones"]
    return out


def camera_summary(folder: Path) -> Dict[str, Any]:
    """A ``ds-msp-calibrate`` (one camera, intrinsics only) result."""
    rec = _json(folder / INTRINSICS_RECORD) or {}
    out: Dict[str, Any] = {"result": str(folder), "kind": "single camera (ds-msp-calibrate)"}
    for key in ("model", "width", "height", "parameter_names", "parameters", "stats", "status"):
        if key in rec:
            out[key] = rec[key]
    if isinstance(out.get("parameters"), list):
        out["parameters"] = [_r(v, 6) for v in out["parameters"]]
    out["files"] = _files(folder)
    return out


def refused_summary(folder: Path) -> Dict[str, Any]:
    doc = _json(folder / REFUSED) or {}
    decision = doc.get("decision") or {}
    return {"result": str(folder), "decision": decision.get("decision", "DO_NOT_USE"),
            "refused": True, "headline": decision.get("headline") or doc.get("reason"),
            "reasons": [{k: r.get(k) for k in ("level", "code", "cams", "what", "fix")}
                        for r in (decision.get("reasons") or [])[:8]],
            "note": "a gate set to refuse fired, so only calibration_refused* files were written"}


def find_results(root: Path, limit: int = 30) -> List[Dict[str, Any]]:
    """Result folders under ``root``, newest first, one line each."""
    from ..studio.runs import iter_run_dirs, summarize_run

    rows = []
    for folder in iter_run_dirs(root, max_depth=5):
        s = summarize_run(folder)
        rep = _json(folder / REPORT) or {}
        rows.append({"result": str(folder), "decision": (rep.get("decision") or {}).get("decision"),
                     "cameras": s.get("n_cameras"), "frames": s.get("n_frames"),
                     "median_px": _r(s.get("median_px")), "created_utc": s.get("created_utc"),
                     "mtime": folder.joinpath(REPORT).stat().st_mtime})
    rows.sort(key=lambda r: -r.pop("mtime"))
    return rows[:limit]
