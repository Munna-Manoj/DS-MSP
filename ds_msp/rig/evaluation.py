"""One-page evaluation of a rig calibration (``evaluation.txt``).

The page answers three questions in plain terms, per camera and for the rig:

* **Where is each camera?** Its position and turn relative to the reference camera.
* **How sure is that?** The 1-sigma of the pose from this capture (precision) and, when a
  second capture was checked (``validate_config``), how far the camera lands when the rig is
  calibrated again (repeatability). Agreement with independent truth when it was supplied.
* **Can it be used, and what to do if not?** The decision, the cameras to fix, and the fixes.

It is rendered only from the data the run already saves (``calibration_report.json`` and
``calibration_acceptance.json``), so it can be produced again for any result folder with
``ds-msp-calibrate-rig --evaluate DIR``. Pure Python; no solver is run.
"""

import json
import math
import os
import textwrap
from typing import Dict, List, Optional, Tuple

EVALUATION_NAME = "evaluation.txt"

# Length units the page can convert to millimetres. Anything else is shown as given.
_TO_MM = {"m": 1000.0, "cm": 10.0, "mm": 1.0}
_STATUS = {"ok": "ok", "caution": "check", "block": "FIX", "unverified": "unverified"}
_DECISION = {"PROCEED": "PROCEED", "PROCEED_WITH_CAUTION": "PROCEED WITH CAUTION",
             "DO_NOT_USE": "DO NOT USE"}
_LEVEL = {"block": "must fix", "caution": "check", "info": "note"}


def _length(unit: Optional[str]) -> Tuple[float, str]:
    """Scale and label for lengths: millimetres for a metric unit, else the board's unit."""
    u = (unit or "").strip().lower()
    if u in _TO_MM:
        return _TO_MM[u], "mm"
    return 1.0, (u or "board units")


def _turn_deg(T: List[List[float]]) -> float:
    tr = T[0][0] + T[1][1] + T[2][2]
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))


# Width of the "What to do" lines. Long reasons and fixes are wrapped, never cut.
_WIDTH = 96


def _first_sentence(text: str) -> str:
    """The reason without its trailing "Worst: ..." sentence (the full text is in the report)."""
    return text.split(". Worst")[0].rstrip(".")


def _wrapped(text: str, first: str, rest: str) -> List[str]:
    return textwrap.wrap(text, _WIDTH, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False) or [first.rstrip()]


def _num(v, fmt: str, missing: str = "-") -> str:
    return missing if v is None else format(v, fmt)


def evaluation_rows(report: Dict, acceptance: Optional[Dict], unit: Optional[str]) -> List[Dict]:
    """One row per camera: pose relative to the reference, precision, repeatability, fit."""
    k, _ = _length(unit)
    acc = acceptance or {}
    pairs = ((acc.get("extrinsic_uncertainty") or {}).get("pairs")) or {}
    validation = report.get("validation") or acc.get("validation") or {}
    val = {int(c["cam"]): c for c in validation.get("cameras") or []}
    status = ((report.get("decision") or {}).get("cameras")) or {}
    errors = report.get("per_camera_errors_px") or {}
    ref = (report.get("capture") or {}).get("ref_cam_id", 0)
    names = {str(k): str(v) for k, v in (report.get("camera_names") or {}).items()}
    rows = []
    for e in report.get("extrinsics") or []:
        c = int(e["cam_id"])
        T = e.get("T_ref_c")
        p = pairs.get(f"{ref}-{c}") or pairs.get(f"{c}-{ref}") or {}
        v = val.get(c) or {}
        x, y, z = (T[0][3] * k, T[1][3] * k, T[2][3] * k) if T else (None, None, None)
        rows.append({
            "cam": c, "name": names.get(str(c), str(c)), "is_ref": c == ref,
            "status": "ref" if c == ref else _STATUS.get(status.get(str(c), ""), "-"),
            "x": x, "y": y, "z": z,
            "distance": math.sqrt(x * x + y * y + z * z) if T else None,
            "turn_deg": _turn_deg(T) if T else None,
            "sigma_pos": (p.get("centre_sigma_t") * k) if p.get("centre_sigma_t") is not None else None,
            "sigma_rot_deg": p.get("rotation_sigma_deg_t"),
            "repeat_pos": (v.get("centre") * k) if v.get("centre") is not None else None,
            "repeat_rot_deg": v.get("rotation_deg"),
            "repeat_status": v.get("status"),
            "fit_median_px": (errors.get(str(c)) or errors.get(c) or {}).get("median"),
        })
    # A camera the decision judged but that has no pose in the result (e.g. it found the board
    # in none of its images) still gets a row, so the counts and the table agree with the result.
    posed = {r["cam"] for r in rows}
    for key in sorted(status, key=int):
        c = int(key)
        if c in posed:
            continue
        rows.append({
            "cam": c, "name": names.get(key, key), "is_ref": c == ref,
            "status": _STATUS.get(status[key], "-"),
            "x": None, "y": None, "z": None, "distance": None, "turn_deg": None,
            "sigma_pos": None, "sigma_rot_deg": None, "repeat_pos": None,
            "repeat_rot_deg": None, "repeat_status": None,
            "fit_median_px": (errors.get(key) or errors.get(c) or {}).get("median"),
        })
    return rows


def render_evaluation(report: Dict, acceptance: Optional[Dict] = None,
                      unit: Optional[str] = None, *, width: Optional[int] = None) -> str:
    """The one-page evaluation as plain text (about 20 lines plus one per camera)."""
    _, lu = _length(unit)
    rows = evaluation_rows(report, acceptance, unit)
    decision = report.get("decision") or {}
    others = [r for r in rows if not r["is_ref"]]
    fix = [r["name"] for r in others if r["status"] == "FIX"]
    check = [r["name"] for r in others if r["status"] == "check"]
    ok = [r["name"] for r in others if r["status"] == "ok"]
    ref = next((r["name"] for r in rows if r["is_ref"]), "0")
    w = max([3, *(len(r["name"]) for r in rows)])
    name = report.get("scenario") or ""
    out = [f"DS-MSP rig evaluation{('  --  ' + name) if name else ''}", ""]
    words = _DECISION.get(decision.get("decision"), decision.get("decision") or "no decision")
    count = f"{len(ok)} ok, {len(check)} to check, {len(fix)} to fix"
    out.append(f"RESULT: {words}   ({len(others)} camera{'s' if len(others) != 1 else ''} besides the reference: {count})")
    if fix:
        out.append(f"  do not use cameras {', '.join(map(str, fix))} until fixed (see 'What to do')")
    out.append("")

    has_repeat = any(r["repeat_status"] for r in others)
    out.append(f"Where each camera is, relative to camera {ref} (lengths in {lu}, angles in deg)")
    head = (f"{'cam':>{w}}  {'status':<10} {'x':>7} {'y':>7} {'z':>7} {'dist':>7} {'turn':>6}"
            f" | {'+-pos':>6} {'+-rot':>6}")
    if has_repeat:
        head += f" | {'2nd pos':>7} {'rot':>6} {'':<4}"
    head += " | fit px"
    cards = width is not None and width < len(head)
    if cards:
        for r in rows:
            out.append(f"  Camera {r['name']}  [{r['status']}]")
            out.append(f"    Position: x {_num(r['x'], '.0f')}, y {_num(r['y'], '.0f')}, "
                       f"z {_num(r['z'], '.0f')} {lu}")
            out.append(f"    Distance: {_num(r['distance'], '.0f')} {lu}; "
                       f"turn: {_num(r['turn_deg'], '.1f')} deg")
            if not r['is_ref']:
                out.append(f"    1-sigma: {_num(r['sigma_pos'], '.1f')} {lu} / "
                           f"{_num(r['sigma_rot_deg'], '.3f')} deg")
                if has_repeat:
                    out.append(f"    2nd capture: {_num(r['repeat_pos'], '.1f')} {lu} / "
                               f"{_num(r['repeat_rot_deg'], '.3f')} deg "
                               f"[{r['repeat_status'] or '-'}]")
            out.append(f"    Fit median: {_num(r['fit_median_px'], '.2f')} px")
            out.append("")
    else:
        out.append(head)
        for r in rows:
            line = (f"{r['name']:>{w}}  {r['status']:<10} {_num(r['x'], '7.0f'):>7} "
                    f"{_num(r['y'], '7.0f'):>7} {_num(r['z'], '7.0f'):>7} "
                    f"{_num(r['distance'], '7.0f'):>7} {_num(r['turn_deg'], '6.1f'):>6}")
            if r["is_ref"]:
                line += f" | {'':>6} {'':>6}"
                if has_repeat:
                    line += f" | {'':>7} {'':>6} {'':<4}"
            else:
                line += (f" | {_num(r['sigma_pos'], '6.1f'):>6} {_num(r['sigma_rot_deg'], '6.3f'):>6}")
                if has_repeat:
                    line += (f" | {_num(r['repeat_pos'], '7.1f'):>7} {_num(r['repeat_rot_deg'], '6.3f'):>6}"
                             f" {r['repeat_status'] or '-':<4}")
            line += f" | {_num(r['fit_median_px'], '.2f')}"
            out.append(line)
    out.append("  1-sigma: precision estimated from this capture." if cards else
               "  +-pos, +-rot: 1-sigma of the pose from this capture (precision).")
    if has_repeat:
        out.append("  2nd pos, rot: how far the camera lands when the rig is calibrated again "
                   "(repeatability);")
        out.append("  'fail' means the change exceeds the uncertainty of both captures.")
    out.append("")

    out.append("Accuracy")
    o = report.get("overall_errors_px") or {}
    out.append(f"  fit to the images:  median {_num(o.get('median'), '.2f')} px, "
               f"95% {_num(o.get('p95'), '.2f')} px over all cameras")
    sp = [r["sigma_pos"] for r in others if r["sigma_pos"] is not None]
    sr = [r["sigma_rot_deg"] for r in others if r["sigma_rot_deg"] is not None]
    if sp and sr:
        worst = max(others, key=lambda r: r["sigma_rot_deg"] or 0)
        out.append(f"  precision (1-sigma): position {min(sp):.1f}-{max(sp):.1f} {lu}, "
                   f"rotation {min(sr):.3f}-{max(sr):.3f} deg (loosest: camera {worst['name']})")
    elif not others:
        out.append("  precision: not applicable (one camera, no pose relative to another camera)")
    elif (acceptance or {}).get("uncertainty_gate") == "off":
        out.append("  precision: not computed (uncertainty_gate off)")
    else:
        out.append("  precision: not computed (no camera-pair uncertainty in the result)")
    if has_repeat:
        checked = [r for r in others if r["repeat_status"] in ("pass", "fail")]
        good = [r for r in checked if r["repeat_status"] == "pass"]
        bad = [r for r in checked if r["repeat_status"] == "fail"]
        line = f"  repeatability (2nd capture): {len(good)} of {len(checked)} cameras agree"
        if good:
            line += (f", within {max(r['repeat_pos'] or 0 for r in good):.1f} {lu} / "
                     f"{max(r['repeat_rot_deg'] or 0 for r in good):.3f} deg")
        out.append(line)
        for r in sorted(bad, key=lambda r: -(r["repeat_rot_deg"] or 0)):
            out.append(f"    camera {r['name']} moved {_num(r['repeat_rot_deg'], '.3f')} deg / "
                       f"{_num(r['repeat_pos'], '.1f')} {lu} between captures")
    else:
        out.append("  repeatability: not checked (name a second capture in validate_config)")
    gt = (((report.get("metrics") or {}).get("accuracy") or {}).get("ground_truth")) or {}
    if gt.get("status") and gt.get("status") != "NOT_EVALUATED":
        s = gt.get("summary") or {}
        out.append(f"  against independent truth: {gt['status']}, worst rotation "
                   f"{_num(s.get('rotation_error_deg_max'), '.3f')} deg, worst camera centre "
                   f"{_num(s.get('camera_center_error_max'), '.4g')} "
                   f"{gt.get('length_unit', 'board units')}")
    else:
        out.append("  against independent truth: not supplied")
    out.append("")

    reasons = [r for r in decision.get("reasons") or [] if r.get("level") in ("block", "caution")]
    reasons.sort(key=lambda r: r.get("level") != "block")
    out.append("What to do")
    if not reasons:
        out.append("  nothing: the calibration can be used as it is"
                   if decision.get("decision") == "PROCEED" else
                   "  review the full report; no actionable reason was recorded")
    for i, r in enumerate(reasons[:5], 1):
        out += _wrapped(f"[{_LEVEL.get(r['level'], r['level'])}] {_first_sentence(r.get('what', ''))}",
                        f"  {i}. ", "     ")
        if r.get("fix"):
            out += _wrapped(r["fix"], "     -> ", "        ")
    if len(reasons) > 5:
        out.append(f"  ... and {len(reasons) - 5} more in calibration_report.txt")
    out.append("")
    out.append("Full details: calibration_report.txt")
    if width is not None:
        result = next(i for i, line in enumerate(out) if line.startswith("RESULT:"))
        out[result:result + 1] = [f"RESULT: {words}",
                                  f"  Cameras besides reference: {count}"]
        poses = next(i for i, line in enumerate(out)
                     if line.startswith("Where each camera is"))
        accuracy = out.index("Accuracy")
        actions = out.index("What to do")
        out = (out[:poses] + out[actions:-2] + [""] + out[accuracy:actions]
               + out[poses:accuracy] + out[-2:])
        wrapped = []
        for line in out:
            indent = len(line) - len(line.lstrip())
            wrapped.extend(textwrap.wrap(line, max(20, width),
                           subsequent_indent=' ' * (indent + 2),
                           break_long_words=True, break_on_hyphens=False) or [''])
        out = wrapped
    return "\n".join(out)


def evaluate_result_dir(path: str, unit: Optional[str] = None, *,
                        width: Optional[int] = None) -> str:
    """Render the page for a saved result folder (its report and acceptance files)."""
    rp = os.path.join(path, "calibration_report.json")
    if not os.path.isfile(rp):
        raise FileNotFoundError(f"no calibration_report.json in {path}")
    with open(rp) as f:
        report = json.load(f)
    acceptance = None
    ap = os.path.join(path, "calibration_acceptance.json")
    if os.path.isfile(ap):
        with open(ap) as f:
            acceptance = json.load(f)
    return render_evaluation(report, acceptance, unit or report.get("length_unit"), width=width)
