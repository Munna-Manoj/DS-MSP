"""The DS-MSP tools an assistant calls, and the server that offers them.

Eight tools cover the work: look at photos, calibrate a rig or one camera, follow a run, read a
result, convert a lens, export meshes and LUTs, and look up the API, config keys, models and
reason codes. Each runs the same command a person would run (and says which), and answers with
short JSON. Long commands run in the background (:mod:`ds_msp.agent.jobs`); every tool returns
within about 45 seconds, under the per-call limits of the assistants.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import jobs, lookup as lookup_mod, results
from .protocol import Prompt, Server, Tool, ToolError

#: Longest a tool waits for a command before leaving it in the background.
MAX_WAIT_S = 45.0

INSTRUCTIONS = """\
DS-MSP calibrates cameras: fisheye and ordinary lenses (models kb, ds, eucm, ucm, radtan), one \
camera, stereo pairs and rigs of up to 100 cameras, from ChArUco photos (one-camera runs also \
take checkerboard and AprilGrid). It does not calibrate LiDAR, IMU or radar: say so instead of \
improvising. Usual order: inspect_photos -> calibrate_rig (or calibrate_camera) -> job_status \
-> read_result -> export / convert_lens. Ask the user for the board's squares across and down \
and the measured square size with its unit; never guess them. Report the verdict (PROCEED, \
PROCEED_WITH_CAUTION, DO_NOT_USE) with its reasons and fixes, not only the pixel error. Every \
tool reply names the terminal command it ran, so the user can repeat it. Camera folders keep \
their own names in every result. Photos of one moment are paired by the part of their file \
names the cameras share, exactly or not at all; files that are not usable photos are set aside \
and reported, never moved. When a reply says needs_choice, ask the user that question and call \
again with choose. For Python API, config keys, models or reason codes call lookup instead of \
reading source files."""


def _path(value: Optional[str], what: str, *, must_exist: bool = True) -> Path:
    if not value:
        raise ToolError(f"{what} is required")
    p = Path(os.path.expanduser(str(value)))
    if not p.is_absolute():
        p = Path.cwd() / p
    if must_exist and not p.exists():
        raise ToolError(f"{what} {p} does not exist")
    return p


def _wait_or_background(output: Path, wait_seconds: Optional[float]) -> Dict[str, Any]:
    wait = MAX_WAIT_S if wait_seconds is None else max(0.0, min(float(wait_seconds), MAX_WAIT_S))
    st = jobs.wait(output, wait)
    return _finish(output, st)


def _finish(output: Path, st: Dict[str, Any]) -> Dict[str, Any]:
    if st["state"] == "running":
        st["next"] = "still running: call job_status with this output (wait_seconds up to 45)"
        return st
    if st["state"] == "failed" or st.get("exit_code") == 1:
        st["log_tail"] = jobs.log_tail(output)
        return st
    kind = results.kind(output)
    if kind == "rig":
        st["result"] = results.rig_summary(output)
    elif kind == "refused":
        st["result"] = results.refused_summary(output)
    elif kind == "camera":
        st["result"] = results.camera_summary(output)
    else:
        st["log_tail"] = jobs.log_tail(output, lines=8)
        st["files"] = sorted(p.name for p in output.iterdir() if p.name != jobs.JOB_DIR)[:40]
    return st


# -- inspect_photos ----------------------------------------------------------------------------
def _board_values(board: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not board:
        return {}
    keys = {"squares_x": "number_x_square", "squares_y": "number_y_square",
            "square_size": "square_size", "marker_size": "length_marker_abs",
            "boards": "number_board", "legacy": "charuco_legacy", "unit": "length_unit",
            "board_numbers": "boards_index"}
    unknown = sorted(set(board) - set(keys))
    if unknown:
        raise ToolError(f"board takes {', '.join(keys)}; not {', '.join(unknown)}")
    v: Dict[str, Any] = {}
    for k, key in keys.items():
        if board.get(k) not in (None, ""):
            v[key] = board[k]
    sq = float(v.get("square_size") or 0)
    if "number_x_square" not in v or "number_y_square" not in v:
        raise ToolError("board needs squares_x and squares_y: printed squares across and down "
                        "(not inner corners)")
    if sq <= 0:
        raise ToolError("board needs square_size: the measured side of one square, in board.unit")
    # The config describes the marker by its ratio to the square (length_square/length_marker);
    # the metric scale comes from square_size alone.
    marker = float(v.pop("length_marker_abs", 0) or 0)
    ratio = (marker / sq) if marker > 0 else 0.75
    if not 0.1 < ratio < 1.0:
        raise ToolError("marker_size must be smaller than square_size (same unit)")
    v["length_square"] = 1.0
    v["length_marker"] = round(ratio, 6)
    if "boards_index" in v:
        numbers = v["boards_index"]
        numbers = [numbers] if isinstance(numbers, (int, float, str)) else list(numbers)
        if not all(str(n).strip().isdigit() for n in numbers):
            raise ToolError("board_numbers are whole numbers, one per board")
        v["boards_index"] = [int(n) for n in numbers]
        v.setdefault("number_board", len(v["boards_index"]))
        if int(v["number_board"]) != len(v["boards_index"]):
            raise ToolError("give one board number per board (board_numbers and boards differ)")
    return v


class NeedsChoice(Exception):
    """Two usable kinds of photo pair equally well in a camera: the user picks (``choose``)."""

    def __init__(self, plan: Dict[str, Any]):
        super().__init__("a choice of photos is needed")
        self.plan = plan


def _camera_files(root: Path, names: List[str], photo_glob: Optional[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for name in names:
        src = root if name == "." else root / name
        if not src.is_dir():
            raise ToolError(f"{name} is not a folder in {root}")
        found = src.glob(photo_glob) if photo_glob else src.iterdir()
        out[name] = sorted(str(f) for f in found if f.is_file())
        if not out[name]:
            raise ToolError(f"no file in {name}" + (f" matches {photo_glob!r}" if photo_glob else ""))
    return out


def _stage(root: Path, names: List[str], under: Path, photo_glob: Optional[str] = None,
           frame_pattern: Optional[str] = None, choose: Optional[Dict[str, str]] = None
           ) -> Tuple[Path, Dict[str, Any]]:
    """Camera folders ``Cam_001``... under ``under``, holding links to the photos of the
    subfolders ``names`` of ``root``; the photo folders themselves are never changed.

    The photos are chosen and matched by :func:`ds_msp.io.frame_keys.plan_photos`, with a file
    judged a photo by the same test as Studio and the rig run
    (:func:`ds_msp.detect.photo_set.unreadable`, ADR-0047): files that are not usable photos
    (other types, raw or depth data the detector cannot decode) are set aside, and the photos of
    one moment get one frame number from the part of their names the cameras share. Each link
    is named by that number (``000012.png``) and the lineup file records the shared part, so
    results can name a frame the way the user finds its photos. With ``frame_pattern`` the
    photos keep their names and the pattern reads the frame number. Raises
    :class:`NeedsChoice` when the user must pick between two usable kinds of photo."""
    from ..detect.photo_set import unreadable
    from ..io.frame_keys import plan_photos
    from ..studio.lineup import LINEUP_FILE, WORK_DIR, _digest

    files = _camera_files(root, names, photo_glob)
    try:
        plan = plan_photos(files, readable=unreadable, choose=choose)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    if not plan.ok:
        raise NeedsChoice(plan.to_dict())
    info: Dict[str, Any] = {"photos": plan.reason} if plan.set_aside else {}
    if plan.set_aside:
        info["set_aside"] = {c: [{k: x[k] for k in ("kind", "count", "why")} for x in v]
                             for c, v in plan.set_aside.items()}
    match = plan.match
    if not frame_pattern:
        if match is None or not match.ok:
            raise ToolError((match.reason if match is not None else plan.reason)
                            + " Give frame_pattern (a regex with a group named frame) to say "
                              "which part of the names is the frame number.")
        info["frames"] = match.reason
    dest = under / WORK_DIR / _digest([str(root), list(names), photo_glob or "",
                                       frame_pattern or "", sorted((choose or {}).items())])
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    cams = []
    for k, name in enumerate(names):
        cam = dest / f"Cam_{k + 1:03d}"
        cam.mkdir()
        chosen = plan.chosen.get(name) or []
        for path in chosen:
            p = Path(path)
            if frame_pattern or match is None:
                link = cam / p.name
            else:
                link = cam / f"{match.frame_of[name][path]:06d}{p.suffix}"
            os.symlink(p.resolve(), link)
        cams.append({"camera": cam.name, "folder": name, "files": len(chosen)})
    doc: Dict[str, Any] = {"root": str(root), "cameras": cams}
    if photo_glob:
        doc["photo_glob"] = photo_glob
    if match is not None and match.ok and not frame_pattern:
        doc["frames_by"] = match.key
        doc["frame_labels"] = {str(i): t for i, t in match.frame_label.items()}
    if plan.set_aside:
        doc["set_aside"] = plan.set_aside
    (dest / LINEUP_FILE).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return dest, info


def _choice(plan: Dict[str, Any]) -> Dict[str, Any]:
    """The question for the user when two usable kinds of photo pair equally well."""
    return {"question": plan.get("question"), "reason": plan.get("reason"),
            "how": "ask the user which kind of photo each listed camera should use, then call "
                   "again with choose={camera: kind} (a kind or one of its file names)"}


def _clean(messages: List[str], staged: Optional[Path]) -> List[str]:
    """Problems with the temporary link folder replaced by camera names, repeats folded."""
    out: List[str] = []
    seen: Dict[str, int] = {}
    for m in messages:
        if staged is not None:
            m = m.replace(str(staged) + os.sep, "")
        key = re.sub(r"Cam_\d{3}", "Cam_###", m)
        key = re.sub(r"'[^']*'", "'…'", key)
        if key in seen:
            seen[key] += 1
            continue
        seen[key] = 1
        out.append(m)
    folded = [m + (f" (and {seen[k] - 1} more cameras alike)" if seen[k] > 1 else "")
              for m, k in zip(out, list(seen))]
    return folded[:6]


def _types(folder: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        for f in folder.iterdir():
            if f.is_file():
                ext = f.suffix.lower().lstrip(".") or "(none)"
                out[ext] = out.get(ext, 0) + 1
    except OSError:
        pass
    return out


def inspect_photos(folder: str, cameras: Optional[List[str]] = None, cam_prefix: Optional[str] = None,
                   frame_pattern: Optional[str] = None, photo_glob: Optional[str] = None,
                   board: Optional[Dict[str, Any]] = None,
                   choose: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    from ..studio import photos

    root = _path(folder, "folder")
    if not root.is_dir():
        raise ToolError(f"{root} is not a folder")
    scan = photos.scan_photos(str(root), cam_prefix, frame_pattern)
    out: Dict[str, Any] = {"folder": str(root)}
    tmp: Optional[str] = None
    try:
        staged: Optional[Path] = None
        if cameras or photo_glob or scan.get("needs_lineup") or not scan.get("cameras"):
            folders = [f for f in scan.get("folders") or [] if f.get("images")]
            if not folders and scan.get("direct_images"):
                folders = [{"name": ".", "images": scan["direct_images"]}]
            if not folders and scan.get("cameras"):
                folders = [{"name": c["folder"], "images": c["images"]} for c in scan["cameras"]]
            names = list(cameras) if cameras else [f["name"] for f in folders]
            if not names:
                raise ToolError("no photos in this folder or its subfolders")
            if scan.get("needs_lineup") or cameras:
                out["layout"] = ("not Cam_001, Cam_002 ...: give calibrate_rig these folder names "
                                 "as `cameras`, in camera order; they are linked, never renamed")
            out["folders"] = [{"name": f.get("name"), "files": _types(root / f["name"]),
                               "size": [f.get("width"), f.get("height")] if f.get("width") else None}
                              for f in folders]
            tmp = tempfile.mkdtemp(prefix="dsmsp-inspect-")
            try:
                staged, info = _stage(root, names, Path(tmp), photo_glob, frame_pattern, choose)
            except NeedsChoice as need:
                out["needs_choice"] = _choice(need.plan)
                return out
            out.update(info)
            scan = photos.scan_photos(str(staged), "Cam_", frame_pattern)
            user_names = {f"Cam_{i + 1:03d}": n for i, n in enumerate(names)}
            where = str(staged)
            staged = staged.resolve()
        else:
            where = str(root)
            user_names = {}

        def named(text: str) -> str:           # internal Cam_001 folders -> the user's names
            return re.sub(r"Cam_\d{3}", lambda m: user_names.get(m.group(0), m.group(0)), text)

        out["number_camera"] = scan.get("number_camera")
        out["cameras"] = [{"camera": named(str(c.get("folder"))),
                           **{k: c.get(k) for k in ("images", "frames", "width", "height")}}
                          for c in scan.get("cameras") or []]
        out["frames_shared_by_2plus_cameras"] = scan.get("shared_frames")
        if scan.get("problems"):
            out["problems"] = [named(m) for m in _clean(scan["problems"], staged)]
        if scan.get("notes"):
            out.setdefault("notes", []).extend(named(m) for m in _clean(scan["notes"], staged))
        values = {"number_camera": scan.get("number_camera") or 1, "cam_prefix": "Cam_"}
        if board:
            values.update(_board_values(board))
            chk = photos.check_board(where, values, per_camera=3, max_cameras=12)
            if chk.get("found"):          # detect every photo in the background for the run
                photos.warm_detections(where, values)
            out["board_check"] = {"found_in": f"{chk.get('found')}/{chk.get('tried')} photos tried",
                                  "message": chk.get("message"),
                                  "per_camera": [{"camera": (names[c["index"]] if staged is not None
                                                             and c.get("index") is not None
                                                             and c["index"] < len(names)
                                                             else c.get("index")),
                                                  "found": c.get("found"),
                                                  "tried": c.get("tried"), "corners_max": c.get("corners_max")}
                                                 for c in chk.get("cameras") or []]}
        else:
            guess = photos.find_board(where, values, photos=36)
            out["board_guess"] = {k: guess.get(k) for k in ("ok", "number_x_square", "number_y_square",
                                                            "boards_seen", "boards_index",
                                                            "marker_fill", "message")}
            if guess.get("boards_index") and guess["boards_index"] != list(range(len(guess["boards_index"]))):
                out["board_guess"]["board_numbers"] = guess["boards_index"]
                out["board_guess"]["message"] = (str(guess.get("message") or "") + " The markers "
                                                 f"are those of printed board number(s) "
                                                 f"{guess['boards_index']}: pass board.board_numbers.")
            out["board_guess"]["note"] = ("squares across/down read from ChArUco markers; the "
                                          "square size cannot be seen in photos: ask the user")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


# -- calibrate_rig -----------------------------------------------------------------------------
def _new_output(output: str) -> Path:
    """The folder a tool writes into: new, or empty. These tools never write into a folder that
    holds anything, and have no option to, so no result or file of the user can be replaced.
    What a refused call left (photo links, no job started) does not count."""
    out = _path(output, "output", must_exist=False)
    if out.exists() and not out.is_dir():
        raise ToolError(f"output {out} is a file")
    if out.is_dir():
        if jobs.claimed(out):
            try:
                running = jobs.status(out)["state"] == "running"
            except (FileNotFoundError, ValueError):
                running = False
            if running:
                raise ToolError(f"a calibration is still running in {out}: call job_status")
        if jobs.claimed(out) or any(p.name != jobs.JOB_DIR for p in out.iterdir()):
            raise ToolError(f"{out} is not empty and is never overwritten: choose a new output "
                            f"folder (read_result shows a result it holds)")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _leave(out: Path, made: bool) -> None:
    """Take back what this call put in ``out`` when nothing runs: the photo links of a job that
    never started, and the folder when this call made it and that leaves it empty."""
    jd = jobs.job_dir(out)
    if jd.is_dir() and not jobs.claimed(out):
        shutil.rmtree(jd, ignore_errors=True)
    if made:
        with contextlib.suppress(OSError):
            out.rmdir()                                    # only an empty folder


def _already(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The answer when the photos were already calibrated with these settings: nothing ran."""
    return {"state": "already_calibrated", "result": entry["folder"],
            "decision": entry.get("decision"), "exit_code": entry.get("exit_code"),
            "calibrated_utc": entry.get("created_utc"),
            "next": "nothing was run: read_result with result=<that folder> reads the earlier "
                    "result; call again with again=true to calibrate anyway"}


def calibrate_rig(output: str, photos: Optional[str] = None, cameras: Optional[List[str]] = None,
                  board: Optional[Dict[str, Any]] = None, models: Optional[List[str]] = None,
                  config: Optional[str] = None, settings: Optional[Dict[str, Any]] = None,
                  photo_glob: Optional[str] = None,
                  wait_seconds: Optional[float] = None,
                  choose: Optional[Dict[str, str]] = None,
                  again: bool = False) -> Dict[str, Any]:
    from ..studio import configio

    if config:
        cfg_in = _path(config, "config")
        values = configio.read_values(cfg_in.read_text(encoding="utf-8"))
        base = cfg_in.parent
        for key in configio.PATH_KEYS:                     # relative paths: from the config's folder
            if values.get(key) and not os.path.isabs(str(values[key])):
                values[key] = str((base / str(values[key])).resolve())
    else:
        values = {}
    if photos or cameras:
        if not photos:
            raise ToolError("cameras needs photos: the folder that holds those subfolders")
        values["root_path"] = str(_path(photos, "photos"))
    if not values.get("root_path") and not values.get("keypoints_path"):
        raise ToolError("give photos (a folder with one subfolder per camera) or a config file")
    values.update(_board_values(board))
    if models:
        values["camera_models"] = list(models)
    for k, v in (settings or {}).items():
        values[k] = v
    made = not _path(output, "output", must_exist=False).exists()
    out = _new_output(output)
    jd = jobs.job_dir(out)
    jd.mkdir(parents=True, exist_ok=True)
    notes: List[str] = []
    if not cameras and values.get("root_path") and not config:
        from ..studio.photos import scan_photos
        scan = scan_photos(str(values["root_path"]), values.get("cam_prefix"))
        cameras = ([c["folder"] for c in scan.get("cameras") or []] if not scan.get("needs_lineup")
                   else [f["name"] for f in scan.get("folders") or [] if f.get("images")]) or None
        if cameras and scan.get("needs_lineup"):
            notes.append("cameras in folder-name order (the first is the reference): "
                         + ", ".join(cameras) + "; pass `cameras` for another order")
    if cameras:
        try:
            staged, info = _stage(Path(values["root_path"]), list(cameras), jd, photo_glob,
                                  values.get("frame_pattern"), choose)
        except NeedsChoice as need:
            return {"state": "needs_choice", **_choice(need.plan)}
        values["root_path"] = str(staged)
        values["cam_prefix"] = "Cam_"
        notes.extend(str(v) for k, v in info.items() if k in ("photos", "frames"))
    if values.get("root_path") and not values.get("number_camera"):
        from ..studio.photos import scan_photos
        scan = scan_photos(str(values["root_path"]), values.get("cam_prefix"), values.get("frame_pattern"))
        if scan.get("needs_lineup") or not scan.get("number_camera"):
            raise ToolError("the photo folder is not laid out as Cam_001, Cam_002 ...: pass "
                            "`cameras` (the subfolder names in camera order); inspect_photos lists them. "
                            + " ".join(scan.get("problems") or []))
        values["number_camera"] = scan["number_camera"]
    values["save_path"] = str(out)
    for key in ("number_x_square", "number_y_square", "square_size"):
        if not values.get(key):
            raise ToolError(f"{key} is not set: pass board (squares_x, squares_y, square_size)")
    clean, problems = configio.check_values(values)
    if problems:
        raise ToolError("config problems: " + "; ".join(f"{p['key']} {p['message']}" for p in problems))
    kp = clean.get("keypoints_path")
    if kp and (Path(str(kp)).parent / "calibrated_objects_data.yml").is_file():
        notes.append("keypoints_path has calibrated_objects_data.yml beside it: that board shape "
                     "is reused and not reconstructed; copy the keypoints to an empty folder to "
                     "rebuild it")
    # In the result folder, as Studio writes it: the run takes its name (the report's title) from
    # this folder, and the result keeps the settings that made it.
    cfg_path = out / "calib_param.yml"
    configio.write_config(cfg_path, clean)
    check = configio.load_check(cfg_path)
    if not check["ok"]:
        cfg_path.unlink()                                  # the folder is free for the next call
        raise ToolError(f"the config was refused: {check['error']}")
    notes.extend(check["warnings"])
    if not again:
        from ..rig.cli import earlier_result
        try:
            earlier = earlier_result(str(cfg_path))
        except (OSError, ValueError):
            earlier = None                                 # the run itself reports what is wrong
        if earlier is not None:
            cfg_path.unlink()
            _leave(out, made)
            return _already(earlier)
    cmd = [sys.executable, "-m", "ds_msp.rig.cli", "--config", str(cfg_path), "--quiet",
           "--progress-file", str(jd / "progress.jsonl")] + (["--again"] if again else [])
    shown = (f"ds-msp-calibrate-rig --config {shlex.quote(str(cfg_path))} --quiet"
             + (" --again" if again else ""))
    jobs.start(cmd, out, kind="rig", display=shown)
    st = _wait_or_background(out, wait_seconds)
    st["config"] = str(cfg_path)
    if notes:
        st["notes"] = notes
    return st


# -- calibrate_camera --------------------------------------------------------------------------
def calibrate_camera(images: str, output: str, board_type: str, rows: int, cols: int,
                     square_size: float, model: str = "kb", pattern: Optional[str] = None,
                     wait_seconds: Optional[float] = None, again: bool = False) -> Dict[str, Any]:
    src = _path(images, "images")
    made = not _path(output, "output", must_exist=False).exists()
    out = _new_output(output)
    if board_type not in ("checkerboard", "charuco", "aprilgrid"):
        raise ToolError("board_type is checkerboard, charuco or aprilgrid")
    cmd_args = [str(src), "--board", board_type, "--rows", str(int(rows)), "--cols", str(int(cols)),
                "--square-size", repr(float(square_size)), "--model", model,
                "--save-dir", str(out), "--quiet"]
    if pattern:
        cmd_args += ["--pattern", pattern]
    if again:
        cmd_args.append("--again")
    else:
        from ..calib.cli import earlier_result
        try:
            earlier = earlier_result(cmd_args)
        except (OSError, ValueError, SystemExit):
            earlier = None                                 # the run itself reports what is wrong
        if earlier is not None:
            _leave(out, made)
            return _already(earlier)
    cmd = [sys.executable, "-m", "ds_msp.calib.cli", *cmd_args]
    jobs.start(cmd, out, kind="camera", display="ds-msp-calibrate " + shlex.join(cmd_args))
    return _wait_or_background(out, wait_seconds)


# -- job_status / read_result ------------------------------------------------------------------
def job_status(output: str, wait_seconds: Optional[float] = None) -> Dict[str, Any]:
    out = _path(output, "output")
    try:
        wait = 0.0 if wait_seconds is None else max(0.0, min(float(wait_seconds), MAX_WAIT_S))
        st = jobs.wait(out, wait)
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from None
    return _finish(out, st)


def read_result(result: str, camera: Optional[Any] = None) -> Dict[str, Any]:
    folder = _path(result, "result")
    kind = results.kind(folder)
    if camera is not None:
        if kind != "rig":
            raise ToolError("camera detail needs a rig result (calibration_report.json)")
        return results.camera_detail(folder, camera)
    if kind == "rig":
        return results.rig_summary(folder)
    if kind == "refused":
        return results.refused_summary(folder)
    if kind == "camera":
        return results.camera_summary(folder)
    found = results.find_results(folder)
    if not found:
        raise ToolError(f"no calibration result in or under {folder}")
    return {"results_under": str(folder), "results": found,
            "next": "call read_result with one of these result folders"}


# -- convert / export --------------------------------------------------------------------------
def _run_quick(cmd_args: List[str], module: str, shown: str, out: Path,
               wait_seconds: Optional[float]) -> Dict[str, Any]:
    cmd = [sys.executable, "-m", module, *cmd_args]
    jobs.start(cmd, out, kind="export", display=shown + " " + shlex.join(cmd_args))
    st = _wait_or_background(out, wait_seconds)
    if st["state"] == "finished" and st.get("exit_code") == 0:
        st.pop("meaning", None)
        st["printed"] = jobs.log_tail(out, lines=20)
        st["written"] = sorted(str(p.relative_to(out)) for p in out.rglob("*")
                               if p.is_file() and jobs.JOB_DIR not in p.parts)[:60]
    return st


def convert_lens(lens: str, to: str, output: str, max_fov_deg: Optional[float] = None) -> Dict[str, Any]:
    src = _path(lens, "lens")
    out = _new_output(output)
    name = src.stem if src.suffix else "lens"
    args = ["--lensinfo", str(src), "--to", to, "--output", str(out / f"{name}_{to}.dsl")]
    if max_fov_deg:
        args += ["--max-fov", str(float(max_fov_deg))]
    return _run_quick(args, "ds_msp.convert_cli", "ds-msp convert", out, None)


def export(source: str, output: str, ldc: bool = False, isaac_lut: bool = False,
           cameras: Optional[List[str]] = None, ldc_balance: Optional[float] = None,
           ldc_output_size: Optional[List[int]] = None,
           wait_seconds: Optional[float] = None) -> Dict[str, Any]:
    src = _path(source, "source")
    if not (ldc or isaac_lut):
        raise ToolError("choose ldc=true (TI LDC mesh) and/or isaac_lut=true (Isaac Sim LUT)")
    out = _new_output(output)
    args = ["--input", str(src), "--output-dir", str(out)]
    if ldc:
        args.append("--ldc")
    if isaac_lut:
        args.append("--isaac-lut")
    for c in cameras or []:
        args += ["--camera", str(c)]
    if ldc_balance is not None:
        args += ["--ldc-balance", str(float(ldc_balance))]
    if ldc_output_size:
        args += ["--ldc-output-size", str(int(ldc_output_size[0])), str(int(ldc_output_size[1]))]
    return _run_quick(args, "ds_msp.export_cli", "ds-msp export", out, wait_seconds)


def lookup(topic: str, query: str = "") -> Dict[str, Any]:
    return lookup_mod.lookup(topic, query)


# -- schemas -----------------------------------------------------------------------------------
_S, _I, _N, _B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
_LIST = {"type": "array", "items": {"type": "string"}}
_WAIT = {"type": "number", "description": "seconds to wait for the end, up to 45 (default 45)"}
_AGAIN = {"type": "boolean", "description": "calibrate even when these photos were already "
          "calibrated with these settings (otherwise the earlier result is returned and "
          "nothing runs)"}
_FRAME = {"type": "string", "description": "regex searched in each file name WITHOUT extension; "
          "group 'frame' = integer frame number shared by all cameras"}
_GLOB = {"type": "string", "description": "optional: use only files matching this glob. Not "
         "needed for mixed folders: files that are not usable photos (other types, depth or "
         "raw images) are set aside automatically and reported"}
_CHOOSE = {"type": "object", "additionalProperties": {"type": "string"},
           "description": "only after an answer with needs_choice: {camera folder: kind or one "
                          "of its file names}, as the user picked"}
_BOARD = {"type": "object", "description": "ChArUco board as printed",
          "properties": {"squares_x": {**_I, "description": "squares across (not inner corners)"},
                         "squares_y": {**_I, "description": "squares down"},
                         "square_size": {**_N, "description": "measured side of one square"},
                         "unit": {"type": "string", "enum": ["m", "cm", "mm"]},
                         "marker_size": {**_N, "description": "marker side, same unit (default 0.75 x square)"},
                         "boards": {**_I, "description": "boards in a rigid target (default 1)"},
                         "legacy": {**_B, "description": "board drawn before OpenCV 4.7 (default true)"},
                         "board_numbers": {"type": "array", "items": _I,
                                           "description": "printed board number of each board, when its "
                                                          "markers do not start at 0 (inspect_photos "
                                                          "reports them); default 0, 1, ..."}}}


def _schema(props: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def build_server() -> Server:
    from .. import __version__

    server = Server("ds-msp", __version__, INSTRUCTIONS)
    add = server.add_tool
    add(Tool("inspect_photos",
             "Inspect a photo folder before calibrating: cameras found, photos and frames per "
             "camera, frames shared between cameras, layout problems, and the ChArUco squares "
             "across/down read from the markers (or, with `board`, how often that board is "
             "detected). Read-only.",
             _schema({"folder": {**_S, "description": "folder with one subfolder of photos per camera"},
                      "cameras": {**_LIST, "description": "subfolder names in camera order, if not Cam_001..."},
                      "cam_prefix": _S, "frame_pattern": _FRAME, "photo_glob": _GLOB, "choose": _CHOOSE,
                      "board": _BOARD}, ["folder"]),
             inspect_photos, title="Inspect calibration photos"))
    add(Tool("calibrate_rig",
             "Calibrate 1 to 100 cameras from ChArUco photos (lenses and camera poses) and get "
             "the verdict. Give photos+board (+cameras order, +models) or a calib_param.yml "
             "`config`; `settings` sets any config key (lookup topic=config). Runs in the "
             "background; returns the result when done within wait_seconds, else poll job_status.",
             _schema({"output": {**_S, "description": "new or empty folder for the result; nothing is ever overwritten"},
                      "photos": _S, "cameras": _LIST, "board": _BOARD,
                      "models": {"type": "array", "items": {"type": "string",
                                 "enum": ["kb", "ds", "eucm", "ucm", "radtan"]},
                                 "description": "one model for all, or one per camera"},
                      "config": {**_S, "description": "existing calib_param.yml"},
                      "settings": {"type": "object", "description": "config keys to set, e.g. "
                                   "frame_pattern, cam_params_path, fix_intrinsic, validate_config"},
                      "photo_glob": _GLOB, "choose": _CHOOSE, "again": _AGAIN,
                      "wait_seconds": _WAIT}, ["output"]),
             calibrate_rig, read_only=False, title="Calibrate cameras (rig)"))
    add(Tool("calibrate_camera",
             "Calibrate one camera's lens (intrinsics only, no verdict) from checkerboard, "
             "ChArUco or AprilGrid photos with ds-msp-calibrate. rows/cols are INNER corners "
             "(a 7x7-square board is 6x6); AprilGrid: tags. For ChArUco prefer calibrate_rig, "
             "which also gives the verdict.",
             _schema({"images": {**_S, "description": "folder of this camera's photos"},
                      "output": _S, "board_type": {"type": "string",
                                                   "enum": ["checkerboard", "charuco", "aprilgrid"]},
                      "rows": _I, "cols": _I, "square_size": _N,
                      "model": {"type": "string", "enum": ["kb", "ds", "eucm", "ucm", "radtan"]},
                      "pattern": {**_S, "description": "file glob, default *"},
                      "again": _AGAIN, "wait_seconds": _WAIT},
                     ["images", "output", "board_type", "rows", "cols", "square_size"]),
             calibrate_camera, read_only=False, title="Calibrate one camera"))
    add(Tool("job_status",
             "Progress of a calibration or export started by these tools (its output folder), "
             "optionally waiting up to 45 s; when finished, the verdict and result summary.",
             _schema({"output": _S, "wait_seconds": _WAIT}, ["output"]),
             job_status, title="Calibration progress"))
    add(Tool("read_result",
             "Summarize a DS-MSP result folder: decision, reasons with fixes, per-camera pose, "
             "uncertainty and fit, files. With `camera`: that camera's lens, errors, worst "
             "frames and error pattern. A folder holding several results lists them. Read-only.",
             _schema({"result": _S, "camera": {"type": ["string", "integer"],
                                                         "description": "camera name (folder name) or number from 0"}}, ["result"]),
             read_result, title="Read a calibration result"))
    add(Tool("convert_lens",
             "Convert a calibrated lens (.dsl lens file or lens.png) to another camera model "
             "without new photos; reports the fit error.",
             _schema({"lens": _S, "to": {"type": "string", "enum": ["kb", "ds", "eucm", "ucm", "radtan"]},
                      "output": _S, "max_fov_deg": _N}, ["lens", "to", "output"]),
             convert_lens, read_only=False, title="Convert a lens model"))
    add(Tool("export",
             "Export a calibration (result folder, calibrated_cameras_data.yml or lens file) "
             "as TI LDC meshes and/or Isaac Sim lens LUTs.",
             _schema({"source": _S, "output": _S, "ldc": _B, "isaac_lut": _B, "cameras": _LIST,
                      "ldc_balance": {**_N, "description": "0 keep all pixels .. 1 no black border"},
                      "ldc_output_size": {"type": "array", "items": _I},
                      "wait_seconds": _WAIT}, ["source", "output"]),
             export, read_only=False, title="Export LDC mesh / Isaac LUT"))
    add(Tool("lookup",
             "Answers about DS-MSP from the installed release, instead of reading source: "
             "topic=api (query: a name like load_camera, or words), config (calib_param.yml "
             "keys), models (parameter order), reasons (verdict reason codes and fixes), skills.",
             _schema({"topic": {"type": "string", "enum": list(lookup_mod.TOPICS)},
                      "query": _S}, ["topic"]),
             lookup, title="Look up API, config, models, reasons"))
    for prompt in _prompts():
        server.add_prompt(prompt)
    return server


def _prompts() -> List[Prompt]:
    def calibrate(folder: str = "") -> str:
        return (f"Calibrate the cameras whose photos are in {folder or '<ask me for the folder>'} with "
                "DS-MSP. First call inspect_photos, then ask me for the board's squares across and "
                "down and the measured square size with its unit, then calibrate_rig, follow it with "
                "job_status and report the verdict with its reasons and fixes.")

    def learn(topic: str = "") -> str:
        return ("Teach me camera calibration with DS-MSP, step by step, using the ds-msp-learn skill"
                + (f", starting with {topic}" if topic else "") +
                ". Check my understanding after each step and use real runs, not made-up numbers.")

    def diagnose(result: str = "") -> str:
        return (f"Read the DS-MSP result in {result or '<ask me for the folder>'} with read_result, "
                "explain the verdict in plain words, look at the worst cameras with read_result "
                "camera=<i>, and tell me exactly what to capture or change.")

    return [Prompt("calibrate", "Calibrate cameras from a photo folder", calibrate,
                   [{"name": "folder", "description": "photo folder", "required": False}]),
            Prompt("learn", "Learn camera calibration with DS-MSP", learn,
                   [{"name": "topic", "description": "e.g. lens models, rig poses", "required": False}]),
            Prompt("diagnose", "Explain a result and what to fix", diagnose,
                   [{"name": "result", "description": "result folder", "required": False}])]
