"""Calibrations started from Studio.

A job is one run of the rig CLI in its own process: Studio writes ``calib_param.yml`` into a
new result folder, starts ``python -m ds_msp.rig.cli --config <that file>`` there, and follows
it through the CLI's progress log (:mod:`ds_msp.rig.progress`) and its terminal output. The
calibration is therefore the CLI's own, with the files the CLI writes; Studio adds three files
of its own to the folder: the job record, the captured output and the progress log.

Jobs run one at a time, in the order they were started: a calibration uses every core, and two
at once only slow each other down. Cancelling stops the process; what it had written stays in
the folder.

One camera folder is a single-camera (intrinsics) calibration, two a stereo pair, more a
multi-camera rig: the same job, the same CLI (ADR-0038). Each camera's starting lens can come
from an earlier result or a calibration file (``lens_sources``); the library resolves those into
the one lens file the CLI reads.

A job record written by another Studio version loads as long as the fields this version needs
are there: fields it does not know are ignored.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import configio, lineup
from .paths import result_path

JOB_FILE = "studio_job.json"
LOG_FILE = "studio_run.log"
PROGRESS_FILE = "studio_progress.jsonl"
REPORT_FILE = "calibration_report.json"

ACTIVE = ("queued", "running")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_COUNTER_LINE = re.compile(r"^(\[\w+\] cam \d+:) \d+/\d+")
_ERROR_LINE = re.compile(r"^(?:[\w.]+\.)?(\w*(?:Error|Exception)): (.+)$")
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "Detection", "Reprojection"}


class JobError(ValueError):
    """A job could not be created; ``problems`` lists ``{"key", "message"}`` entries."""

    def __init__(self, message: str, problems: Optional[List[Dict[str, str]]] = None):
        super().__init__(message)
        self.problems = problems or []


class AlreadyCalibrated(JobError):
    """These photos were already calibrated with these settings and this release
    (:mod:`ds_msp.io.results_ledger`); nothing was created. ``already`` is the earlier result:
    ``folder``, ``decision``, ``exit_code``, ``created_utc`` and ``id`` (its Studio id, or
    ``None`` when it is outside the folders Studio was started with)."""

    def __init__(self, already: Dict[str, Any]):
        super().__init__("These photos were already calibrated with these settings.")
        self.already = already


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def folder_name(name: str) -> str:
    """A result-folder name from what the user typed: spaces become ``_``; anything else that
    is not a letter, digit, ``.``, ``_`` or ``-`` is refused, not silently changed."""
    text = re.sub(r"\s+", "_", str(name).strip())
    if not _NAME.match(text) or text in (".", ".."):
        raise JobError("Give the calibration a name made of letters, digits, '.', '_' or '-' "
                       "(up to 80 characters, not starting with a dot).",
                       [{"key": "name", "message": "is not a usable folder name"}])
    return text


@dataclass
class Job:
    id: str
    name: str
    state: str                       # queued, running, done, failed, cancelled, interrupted
    created_utc: str
    command: List[str]
    started_utc: Optional[str] = None
    finished_utc: Optional[str] = None
    exit_code: Optional[int] = None
    error: Optional[str] = None
    pid: Optional[int] = None
    repeat_of: Optional[str] = None      # id of the result this job repeats, if it is a repeat
    reused_from: Optional[str] = None    # id of the result whose detections this job reuses
    kind: str = "rig"                    # "rig" calibration, or "export" (ds-msp export)
    folder: Path = field(default=Path("."), repr=False, compare=False)

    def record(self) -> Dict[str, Any]:
        doc = asdict(self)
        doc.pop("folder")
        return doc

    def save(self) -> None:
        tmp = result_path(self.folder, JOB_FILE + ".tmp")
        tmp.write_text(json.dumps(self.record(), indent=1), encoding="utf-8")
        os.replace(tmp, self.folder / JOB_FILE)


class _Progress:
    """Reads a progress log a piece at a time and keeps the summary a page shows."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.rest = b""
        self.summary: Dict[str, Any] = {"phase": "starting", "stage": None, "stage_index": 0,
                                        "stages": [], "detect": None, "save": None,
                                        "iter": None, "elapsed": None, "history": []}

    def update(self) -> Dict[str, Any]:
        try:
            with open(result_path(self.path.parent, self.path.name), "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return self.summary
        self.offset += len(data)
        lines = (self.rest + data).split(b"\n")
        self.rest = lines.pop()
        s = self.summary
        for raw in lines:
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            s["elapsed"] = ev.get("t", s["elapsed"])
            kind = ev.get("event")
            if kind == "detect":
                s["phase"], s["detect"] = "detecting", ev.get("cameras")
            elif kind == "scene":
                s["phase"] = "solving"
                s["scene"] = {"cameras": ev.get("cameras"), "observations": ev.get("observations")}
            elif kind == "stage":
                name = str(ev.get("name", ""))
                s["phase"] = "saving" if name.startswith("(save)") else "solving"
                s["stage"], s["stage_index"], s["iter"] = name, ev.get("index", 0), None
                s["stages"].append({"name": name, "t": ev.get("t")})
            elif kind == "iter":
                s["iter"] = {k: ev.get(k) for k in ("it", "max_iter", "rms", "cost")}
                if ev.get("rms") is not None:
                    s["history"].append([ev.get("t"), ev["rms"]])
                    if len(s["history"]) > 400:               # keep the curve light to send
                        s["history"] = s["history"][::2]
            elif kind == "save":
                s["phase"], s["save"] = "saving", ev.get("cameras")
            elif kind == "done":
                s["phase"], s["final_rms"] = "done", ev.get("rms")
        return s


def log_tail(path: Path, max_lines: int = 200, max_bytes: int = 48_000) -> List[str]:
    """The last lines of captured terminal output, as a terminal would show them: each line
    keeps what followed its last carriage return, colour codes are removed, and a run of
    per-camera counter lines (``[detect] cam 0: 7/30 ...``) keeps each camera's latest."""
    try:
        with open(result_path(path.parent, path.name), "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    out: List[str] = []
    counters: Dict[str, int] = {}            # counter prefix -> its place in the current run
    for line in text.split("\n"):
        line = _ANSI.sub("", line.rstrip("\r").rsplit("\r", 1)[-1]).rstrip()
        if not line:
            continue
        m = _COUNTER_LINE.match(line)
        if m is None:
            counters = {}
            out.append(line)
        elif m.group(1) in counters:
            out[counters[m.group(1)]] = line
        else:
            counters[m.group(1)] = len(out)
            out.append(line)
    return out[-max_lines:]


def error_headline(lines: Sequence[str]) -> Optional[str]:
    """The message of the exception that ended a run, from its captured output."""
    for line in reversed(lines):
        m = _ERROR_LINE.match(line.strip())
        if m:
            text = m.group(2).strip()
            return text[:1].upper() + text[1:]
    return None


class JobManager:
    """Creates, runs, follows and cancels calibration jobs under ``roots``."""

    def __init__(self, roots: Sequence[Path], *, python: Optional[str] = None,
                 max_depth: int = 6, anywhere: bool = False):
        self.roots = [Path(r) for r in roots]
        self.anywhere = anywhere             # may read inputs outside the roots
        self.python = python or sys.executable
        self._jobs: Dict[str, Job] = {}
        self._progress: Dict[str, _Progress] = {}
        self._procs: Dict[str, subprocess.Popen] = {}
        self._cancel: set = set()
        self._lock = threading.RLock()
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._discover(max_depth)

    # -- ids and folders -------------------------------------------------------------------
    def _id(self, folder: Path) -> str:
        for k, root in enumerate(self.roots):
            if folder == root or root in folder.parents:
                rel = folder.relative_to(root).as_posix()
                return f"{k}:{'' if rel == '.' else rel}"
        raise KeyError(str(folder))

    def _discover(self, max_depth: int) -> None:
        for root in self.roots:
            stack = [(root, 0)]
            while stack:
                folder, depth = stack.pop()
                try:
                    record = result_path(folder, JOB_FILE)
                except PermissionError:
                    continue
                if record.is_file():
                    try:
                        doc = json.loads(record.read_text(encoding="utf-8"))
                        known = {k: doc[k] for k in Job.__dataclass_fields__
                                 if k != "folder" and k in doc}
                        job = Job(folder=folder, **known)
                        job.id = self._id(folder)
                        job.kind = job.kind or "rig"
                    except (ValueError, TypeError, KeyError):
                        continue
                    if job.state in ACTIVE:              # its Studio stopped before it ended
                        job.state, job.pid = "interrupted", None
                        job.error = "Studio was stopped while this calibration was running."
                        job.save()
                    self._jobs[job.id] = job
                if depth >= max_depth:
                    continue
                try:
                    stack.extend((p, depth + 1) for p in folder.iterdir()
                                 if p.is_dir() and not p.is_symlink()
                                 and not p.name.startswith(".") and p.name not in _SKIP_DIRS)
                except OSError:
                    continue

    # -- creating --------------------------------------------------------------------------
    def prepare(self, values: Dict[str, Any]) -> Dict[str, Any]:
        """Check form values without creating anything. Returns ``{"ok", "problems",
        "warnings", "yaml", "values", "sources"}``. ``lens_sources`` (one entry per camera) is
        not a config key: it is checked here and resolved when the job is created."""
        values = dict(values)
        values.pop("kind", None)
        sources, early = check_lens_sources(values.pop("lens_sources", None), values)
        per_camera = held_per_camera(sources, values)
        if per_camera is not None and not early:
            values["fix_intrinsic_per_camera"] = per_camera
        values, tuned = _rig_detector(values)
        clean, problems = configio.check_values(values)
        problems = early + tuned + problems
        problems += self._input_problems(clean)
        if not problems and not (clean.get("root_path") or clean.get("keypoints_path")):
            problems.append({"key": "root_path", "message": "choose the folder with the photos"})
        elif not problems:
            later = lineup.run_problems(clean)
            if sources:                    # the lens file is made from the sources later
                later = [p for p in later if p["key"] != "cam_params_path"]
            problems += later
        return {"ok": not problems, "problems": problems, "warnings": [],
                "yaml": configio.render_config(clean), "values": clean, "sources": sources}

    def _input_problems(self, values: Dict[str, Any]) -> List[Dict[str, str]]:
        """Validate primary inputs and the one optional second-capture configuration."""
        inside = None if self.anywhere else self.roots
        problems = configio.path_problems(values, inside, skip=("save_path",))
        config = values.get("validate_config")
        if config and not any(p["key"] == "validate_config" for p in problems):
            from .sources import config_file
            try:
                doc = config_file(Path(config))
                # The pipeline replaces these three fields for the second capture.
                nested = configio.path_problems(doc['values'], inside,
                    skip=("save_path", "cam_params_path", "validate_config"))
                nested += configio.output_name_problems(doc['values'])
                nested += doc['problems']
                problems.extend({"key": "validate_config", "message": f"{p['key']}: {p['message']}"}
                                for p in nested)
            except (OSError, ValueError) as exc:
                problems.append({"key": "validate_config", "message": str(exc)})
        return problems

    def submit(self, root: int, name: str, values: Dict[str, Any], parent: str = "",
               reuse: Optional[str] = None, again: bool = False) -> Job:
        """Create and queue a calibration. ``reuse`` names an earlier result made from the
        same photos: its corner detections are copied into the new folder and used, after
        checking again that they still fit (:mod:`ds_msp.studio.capture`).

        When these photos were already calibrated with these settings and this release, nothing
        is created and :class:`AlreadyCalibrated` names the earlier result; ``again`` calibrates
        anyway."""
        folder_name(name)                                # a bad name is reported first
        checked = self.prepare(values)
        sources = checked["sources"]
        if not checked["ok"]:
            raise JobError("The settings have problems.", checked["problems"])
        folder = self._target(root, name, parent)
        clean = dict(checked["values"])
        clean["save_path"] = str(folder) + os.sep
        source = None
        if reuse:
            from . import capture
            hist = capture.history(str(clean.get("root_path") or ""), self.roots, clean)
            row = next((r for r in hist["runs"] if r["id"] == reuse), None)
            if row is None or not (row.get("reuse") or {}).get("ok"):
                why = (row or {}).get("reuse", {}).get("why", "it was not made from these photos")
                raise JobError(f"The detections of that result cannot be reused: {why}.",
                               [{"key": "reuse", "message": why}])
            k_str, _sep, rel = reuse.partition(":")
            source = (self.roots[int(k_str)] / rel).resolve()
        folder.mkdir(parents=True)
        if source is not None:
            from . import capture
            clean["keypoints_path"] = str(capture.copy_detections(source, folder))
        # a result stands on its own: typed lens values and the camera lineup travel with it
        note = Path(str(clean.get("root_path") or "")) / lineup.LINEUP_FILE
        if clean.get("root_path") and note.is_file():
            shutil.copy(note, folder / lineup.LINEUP_FILE)
        if sources:
            try:
                clean["cam_params_path"] = str(resolve_sources(sources, clean, folder))
            except ImportError:
                shutil.rmtree(folder)
                raise JobError("This DS-MSP version cannot start cameras from saved lenses yet.",
                               [{"key": "lens_sources", "message": "needs a newer DS-MSP"}]) from None
            except (ValueError, OSError, KeyError, TypeError) as exc:
                shutil.rmtree(folder)
                raise JobError(f"The starting lenses could not be read: {exc}",
                               [{"key": "lens_sources", "message": str(exc)}]) from None
        lens = clean.get("cam_params_path")
        if lens and lineup.in_work_dir(Path(str(lens))):
            clean["cam_params_path"] = str(shutil.copy(str(lens), folder / lineup.LENS_FILE))
        config = folder / configio.CONFIG_NAME
        configio.write_config(config, clean)
        loaded = configio.load_check(config)
        if not loaded["ok"]:
            shutil.rmtree(folder)
            raise JobError(loaded["error"], [{"key": "", "message": loaded["error"]}])
        if not again:
            earlier = self._already(config)
            if earlier is not None:
                shutil.rmtree(folder)             # made by this call; it holds only inputs
                raise AlreadyCalibrated(earlier)
        return self._enqueue(folder, ["--config", str(config)] + (["--again"] if again else []),
                             reused_from=reuse or None)

    def _already(self, config: Path) -> Optional[Dict[str, Any]]:
        """The earlier result of the run ``config`` describes, as :class:`AlreadyCalibrated`
        gives it, or ``None`` (:func:`ds_msp.rig.cli.earlier_result`, with the command's own
        defaults, as Studio runs it)."""
        from ..rig.cli import earlier_result
        try:
            entry = earlier_result(str(config))
        except (OSError, ValueError):
            return None                           # the run itself reports what is wrong
        if entry is None:
            return None
        try:
            run_id: Optional[str] = self._id(Path(entry["folder"]).resolve())
        except KeyError:
            run_id = None
        return {**entry, "id": run_id}

    def submit_export(self, root: int, name: str, spec: Dict[str, Any], inside, result_folder,
                      parent: str = "") -> Job:
        """Create and queue an export: ``ds-msp export`` into a new folder
        (:mod:`ds_msp.studio.exporting`). The spec is checked before anything is created."""
        from . import exporting

        folder_name(name)
        folder = self._target(root, name, parent)
        try:
            exporting.check_spec(spec, inside, result_folder)
            args = exporting.command_args(spec, folder, inside, result_folder)
        except exporting.ExportProblem as exc:
            if folder.exists() and not any(folder.iterdir()):
                folder.rmdir()
            raise JobError(str(exc), exc.problems) from None
        folder.mkdir(parents=True, exist_ok=True)
        return self._enqueue(folder, args, kind="export")

    def _target(self, root: int, name: str, parent: str = "") -> Path:
        """The new result folder for a job: under a served root, named ``name``, not there yet."""
        if not 0 <= int(root) < len(self.roots):
            raise JobError("Unknown folder.", [{"key": "root", "message": "is not a served folder"}])
        base = (self.roots[int(root)] / parent).resolve()
        if base != self.roots[int(root)] and self.roots[int(root)] not in base.parents:
            raise JobError("Unknown folder.", [{"key": "parent", "message": "is outside the roots"}])
        folder = base / folder_name(name)
        if folder.exists():
            raise JobError(f"A folder named {folder.name} already exists there. Pick another name.",
                           [{"key": "name", "message": "already exists"}])
        return folder

    def submit_repeat(self, original_id: str, root: int, name: str) -> Job:
        """Repeat the calibration of result ``original_id`` into a new folder, from the
        configuration and inputs its manifest records (:mod:`ds_msp.studio.replay`)."""
        from . import replay

        k_str, _sep, rel = original_id.partition(":")
        if not k_str.isdigit() or int(k_str) >= len(self.roots):
            raise JobError("Unknown result.", [{"key": "id", "message": "is not a result here"}])
        original = (self.roots[int(k_str)] / rel).resolve()
        if not any(original == r or r in original.parents for r in self.roots):
            raise JobError("Unknown result.", [{"key": "id", "message": "is not a result here"}])
        folder = self._target(root, name)
        try:
            args = replay.replay_command(original, folder, self.roots)
            from ..rig.calib_param import load_config
            # Validate exactly the config and --set values the child process will use.
            overrides = {}
            for i, arg in enumerate(args[:-1]):
                if arg == '--set':
                    key, _, value = args[i + 1].partition('=')
                    overrides[key.strip()] = value
            config = load_config(args[1], overrides)
            values = {key: getattr(config, key) for key in configio.PATH_KEYS}
            values['camera_params_file_name'] = config.camera_params_file_name
            problems = self._input_problems(values) + configio.output_name_problems(values)
            if problems:
                raise JobError('The recorded inputs are outside the available folders.', problems)
        except ValueError as exc:
            raise JobError(f"This result cannot be repeated: {exc}.") from None
        folder.mkdir(parents=True)
        # repeating is calibrating the same photos again on purpose
        return self._enqueue(folder, [*args, "--again"], repeat_of=original_id)

    def _enqueue(self, folder: Path, cli_args: List[str], repeat_of: Optional[str] = None,
                 reused_from: Optional[str] = None, kind: str = "rig") -> Job:
        if kind == "export":
            command = [self.python, "-m", "ds_msp.export_cli", *cli_args]
        else:
            command = [self.python, "-m", "ds_msp.rig.cli", *cli_args,
                       "--progress-file", str(folder / PROGRESS_FILE)]
        job = Job(id=self._id(folder), name=folder.name, state="queued", created_utc=_now(),
                  command=command, repeat_of=repeat_of, reused_from=reused_from, kind=kind,
                  folder=folder)
        job.save()
        with self._lock:
            self._jobs[job.id] = job
            self._queue.put(job.id)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_queue, name="dsmsp-studio-jobs",
                                                daemon=True)
                self._worker.start()
        return job

    # -- running ---------------------------------------------------------------------------
    def _run_queue(self) -> None:
        while True:
            try:
                job_id = self._queue.get(timeout=5.0)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._worker = None
                        return
                continue
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.state != "queued":
                    continue
                job.state, job.started_utc = "running", _now()
            self._run(job)

    def _run(self, job: Job) -> None:
        # The calibration must be this Studio's own code, whatever the folder it starts in.
        package_home = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = os.pathsep.join(
            [package_home] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        try:
            with open(job.folder / LOG_FILE, "wb") as log:
                proc = subprocess.Popen(job.command, cwd=job.folder, stdout=log,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        env=env, start_new_session=os.name == "posix")
                with self._lock:
                    self._procs[job.id] = proc
                    job.pid = proc.pid
                    job.save()
                    stop_now = job.id in self._cancel      # cancelled while it was starting
                if stop_now:
                    _stop(proc)
                code = proc.wait()
        except OSError as exc:
            code = None
            job.error = f"could not start the calibration: {exc}"
        with self._lock:
            self._procs.pop(job.id, None)
            cancelled = job.id in self._cancel
            self._cancel.discard(job.id)
            job.exit_code, job.finished_utc, job.pid = code, _now(), None
            if cancelled:
                job.state, job.error = "cancelled", None
            elif (job.folder / _result_file(job)).is_file():
                job.state = "done"
            else:
                job.state = "failed"
                job.error = job.error or error_headline(log_tail(job.folder / LOG_FILE)) \
                    or _last_line(log_tail(job.folder / LOG_FILE)) or (
                    "The export stopped before writing anything." if job.kind == "export"
                    else "The calibration stopped before writing a result.")
            job.save()

    def cancel(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            if job.state == "queued":
                job.state, job.finished_utc = "cancelled", _now()
                job.save()
                return job
            if job.state != "running":
                return job
            self._cancel.add(job_id)
            proc = self._procs.get(job_id)
        if proc is not None:
            _stop(proc)
        return job

    def shutdown(self) -> None:
        """Stop the running calibration, if any (called when Studio exits)."""
        with self._lock:
            procs = list(self._procs.items())
            for job_id, _p in procs:
                self._cancel.add(job_id)
        for _job_id, proc in procs:
            _stop(proc)

    # -- reading ---------------------------------------------------------------------------
    def get(self, job_id: str) -> Job:
        with self._lock:
            return self._jobs[job_id]

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_utc, reverse=True)
            waiting = [j.id for j in sorted(self._jobs.values(), key=lambda j: j.created_utc)
                       if j.state == "queued"]
            return [self._brief(j, waiting) for j in jobs]

    def _brief(self, job: Job, waiting: Sequence[str]) -> Dict[str, Any]:
        doc = job.record()
        doc.pop("command")
        doc["has_result"] = (job.folder / _result_file(job)).is_file()
        doc["queue_position"] = waiting.index(job.id) + 1 if job.id in waiting else None
        return doc

    def snapshot(self, job_id: str, log_lines: int = 200) -> Dict[str, Any]:
        """Everything a page needs to show one job: its record, progress and recent output."""
        with self._lock:
            job = self._jobs[job_id]
            waiting = [j.id for j in sorted(self._jobs.values(), key=lambda j: j.created_utc)
                       if j.state == "queued"]
            doc = self._brief(job, waiting)
            reader = self._progress.setdefault(job_id, _Progress(job.folder / PROGRESS_FILE))
            doc["progress"] = dict(reader.update())
        doc["command"] = self._terminal_command(job)
        doc["log"] = log_tail(job.folder / LOG_FILE, max_lines=log_lines)
        if job.kind == "export":
            from .exporting import summary_of
            doc["exports"] = summary_of(job.folder)
        elif doc["has_result"]:
            doc["errors_px"] = result_errors(job.folder)
        if job.repeat_of and job.state == "done":
            from . import replay
            k_str, _sep, rel = job.repeat_of.partition(":")
            doc["repeat"] = replay.compare((self.roots[int(k_str)] / rel).resolve(), job.folder)
        return doc

    @staticmethod
    def _terminal_command(job: Job) -> str:
        """The same calibration as a terminal command: the job's own arguments without the two
        Studio adds to follow it."""
        args = list(job.command[3:])
        if job.kind == "export":
            return "ds-msp export " + shlex.join(args)
        if "--progress-file" in args:
            k = args.index("--progress-file")
            del args[k:k + 2]
        args = [a for a in args if a != "--no-webviewer"]
        return "ds-msp-calibrate-rig " + shlex.join(args)


def result_errors(folder: Path) -> Optional[Dict[str, float]]:
    """The reprojection error a result page leads with: the median and the 95th percentile, in
    pixels, over every corner of every camera (``overall_errors_px`` of the report). A job page
    shows these rather than the progress log's final RMS, so both pages give the same numbers."""
    try:
        overall = json.loads(result_path(Path(folder), REPORT_FILE).read_text(encoding="utf-8")) \
            .get("overall_errors_px") or {}
    except (OSError, ValueError, AttributeError):
        return None
    out = {k: float(overall[k]) for k in ("median", "p95")
           if isinstance(overall.get(k), (int, float)) and math.isfinite(overall[k])}
    return out or None


def _result_file(job: Job) -> str:
    """The file whose presence means the job produced its result."""
    if job.kind == "export":
        from ..exports import SUMMARY_FILE
        return SUMMARY_FILE
    return REPORT_FILE


def _last_line(lines: Sequence[str]) -> Optional[str]:
    """A run that ended with ``SystemExit("message")`` prints only the message."""
    for line in reversed(lines):
        text = line.strip()
        if text and not text.startswith(("[", "=", "-", "wrote", "note:")):
            return text[:300]
    return None


LENS_KINDS = ("estimate", "saved", "file")


#: Detector settings a rig config may not know yet, and the value that changes nothing.
_DETECTOR_KEYS = {"charuco_detector": "standard", "charuco_tuned": False}


def _rig_detector(values: Dict[str, Any]) -> tuple:
    """The ChArUco detector choice (``charuco_detector``) passes through when this DS-MSP's rig
    config knows it. A rig config without it refuses any other than the standard detector,
    rather than quietly running a different one than the user chose."""
    values = dict(values)
    problems = []
    for key, plain in _DETECTOR_KEYS.items():
        if key not in values or key in configio.PROPERTIES:
            continue
        wanted = values.pop(key)
        if str(wanted).strip().lower() not in (str(plain).lower(), "0", ""):
            problems.append({"key": key, "message": "this DS-MSP version can only use the "
                             "standard corner detector for a rig"})
    return values, problems


def check_lens_sources(sources: Any, values: Dict[str, Any]) -> tuple:
    """Check the per-camera lens sources of a rig (ADR-0038). Returns ``(sources, problems)``;
    ``sources`` is ``None`` when every camera is estimated (nothing to resolve). An entry with
    ``"hold": true`` keeps that camera's lens at the given values (an ``estimate`` entry cannot
    be held); :func:`held_per_camera` turns the holds into ``fix_intrinsic_per_camera``."""
    if not sources:
        return None, []
    problems: List[Dict[str, str]] = []
    if not isinstance(sources, list):
        return None, [{"key": "lens_sources", "message": "must be a list"}]
    out = []
    for k, item in enumerate(sources):
        if not isinstance(item, dict):
            problems.append({"key": "lens_sources", "message": f"entry {k + 1} is not a camera"})
            continue
        kind = str(item.get("kind") or "estimate")
        if kind not in LENS_KINDS:
            problems.append({"key": f"lens_sources.{k}", "message": "unknown lens source"})
            continue
        try:
            cam = int(item.get("camera", k))
            index = int(item.get("index") or 0)
        except (TypeError, ValueError):
            problems.append({"key": f"lens_sources.{k}", "message": "camera must be a number"})
            continue
        path = str(item.get("path") or "")
        if kind != "estimate" and not path:
            problems.append({"key": f"lens_sources.{k}",
                             "message": f"camera {cam + 1}: choose its lens file"})
        hold = item.get("hold") in (True, "true", 1, "1")
        if hold and kind == "estimate":
            problems.append({"key": f"lens_sources.{k}",
                             "message": f"camera {cam + 1}: a lens worked out from the photos "
                                        "cannot be kept fixed; choose its lens file"})
        entry = {"camera": cam, "kind": kind, "path": path, "index": index}
        if hold:
            entry["hold"] = True
        out.append(entry)
    if any(s["kind"] != "estimate" for s in out) and values.get("cam_params_path"):
        problems.append({"key": "cam_params_path",
                         "message": "give the starting lenses per camera or as one file, not both"})
    fixed = values.get("fix_intrinsic") in (True, "true", "1", 1)
    if fixed and any(s["kind"] == "estimate" for s in out):
        problems.append({"key": "fix_intrinsic",
                         "message": "keeping lenses fixed needs a starting lens for every camera"})
    if any(s.get("hold") for s in out) and values.get("fix_intrinsic_per_camera"):
        problems.append({"key": "fix_intrinsic_per_camera",
                         "message": "choose the lenses to keep fixed per camera or with "
                                    "fix_intrinsic_per_camera, not both"})
    if not any(s["kind"] != "estimate" for s in out):
        return None, problems
    return out, problems


def held_per_camera(sources: Optional[List[Dict[str, Any]]],
                    values: Dict[str, Any]) -> Optional[List[int]]:
    """The ``fix_intrinsic_per_camera`` list the sources' ``hold`` flags ask for (one 0/1 per
    camera), or ``None`` when no source is held or ``fix_intrinsic`` already holds every lens."""
    held = sorted({int(s["camera"]) for s in sources or [] if s.get("hold")})
    if not held or values.get("fix_intrinsic") in (True, "true", "1", 1):
        return None
    try:
        count = int(values.get("number_camera") or 0)
    except (TypeError, ValueError):
        count = 0
    count = max(count, held[-1] + 1)
    return [1 if c in held else 0 for c in range(count)]


def _camera_sizes(values: Dict[str, Any]) -> List[Optional[tuple]]:
    from .photos import scan_photos

    root = values.get("root_path")
    if not root:
        return []
    doc = scan_photos(str(root), values.get("cam_prefix"))
    return [(c.get("width"), c.get("height")) for c in doc.get("cameras", [])]


def resolve_sources(sources: List[Dict[str, Any]], values: Dict[str, Any], folder: Path) -> Path:
    """The one starting-lens file the rig CLI reads (``cam_params_path``), from the per-camera
    sources, written into the result folder by :func:`ds_msp.rig.lens_sources.resolve_lens_sources`."""
    from ..rig.lens_sources import resolve_lens_sources

    count = int(values.get("number_camera") or len(sources))
    return Path(resolve_lens_sources(sources, count=count, sizes=_camera_sizes(values),
                                     out_dir=folder))


def _stop(proc: subprocess.Popen, grace: float = 5.0) -> None:
    """End ``proc`` and the processes it started: ask first, then kill."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except (OSError, ProcessLookupError):
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (OSError, ProcessLookupError):
            pass
