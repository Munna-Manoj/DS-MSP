"""Calibrations that run in the background, followed through files in their output folder.

A calibration can take minutes, longer than an assistant waits for one tool call. :func:`start`
launches the command as a detached process and returns at once; the output folder is the job's
name. Everything about the job lives in ``<output>/agent_job/``:

* ``job.json``      -- the command, working folder, process id and start time;
* ``run.log``       -- everything the command printed;
* ``progress.jsonl``-- the rig calibration's progress log (``--progress-file``);
* ``status.json``   -- written when the command ends: exit code, end time, seconds.

So a job survives a restart of the server or of the assistant, and :func:`status` needs no
memory of its own. The command is the same one a person runs in a terminal (``cmd`` in
``job.json``), which keeps every agent run reproducible by hand.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

JOB_DIR = "agent_job"
#: Created, exclusively, by the one job a folder takes.
CLAIM = "claim"
#: What an exit code of a DS-MSP calibration command means.
EXIT_MEANING = {0: "PROCEED (every check passed)",
                1: "error: the run stopped; see log_tail",
                2: "PROCEED_WITH_CAUTION (usable; read the reasons)",
                3: "DO_NOT_USE (read the reasons and their fixes)"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def job_dir(output: Path) -> Path:
    return Path(output) / JOB_DIR


def claimed(output: Path) -> bool:
    """Whether a job was ever started in ``output``."""
    jd = job_dir(output)
    return (jd / CLAIM).exists() or (jd / "job.json").exists()


def start(command: Sequence[str], output: Path, *, cwd: Optional[Path] = None,
          kind: str = "rig", display: Optional[str] = None) -> Dict[str, Any]:
    """Run ``command`` detached, logging under ``output/agent_job``. Returns ``job.json``.
    A folder takes one job, ever: a second start raises ``FileExistsError``."""
    jd = job_dir(output)
    jd.mkdir(parents=True, exist_ok=True)
    (jd / CLAIM).touch(exist_ok=False)          # one job per folder, whoever asks first
    wrapper = [sys.executable, "-m", "ds_msp.agent.jobs", str(jd), "--", *command]
    log = open(jd / "run.log", "wb")
    kwargs: Dict[str, Any] = {"cwd": str(cwd or output), "stdin": subprocess.DEVNULL,
                              "stdout": log, "stderr": subprocess.STDOUT, "close_fds": True}
    if os.name == "nt":                                     # pragma: no cover - Windows
        kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
                                   | subprocess.DETACHED_PROCESS)       # type: ignore[attr-defined]
    else:
        kwargs["start_new_session"] = True
    env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    proc = subprocess.Popen(wrapper, env=env, **kwargs)
    log.close()
    doc = {"kind": kind, "output": str(Path(output).resolve()), "cwd": kwargs["cwd"],
           "pid": proc.pid, "started_utc": _now(), "started": time.time(),
           "command": display or shlex.join(command)}
    (jd / "job.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def _alive(pid: int) -> bool:
    if os.name == "nt":                                     # pragma: no cover - Windows
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                                    # a finished child not yet reaped
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True


def log_tail(output: Path, lines: int = 15, max_chars: int = 2500) -> List[str]:
    path = job_dir(output) / "run.log"
    if not path.is_file():
        return []
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 64_000))
        text = fh.read().decode("utf-8", "replace")
    rows = [r.rstrip() for r in text.replace("\r", "\n").splitlines() if r.strip()]
    out, used = [], 0
    for r in reversed(rows[-lines:]):
        r = r[:300]
        if used + len(r) > max_chars:
            break
        out.append(r)
        used += len(r)
    return out[::-1]


def progress(output: Path) -> Optional[Dict[str, Any]]:
    """Where the run is, from the last events of its progress log."""
    path = job_dir(output) / "progress.jsonl"
    if not path.is_file():
        return None
    last: Dict[str, Dict[str, Any]] = {}
    stages = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            last[ev.get("event", "?")] = ev
            if ev.get("event") == "stage":
                stages = max(stages, int(ev.get("index") or 0))
    out: Dict[str, Any] = {}
    det = last.get("detect")
    if det and isinstance(det.get("cameras"), dict):
        done = sum(int(v[0]) for v in det["cameras"].values())
        total = sum(int(v[1]) for v in det["cameras"].values())
        out["detection"] = f"{done}/{total} images"
    if "scene" in last:
        out["detected"] = {k: last["scene"].get(k) for k in ("cameras", "observations")}
    if "stage" in last:
        out["stage"] = f"{last['stage'].get('index')}: {last['stage'].get('name')}"
    if "iter" in last:
        it = last["iter"]
        out["solver"] = {"iteration": it.get("it"), "max": it.get("max_iter"), "rms_px": it.get("rms")}
    if "done" in last:
        out["finished"] = True
    return out or None


def status(output: Path) -> Dict[str, Any]:
    """``state`` is ``running``, ``finished`` or ``failed`` (the process ended without writing
    its exit code), plus elapsed time, progress and, once ended, the exit code."""
    jd = job_dir(output)
    jf = jd / "job.json"
    if not jf.is_file():
        raise FileNotFoundError(f"no calibration was started in {output} by these tools "
                                f"({JOB_DIR}/job.json is missing)")
    job = json.loads(jf.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"output": job["output"], "command": job["command"]}
    sf = jd / "status.json"
    if sf.is_file():
        st = json.loads(sf.read_text(encoding="utf-8"))
        code = st.get("exit_code")
        out.update(state="finished", exit_code=code, meaning=EXIT_MEANING.get(code, "unexpected exit code"),
                   seconds=st.get("seconds"))
        return out
    elapsed = round(time.time() - float(job.get("started") or time.time()))
    alive = _alive(int(job["pid"]))
    if not alive and sf.is_file():                          # it ended between the two looks
        return status(output)
    if alive:
        out.update(state="running", elapsed_s=elapsed, progress=progress(output))
    else:
        out.update(state="failed", elapsed_s=elapsed,
                   meaning="the process ended without recording an exit code (killed?)")
    return out


def wait(output: Path, seconds: float, poll: float = 1.0) -> Dict[str, Any]:
    """:func:`status`, after waiting up to ``seconds`` for the job to end."""
    end = time.time() + max(0.0, seconds)
    st = status(output)
    while st["state"] == "running" and time.time() < end:
        time.sleep(min(poll, max(0.0, end - time.time())))
        st = status(output)
    return st


def _run_and_record(jd: Path, command: List[str]) -> int:
    """The detached wrapper: run ``command``, then write ``status.json``."""
    t0 = time.time()
    try:
        code = subprocess.call(command)
    except OSError as exc:
        print(f"could not start {command[0]}: {exc}", flush=True)
        code = 1
    part = jd / "status.json.part"                          # renamed whole: never read half-written
    part.write_text(json.dumps(
        {"exit_code": code, "ended_utc": _now(), "seconds": round(time.time() - t0, 1)}),
        encoding="utf-8")
    os.replace(part, jd / "status.json")
    return code


if __name__ == "__main__":
    argv = sys.argv[1:]
    if len(argv) < 3 or argv[1] != "--":
        print("usage: python -m ds_msp.agent.jobs JOB_DIR -- COMMAND...", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(_run_and_record(Path(argv[0]), argv[2:]))
