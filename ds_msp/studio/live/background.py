"""The live lens: the normal one-camera calibration, run in the background on the saved views.

While a live session runs, the saved views are calibrated by the same rig job Calibrate starts
(``python -m ds_msp.rig.cli --config ...``, :mod:`ds_msp.studio.jobs`): the same lens model,
board, robust stage and settings. It runs in its own process at a lower priority, so it cannot
stall the capture. The corners are not detected again: the job reads the detections the session
saved (MC-Calib's ``detected_keypoints_data.yml``, written by
:func:`ds_msp.io.mccalib.save_mccalib_detected_keypoints`, given as ``keypoints_path``), which
come from the same detector and board settings.

A run starts when :data:`EVERY` views were saved since the last one started and none is
running. When it finishes, its lens replaces the live lens for the guidance, the pose overlay
and the live error, so what the page shows is what Calibrate will produce from those views.
Runs live in ``<session>/.live_calib/run_NNN`` (the newest :data:`KEEP` are kept).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Saved views since the last run started after which another run starts.
EVERY = 3
#: Views the first run needs (the job itself refuses fewer than three).
MIN_VIEWS = 4
#: Run folders kept, the newest.
KEEP = 2
#: Niceness of the background process (higher: less priority than the capture).
NICE = 10
WORK_DIR = ".live_calib"


@dataclass
class Result:
    """One finished background calibration: its number, the views it used, its lens, its
    error statistics (px) and when it ran."""

    run: int
    views: List[str]
    model: Any
    stats: Dict[str, Any]
    finished_utc: str
    seconds: float
    folder: str

    def brief(self) -> Dict[str, Any]:
        return {"run": self.run, "views": len(self.views), "model": str(getattr(self.model, "name", "")),
                "median_px": self.stats.get("median_px"), "p95_px": self.stats.get("p95_px"),
                "mean_px": self.stats.get("mean_px"), "finished_utc": self.finished_utc,
                "seconds": round(self.seconds, 1)}


@dataclass
class _Running:
    run: int
    views: List[str]
    proc: subprocess.Popen
    folder: Path
    started: float = field(default_factory=time.monotonic)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_keypoints(path: Path, spec, views: Sequence[Tuple[str, np.ndarray, np.ndarray]],
                    size: Tuple[int, int], frames_dir: Path) -> None:
    """The saved detections as a keypoints file the rig job reads (one camera, frame ``k`` is
    the ``k``-th view)."""
    from ...data.observations import ObjectObs
    from ...detect.charuco import single_board_object
    from ...io.mccalib import save_mccalib_detected_keypoints

    obj = single_board_object(spec, 0)
    obs = [ObjectObs(cam_id=0, frame_id=k, object_id=0, point_rows=np.asarray(ids, int),
                     pts_2d=np.asarray(uv, float), image_path=str(frames_dir / name))
           for k, (name, ids, uv) in enumerate(views)]
    save_mccalib_detected_keypoints(obs, obj, {0: tuple(size)}, str(path))


def read_result(folder: Path) -> Tuple[Any, Dict[str, Any]]:
    """The lens and the error statistics of a finished run. Raises ``ValueError``."""
    from ...io.camera_file import model_from_params
    from ...io.intrinsics_record import read_intrinsics_record

    found = sorted((Path(folder) / "intrinsics").glob("*.intrinsics.json"))
    if len(found) != 1:
        raise ValueError(f"expected one lens record in {folder}/intrinsics, found {len(found)}")
    rec = read_intrinsics_record(found[0])
    return model_from_params(rec.model, rec.parameters), dict(rec.stats)


class BackgroundCalibration:
    """Runs the one-camera calibration on a session's saved views, one run at a time."""

    def __init__(self, folder: Path, values: Dict[str, Any], model: str, spec,
                 on_result: Callable[[Result], None]):
        self.folder = Path(folder).resolve()           # the job runs in its own folder
        self.values, self.model, self.spec = dict(values), str(model), spec
        self.on_result = on_result
        self._lock = threading.Lock()
        self._running: Optional[_Running] = None
        self._runs = 0
        self._started_at_views = 0
        self.last: Optional[Result] = None
        self.error: Optional[str] = None

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running is not None

    def wanted(self, n_views: int) -> bool:
        """Whether a run should start now with ``n_views`` saved views."""
        with self._lock:
            if self._running is not None or n_views < MIN_VIEWS:
                return False
            return self._runs == 0 or n_views - self._started_at_views >= EVERY

    def start(self, views: Sequence[Tuple[str, np.ndarray, np.ndarray]],
              size: Tuple[int, int], frames_dir: Path) -> bool:
        """Start a run on ``views`` (``(name, ids, uv)``) unless one is running."""
        from .. import configio

        with self._lock:
            if self._running is not None:
                return False
            self._runs += 1
            run = self._runs
            self._started_at_views = len(views)
        out = self.folder / WORK_DIR / f"run_{run:03d}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        kp = out / "keypoints" / "detected_keypoints_data.yml"
        kp.parent.mkdir()
        write_keypoints(kp, self.spec, views, size, frames_dir)
        result = out / "result"
        result.mkdir()
        values = {**self.values, "keypoints_path": str(kp), "number_camera": 1,
                  "camera_models": [self.model], "save_path": str(result) + os.sep}
        config = out / configio.CONFIG_NAME
        configio.write_config(config, values)
        package_home = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = os.pathsep.join(
            [package_home] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        command = [sys.executable, "-m", "ds_msp.rig.cli", "--config", str(config)]
        log = open(out / "run.log", "wb")
        try:
            proc = subprocess.Popen(command, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env,
                                    start_new_session=os.name == "posix",
                                    preexec_fn=(lambda: os.nice(NICE)) if os.name == "posix" else None)
        except OSError as exc:
            log.close()
            self.error = f"The background calibration could not start: {exc}"
            return False
        with self._lock:
            self._running = _Running(run, [v[0] for v in views], proc, out)
        threading.Thread(target=self._wait, args=(self._running, log), daemon=True,
                         name="dsmsp-live-calib").start()
        return True

    def _wait(self, r: _Running, log) -> None:
        code = r.proc.wait()
        log.close()
        seconds = time.monotonic() - r.started
        res = None
        try:
            # 0 PROCEED and 2 PROCEED WITH CAUTION leave a usable result; 3 DO NOT USE does not
            if code not in (0, 2):
                raise ValueError("the calibration says its result must not be used (exit code 3)"
                                 if code == 3 else f"exit code {code}")
            model, stats = read_result(r.folder / "result")
            res = Result(r.run, r.views, model, stats, _now(), seconds, str(r.folder))
            self.error = None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if code is not None and code < 0:
                self.error = None                           # stopped by us
            else:
                self.error = f"Background calibration #{r.run} failed: {exc}"
        with self._lock:
            self._running = None
            if res is not None:
                self.last = res
        if res is not None:
            self.on_result(res)
        self._prune()

    def _prune(self) -> None:
        base = self.folder / WORK_DIR
        runs = sorted(p for p in base.glob("run_*") if p.is_dir())
        keep = {Path(self.last.folder)} if self.last else set()
        with self._lock:
            if self._running is not None:
                keep.add(self._running.folder)
        for p in runs[:-KEEP]:
            if p not in keep:
                shutil.rmtree(p, ignore_errors=True)

    def stop(self) -> None:
        """Stop a running run (its process group)."""
        with self._lock:
            r = self._running
        if r is None:
            return
        try:
            if os.name == "posix":
                os.killpg(r.proc.pid, 15)
            else:
                r.proc.terminate()
            r.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            try:
                r.proc.kill()
            except OSError:
                pass

    def status(self) -> Dict[str, Any]:
        with self._lock:
            r = self._running
            last = self.last
        return {"running": None if r is None else {
                    "run": r.run, "views": len(r.views),
                    "seconds": round(time.monotonic() - r.started, 1)},
                "last": None if last is None else last.brief(), "error": self.error,
                "every": EVERY, "min_views": MIN_VIEWS}

