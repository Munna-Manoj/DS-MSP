"""Never replace a calibration result, and know which photos were already calibrated.

Two rules, for ``ds-msp-calibrate-rig``, ``ds-msp-calibrate``, Studio and the assistant tools:

1. A folder that holds a result is never written into again (:func:`check_free`). The run
   stops before any work with :class:`ResultExists`, which names the result and a free folder.
2. A finished run is recorded in a ledger under the photos' content and the settings
   (:func:`capture_key`). When the same photos -- in any folder, under the same file names --
   are calibrated again with the same settings and the same DS-MSP release, :func:`lookup`
   gives back the earlier result, so the caller can show it instead of calibrating again.

The ledger is one small JSON file per key in the user's data folder
(``$XDG_DATA_HOME/ds-msp/ledger``, ``~/Library/Application Support/ds-msp/ledger`` on macOS,
``%LOCALAPPDATA%\\ds-msp\\ledger`` on Windows), or where ``DS_MSP_LEDGER`` says;
``DS_MSP_LEDGER=off`` turns it off. The result folder holds the key too
(:data:`KEY_FILE`), so an entry whose folder was deleted, moved or overwritten by hand is
never shown. Photo folders are never written to.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

ENV = "DS_MSP_LEDGER"
_OFF = {"0", "off", "false", "no", "none"}
#: Format of the key; bump when what goes into it changes, so old entries are not matched.
KEY_FORMAT = 1
#: Written into each recorded result folder: the key it was recorded under.
KEY_FILE = "capture_key.json"

#: Files that make a folder a result. A folder holding only inputs (a settings file, linked
#: photos, reused detections) is still free.
RESULT_FILES = {
    "rig": ("calibrated_cameras_data.yml", "calibration_report.json", "calibration_refused.json",
            "calibration_manifest.json", "calibration_acceptance.json", KEY_FILE),
    "camera": ("camchain.yaml", "intrinsics.json", "lensinfo.dsl", KEY_FILE),
}
#: The decision each exit code stands for, as a person reads it.
_DECISIONS = {"rig": {0: "PROCEED", 2: "PROCEED WITH CAUTION", 3: "DO NOT USE"},
              "camera": {0: "PASS", 1: "FAIL"}}


class ResultExists(FileExistsError):
    """The output folder already holds a result; nothing was written."""

    def __init__(self, folder: str, found: Sequence[str], free: str):
        self.folder, self.found, self.free = folder, list(found), free
        super().__init__(
            f"{folder} already holds a result ({', '.join(found[:3])}) and a result is never "
            f"replaced: choose a new output folder, for example {free}")


# -- the output folder ------------------------------------------------------------------------
def result_files(folder: Optional[os.PathLike | str], kind: str) -> List[str]:
    """The names of the result files of ``kind`` (``"rig"`` or ``"camera"``) in ``folder``."""
    if not folder or not os.path.isdir(folder):
        return []
    return [n for n in RESULT_FILES[kind] if os.path.exists(os.path.join(folder, n))]


def free_folder(folder: os.PathLike | str, kind: str) -> str:
    """``folder`` itself when it holds no result, else the first ``<folder>-2``, ``-3`` ...
    that holds none."""
    base = os.path.abspath(os.fspath(folder)).rstrip(os.sep) or os.sep
    if not result_files(base, kind):
        return base
    n = 2
    while result_files(f"{base}-{n}", kind):
        n += 1
    return f"{base}-{n}"


def check_free(folder: Optional[os.PathLike | str], kind: str) -> None:
    """Raise :class:`ResultExists` when ``folder`` holds a result of ``kind``."""
    if not folder:
        return
    found = result_files(folder, kind)
    if found:
        raise ResultExists(os.path.abspath(os.fspath(folder)), found, free_folder(folder, kind))


# -- the key ----------------------------------------------------------------------------------
_DIGESTS: Dict[tuple, str] = {}


def file_sha256(path: os.PathLike | str) -> str:
    """SHA-256 of a file, read in 1 MiB pieces; kept for the process while the file's size,
    time and inode stay the same, so a photo is read once per run for the key and the manifest."""
    st = os.stat(path)
    memo = (os.path.abspath(os.fspath(path)), st.st_size, st.st_mtime_ns, st.st_ino)
    got = _DIGESTS.get(memo)
    if got is None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        got = _DIGESTS[memo] = h.hexdigest()
    return got


def _settings(value: Any, drop: frozenset) -> Any:
    """``value`` with the keys in ``drop`` left out and every path to a file replaced by the
    file's content hash, so a settings file copied elsewhere gives the same key."""
    if isinstance(value, Mapping):
        return {str(k): _settings(v, drop) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
                if str(k) not in drop}
    if isinstance(value, (list, tuple)):
        return [_settings(v, drop) for v in value]
    if isinstance(value, str) and value and os.path.isfile(value):
        return {"file_sha256": file_sha256(value)}
    if isinstance(value, float) and value != value:
        return "nan"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _release() -> str:
    """The installed DS-MSP release, as ``ds_msp.__version__`` gives it (read here without
    importing the package, which would import every capability)."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("ds_msp")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def capture_key(kind: str, photos: Mapping[Any, Sequence[str]], settings: Mapping[str, Any], *,
                drop: Sequence[str] = (), version: Optional[str] = None) -> str:
    """The ledger key of a run: ``kind``, the DS-MSP release, each camera's photos by file name
    and content (``photos``: camera -> paths), and ``settings`` with the keys in ``drop`` (the
    output folder, the photo folder, printing options) left out."""
    if version is None:
        version = _release()
    cams = {str(cam): sorted((os.path.basename(p), file_sha256(p)) for p in paths)
            for cam, paths in photos.items()}
    doc = {"format": KEY_FORMAT, "kind": kind, "version": version, "photos": cams,
           "settings": _settings(dict(settings), frozenset(drop))}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


# -- the ledger -------------------------------------------------------------------------------
def ledger_dir() -> Optional[Path]:
    """Where entries live, or ``None`` when ``DS_MSP_LEDGER`` turns the ledger off."""
    env = os.environ.get(ENV, "").strip()
    if env.lower() in _OFF:
        return None
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":                            # pragma: no cover - Windows
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":                         # pragma: no cover - macOS
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "ds-msp" / "ledger"


def _entry_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.json"


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _write_json(path: Path, doc: Mapping[str, Any]) -> None:
    """Write whole or not at all: a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def record(key: str, folder: os.PathLike | str, kind: str, exit_code: int,
           decision: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Record the result in ``folder`` under ``key``: write :data:`KEY_FILE` into it and add it
    to the ledger. Returns the entry, or ``None`` when the ledger is off. A ledger that cannot
    be written does not fail the run: the result is on disk either way."""
    folder = os.path.abspath(os.fspath(folder))
    entry = {"key": key, "folder": folder, "kind": kind, "exit_code": int(exit_code),
             "decision": decision or _DECISIONS[kind].get(int(exit_code), f"exit {exit_code}"),
             "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        _write_json(Path(folder) / KEY_FILE, entry)
    except OSError:
        return None
    root = ledger_dir()
    if root is None:
        return None
    path = _entry_path(root, key)
    try:
        doc = _read_json(path) or {"key": key, "results": []}
        doc["results"] = [r for r in doc.get("results", []) if r.get("folder") != folder] + [entry]
        _write_json(path, doc)
    except OSError:
        return None
    return entry


def _still_there(entry: Mapping[str, Any], key: str) -> bool:
    folder = entry.get("folder")
    if not folder or not os.path.isdir(folder):
        return False
    inside = _read_json(Path(folder) / KEY_FILE)
    kind = str(entry.get("kind") or "")
    return bool(inside and inside.get("key") == key and kind in RESULT_FILES
                and len(result_files(folder, kind)) > 1)     # more than the key file itself


def lookup(key: str) -> Optional[Dict[str, Any]]:
    """The latest result recorded under ``key`` whose folder still holds it, or ``None``."""
    root = ledger_dir()
    if root is None:
        return None
    doc = _read_json(_entry_path(root, key))
    for entry in reversed((doc or {}).get("results") or []):
        if isinstance(entry, dict) and _still_there(entry, key):
            return entry
    return None


def already_text(entry: Mapping[str, Any], again_hint: str) -> str:
    """What a terminal prints when the photos were already calibrated."""
    when = str(entry.get("created_utc", ""))[:16].replace("T", " ")
    return (f"Already calibrated: these photos, with these settings and this release, were "
            f"calibrated on {when} UTC.\n"
            f"  Result:   {entry.get('folder')}\n"
            f"  Decision: {entry.get('decision')}\n"
            f"Nothing was run. {again_hint}")
