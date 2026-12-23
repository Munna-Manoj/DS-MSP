"""The lens fingerprint in Studio: each camera's ``lensinfo`` export, its ``lens.png`` picture and
conversion to another camera model (FR-UI-038).

A result's exports are read where the calibration wrote them: ``lensinfo/<camera>.dsl`` for a
rig run, ``lensinfo.dsl`` for ``ds-msp-calibrate``. An uploaded file (``.dsl``, ``lens.png``, or
a screenshot of a ``lens.png`` written with QR codes) is decoded in this process; the payload is
used only after its CRC32 matches. Conversion runs ``ds-msp convert`` in its own process, as
Studio runs every other command (ADR-0035), in a temporary folder: nothing is written into a
result folder, so a fingerprinted result stays unchanged.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

from .paths import result_path
from typing import Any, Dict, List, Optional

import numpy as np

from ..io.lensinfo import LensInfo, decode, is_lensinfo, rodrigues
from ..models.registry import _BY_NAME, canonical_name, model_class

#: Largest upload accepted: a QR ``lens.png`` at 2x is about 8 MB; screenshots are smaller.
MAX_UPLOAD = 24 * 1024 * 1024
#: Wall-clock cap of one conversion (the measured worst case was 4 s).
CONVERT_TIMEOUT_S = 120.0


class LensprintError(ValueError):
    """A file that is not a lensinfo export, or a conversion that failed; the text is for the
    user."""


class _Store:
    """Payloads and conversion results by key, kept for this Studio session (bounded)."""

    def __init__(self, limit: int = 256):
        self._d: "OrderedDict[str, Any]" = OrderedDict()
        self._limit = limit
        self._lock = threading.Lock()

    def put(self, key: str, value: Any) -> str:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self._limit:
                self._d.popitem(last=False)
        return key

    def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._d:
                raise KeyError(key)
            self._d.move_to_end(key)
            return self._d[key]


def key_of(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()[:32]


def targets() -> List[Dict[str, Any]]:
    """Every model a lensinfo can be converted to, with its parameter names and whether it is
    a pinhole (perspective) model, which has no image at or beyond 90 deg off axis."""
    return [{"name": n, "params": list(c.param_names),
             "perspective": bool(getattr(c, "perspective", False))}
            for n, c in sorted(_BY_NAME.items())]


def summary(blob: bytes) -> Dict[str, Any]:
    """What a payload holds, for the page: the lens, the views, and how far they reached."""
    info: LensInfo = decode(blob)
    src = info.source_model()
    Xb = info.board_points()
    reach = 0.0
    for p, _w, m in info.views():
        Xc = Xb[np.asarray(m, bool)] @ rodrigues(p[:3]).T + p[3:]
        if len(Xc):
            c = Xc[:, 2] / np.linalg.norm(Xc, axis=1)
            reach = max(reach, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))).max()))
    name = canonical_name(info.model)
    lens = info.lens_model()
    c = info.converted
    return {
        "key": key_of(blob),
        "bytes": len(blob),
        # the lens the file presents (the converted one, for a conversion)
        "model": canonical_name(lens.name),
        "param_names": list(type(lens).param_names),
        "params": [float(v) for v in lens.params],
        # the calibration every conversion starts from
        "source_model": name,
        "source_params": [float(v) for v in src.params],
        "converted": None if c is None else {
            "fit_rms_px": float(c.fit_rms_px),
            "max_fov_deg": c.max_fov_deg,
            "fit_reach_deg": float(c.fit_reach_deg),
        },
        "width": int(info.width),
        "height": int(info.height),
        "n_views": int(len(info.poses)),
        "n_corners": int(np.asarray(info.masks, bool).sum()),
        "board": [int(len(info.xs)), int(len(info.ys))],
        "noise_px": float(info.robust_scale) if info.robust_scale > 0 else None,
        "reach_deg": round(reach, 1),
    }


def read_payload(data: bytes) -> bytes:
    """The lensinfo payload in uploaded bytes: a ``.dsl``, a ``lens.png`` (its PNG chunk, else its
    QR codes), or any picture of a ``lens.png`` written with QR codes. Raises LensprintError with
    the reason otherwise."""
    if not data:
        raise LensprintError("The file is empty.")
    if len(data) > MAX_UPLOAD:
        raise LensprintError(f"The file is larger than {MAX_UPLOAD // (1024 * 1024)} MB.")
    if is_lensinfo(data):
        return data
    from ..io.lens_png import decode_image, decode_png

    if data[:8] == b"\x89PNG\r\n\x1a\n":
        try:
            return decode_png(data)
        except ValueError as exc:
            raise LensprintError(str(exc)) from None
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise LensprintError("This is not a lensinfo file or a picture Studio can read.")
    try:
        return decode_image(img)
    except ValueError as exc:
        raise LensprintError(str(exc)) from None


def camera_files(folder: Path) -> List[Dict[str, Any]]:
    """The lensinfo exports a result folder holds, one row per camera, sorted by name."""
    rows = []
    lens_dir = result_path(folder, "lensinfo")
    found = sorted(lens_dir.glob("*.dsl")) if lens_dir.is_dir() else []
    if result_path(folder, "lensinfo.dsl").is_file():
        found = [folder / "lensinfo.dsl", *found]
    for dsl in found:
        rel = dsl.relative_to(folder).as_posix()
        png = dsl.with_suffix(".png") if dsl.name != "lensinfo.dsl" else folder / "lens.png"
        row: Dict[str, Any] = {"camera": _camera_name(dsl), "dsl": rel,
                               "png": png.relative_to(folder).as_posix() if png.is_file() else None}
        try:
            blob = result_path(folder, dsl).read_bytes()
            row.update(summary(blob))
            row["_blob"] = blob
        except (OSError, ValueError) as exc:
            row["problem"] = f"could not be read: {exc}"
        rows.append(row)
    return rows


def _camera_name(dsl: Path) -> str:
    """The camera a lens file is for: the user's camera name a rig run gave the file, or the
    camera number of a file named after its folder number (``Cam_000.dsl`` is camera 0)."""
    stem = dsl.stem
    if stem == "lensinfo":
        return "camera"
    prefix, _, digits = stem.rpartition("_")
    return str(int(digits)) if prefix == "Cam" and digits.isdigit() else stem


def lens_file(folder: Path, path: str) -> Path:
    """A ``.dsl`` or ``.png`` the calibration wrote in ``folder`` (``lensinfo/`` or its top), or
    KeyError."""
    target = result_path(folder, path)
    ok_dir = target.parent == folder or target.parent == (folder / "lensinfo").resolve()
    ok_name = target.suffix in (".dsl", ".png") and (target.parent != folder
                                                     or target.name in ("lensinfo.dsl", "lens.png"))
    if not (ok_dir and ok_name and target.is_file()):
        raise KeyError(path)
    return target


def picture(blob: bytes, *, qr: bool = False) -> bytes:
    """The ``lens.png`` bytes for a payload (with QR codes when ``qr``)."""
    from ..io.lens_png import encode_png

    return encode_png(blob, qr=qr)


def convert(blob: bytes, target: str, *, max_fov_deg: Optional[float] = None,
            python: Optional[str] = None, timeout: float = CONVERT_TIMEOUT_S) -> Dict[str, Any]:
    """Run ``ds-msp convert`` on ``blob`` to ``target`` in its own process; return the model
    name, its parameters with their names, the image size and the conversion report.
    ``max_fov_deg`` fits only the corners within that full field of view; by default a pinhole
    target gets the widest one it fits within 1 px. A fit the converter does not stand behind
    raises :class:`LensprintError` with the converter's own reason. ``_lensinfo`` is the converted
    lens as a lensinfo payload (the original calibration plus the converted lens).
    """
    if max_fov_deg is not None and not (10.0 <= float(max_fov_deg) <= 360.0):
        raise LensprintError("The field of view must be between 10 and 360 degrees.")
    try:
        name = canonical_name(target)
        cls = model_class(name)
    except (KeyError, ValueError):
        raise LensprintError(f"Unknown camera model {target!r}.") from None
    with tempfile.TemporaryDirectory(prefix="dsmsp-convert-") as tmp:
        src, out = Path(tmp) / "lensinfo.dsl", Path(tmp) / "converted.json"
        src.write_bytes(blob)
        cmd = [python or sys.executable, "-m", "ds_msp.cli", "convert", "--lensinfo", str(src),
               "--to", name, "--output", str(out)]
        fov = [] if max_fov_deg is None else ["--max-fov", f"{float(max_fov_deg):g}"]
        dsl = Path(tmp) / "converted.dsl"
        cmd += fov + ["--dsl", str(dsl)]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise LensprintError(f"The conversion took longer than {timeout:.0f} s.") from None
        if done.returncode != 0 or not out.is_file():
            said = [ln[len("error: "):] for ln in done.stdout.splitlines() if ln.startswith("error: ")]
            if said:
                raise LensprintError(said[-1])
            tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            raise LensprintError(f"ds-msp convert failed: {tail[0]}")
        doc = json.loads(out.read_text())
        doc["_lensinfo"] = dsl.read_bytes()
    doc["param_names"] = list(cls.param_names)
    doc["command"] = ["ds-msp", "convert", "--lensinfo", "lensinfo.dsl", "--to", name,
                      *fov, "--output", f"{name}.json"]
    return doc


def converted_file(doc: Dict[str, Any], fmt: str) -> tuple:
    """``(bytes, file name, media type)`` of a conversion result as JSON or a Kalibr camchain."""
    name = doc["model"]
    if fmt == "json":
        body = {k: v for k, v in doc.items() if k not in ("command", "lens") and not k.startswith("_")}
        return json.dumps(body, indent=2).encode(), f"{name}.json", "application/json"
    if fmt == "yaml":
        from ..io.kalibr import save_kalibr

        model = model_class(name).from_params(np.asarray(doc["params"], float))
        with tempfile.TemporaryDirectory(prefix="dsmsp-convert-") as tmp:
            path = Path(tmp) / f"camchain_{name}.yaml"
            save_kalibr(model, str(path), int(doc["width"]), int(doc["height"]))
            return path.read_bytes(), path.name, "application/x-yaml"
    raise KeyError(fmt)
