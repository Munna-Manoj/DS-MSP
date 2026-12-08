"""``lens.png``: a ``lensinfo`` payload drawn as a picture of where the calibration saw the board.

The picture is the stored board views rendered through the source lens, over rings of constant
incidence angle, coloured by how far off the optical axis each view sits and brightened by its
weight. It is computed from the payload alone, so it shows exactly what a conversion
(:func:`ds_msp.adapt.convert_from_lensinfo`) will use.

The payload (:mod:`ds_msp.io.lensinfo`, CRC-protected) is carried in one of two ways:

* **default** -- a private PNG chunk ``dsLi``. Exact; survives any byte-level copy (``cp``,
  ``git``, mail attachments), but not a screenshot or a re-encode.
* **shareable** (``qr=True``) -- additionally 8 data + 2 XOR-parity QR codes (base32 text, ECC
  level M) in a row above and below the art, so a screenshot, resize, crop or JPEG of the picture
  still decodes, and one unreadable code per parity group (even / odd parts) is rebuilt. Every
  code keeps ``EDGE`` (7%) of the picture in from each side, so a crop of that much still holds
  it whole (pictures written before that put the rows at the edge and allow about 1%). The
  encoder decodes every code at 1x and 0.6x and redraws it with filler if OpenCV cannot read it.
  The tested range and the OpenCV versions it was tested with are in
  ``docs/process/quality/COMPATIBILITY.md``.

Decode order: PNG chunk -> QR codes -> ``ValueError``. The payload's CRC32 decides; pixels are
never trusted without it.
"""

from __future__ import annotations

import base64
import hashlib
import struct
import zlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..models.registry import PERSPECTIVE_MODELS
from .lensinfo import decode, is_lensinfo, rodrigues

CHUNK = b"dsLi"      # ancillary, private, safe-to-copy
NQR = 8              # data codes (~160 B each keeps modules large, QR v10-11)
NPAR = 2             # XOR parity codes: one over the even data parts, one over the odd ones
INK = (24, 17, 14)   # background (BGR)
QUANT = 4            # colour step of the stored art-only picture
EDGE = 0.07          # QR picture: least distance of a code's white box from each edge, x side

NO_QR_HINT = ("this picture carries no QR codes, so only the original file can be read: use the "
              "lens.png file itself (not a screenshot), or write a shareable copy with QR codes "
              "(`ds-msp convert --lensinfo lensinfo.dsl --png lens_share.png --qr`)")


# ------------------------------------------------------------------ PNG chunk
def _png_add_chunk(png: bytes, ctype: bytes, data: bytes) -> bytes:
    i = png.rindex(b"IEND") - 4                        # start of the IEND chunk (its length field)
    crc = struct.pack(">I", zlib.crc32(ctype + data))
    return png[:i] + struct.pack(">I", len(data)) + ctype + data + crc + png[i:]


def _png_get_chunk(png: bytes, ctype: bytes) -> Optional[bytes]:
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    o = 8
    while o + 8 <= len(png):
        n, t = struct.unpack(">I4s", png[o:o + 8])
        d = png[o + 8:o + 8 + n]
        if t == ctype and struct.unpack(">I", png[o + 8 + n:o + 12 + n])[0] == zlib.crc32(t + d):
            return d
        o += 12 + n
    return None


# ------------------------------------------------------------------ QR codes
# Text of one code: "DSL" + part index (1 char) + n data parts (1 char) + pad bytes (2 hex)
# + base32(chunk) + ":" * filler. Parts 0..n-1 carry the payload (zero-padded to n equal chunks);
# part n = XOR of the even parts, part n+1 = XOR of the odd parts, so one unreadable code in each
# group is rebuilt. Filler ':' only changes the QR pattern (the encoder retries with it).
def _chunks(blob: bytes):
    k = -(-len(blob) // NQR)
    pad = NQR * k - len(blob)
    d = blob + bytes(pad)
    ch = [d[i * k:(i + 1) * k] for i in range(NQR)]
    par = [np.bitwise_xor.reduce([np.frombuffer(c, np.uint8) for c in ch[g::2]]).tobytes()
           for g in (0, 1)]
    return ch + par, pad


def _qr_img(i: int, chunk: bytes, pad: int, filler: int = 0) -> np.ndarray:
    txt = f"DSL{i}{NQR}{pad:02X}" + base64.b32encode(chunk).decode().rstrip("=") + ":" * filler
    p = cv2.QRCodeEncoder_Params()
    p.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    p.mode = cv2.QRCodeEncoder_MODE_ALPHANUMERIC
    return cv2.QRCodeEncoder.create(p).encode(txt)


def _b32(s: str) -> bytes:
    s = s.rstrip(":")
    return base64.b32decode(s + "=" * (-len(s) % 8))


def _assemble(parts: Dict[int, Tuple[int, int, bytes]]) -> Optional[bytes]:
    """``{index: (n, pad, chunk)}`` -> payload, or ``None`` while parts are missing."""
    if not parts:
        return None
    n, pad = next(iter(parts.values()))[:2]
    ch = {i: v[2] for i, v in parts.items()}
    for g in (0, 1):                                    # rebuild one missing data part per group
        grp = list(range(g, n, 2))
        miss = [i for i in grp if i not in ch]
        if len(miss) == 1 and (n + g) in ch:
            x = np.frombuffer(ch[n + g], np.uint8).copy()
            for i in grp:
                if i in ch:
                    x ^= np.frombuffer(ch[i], np.uint8)
            ch[miss[0]] = x.tobytes()
    if any(i not in ch for i in range(n)):
        return None
    d = b"".join(ch[i] for i in range(n))
    return d[:len(d) - pad] if pad else d


class _Parts:
    """Collects decoded QR texts until the payload can be assembled."""

    def __init__(self):
        self.parts: Dict[int, Tuple[int, int, bytes]] = {}
        self.seen = False                               # any lensinfo code text, parsed or not
        self.unparsed = False                           # a lensinfo code whose header does not parse
        self.patches = 0                                # code-like white patches (read or not)

    def take(self, t: str) -> None:
        if t and t.startswith("DSL"):
            self.seen = True
        if t and t.startswith("DSL") and len(t) > 7 and t[3].isdigit() and t[4].isdigit():
            try:
                self.parts[int(t[3])] = (int(t[4]), int(t[5:7], 16), _b32(t[7:]))
                return
            except (ValueError, base64.binascii.Error):
                pass
        if t and t.startswith("DSL"):
            self.unparsed = True

    def done(self) -> bool:
        return _assemble(self.parts) is not None


class _Once:
    """A ``cv2.QRCodeDetector`` that reads each distinct image once: an image with the same
    pixels as one read before (a flat picture's tiles, an Otsu threshold of an already black and
    white picture) gives back the first read's result, or raises its ``cv2.error`` again. The
    detector is deterministic, so what a scan finds is unchanged; only repeat reads are saved."""

    def __init__(self, det):
        self.det = det
        self.seen: Dict[tuple, tuple] = {}

    def _call(self, name: str, im: np.ndarray):
        c = np.ascontiguousarray(im)
        key = (name, c.shape, c.dtype.str,
               hashlib.sha256(memoryview(c).cast("B")).digest())
        if key not in self.seen:
            try:
                self.seen[key] = (True, getattr(self.det, name)(im))
            except cv2.error as e:
                self.seen[key] = (False, e)
        ok, out = self.seen[key]
        if not ok:
            raise out
        return out

    def detectAndDecode(self, im):
        return self._call("detectAndDecode", im)

    def detectAndDecodeMulti(self, im):
        return self._call("detectAndDecodeMulti", im)


def _read(det, im: np.ndarray) -> str:
    """One code's text, or "" -- also when OpenCV raises on a degenerate candidate (OpenCV 5.0
    does, for some tiles of a cropped and enlarged picture), so a bad patch never ends a scan."""
    try:
        return det.detectAndDecode(np.ascontiguousarray(im))[0]
    except cv2.error:
        return ""


def _read_multi(det, im: np.ndarray):
    try:
        ok, txts, _, _ = det.detectAndDecodeMulti(im)
    except cv2.error:
        return []
    return list(txts) if ok else []


def _scan_patches(det, im: np.ndarray, found: _Parts, count: bool = False) -> None:
    """Every bright, roughly square patch -- a code's white background, whole or cut by the edge
    of a cropped picture -- read on its own with a wide white margin added. Finds the codes
    wherever the layout put them, and gives back a quiet zone that a crop cut off. ``count``
    records how many such patches there are (to tell a cropped-off code band from no codes)."""
    h, w = im.shape
    n, _, st, _ = cv2.connectedComponentsWithStats((im > 200).astype(np.uint8), connectivity=4)
    side = max(30, min(h, w) // 60)
    cand = []
    for x, y, bw, bh, area in st[1:n]:
        if (bw >= side and bh >= side and max(bw, bh) <= 2.5 * min(bw, bh)
                and bw < 0.6 * w and 0.3 < area / float(bw * bh) < 0.9):
            cand.append((area, x, y, bw, bh))
    cand = sorted(cand, reverse=True)[:24]
    if count:
        found.patches = max(found.patches, len(cand))
    for _a, x, y, bw, bh in cand:
        pad = max(16, max(bw, bh) // 5)
        crop = cv2.copyMakeBorder(np.ascontiguousarray(im[y:y + bh, x:x + bw]), pad, pad, pad, pad,
                                  cv2.BORDER_CONSTANT, value=255)
        found.take(_read(det, crop))
        if found.done():
            return


def _scan_bands(det, im: np.ndarray, found: _Parts) -> None:
    """Layout-aligned crops: the shareable lens.png puts (NQR + NPAR) / 2 codes in a band above
    and below the art. Each crop gets a white quiet zone (OpenCV's detector is sensitive to where
    a crop edge falls)."""
    h, w = im.shape
    ncol = (NQR + NPAR) // 2
    band = int(round(h * 0.14))
    for y0, y1 in ((0, band), (h - band, h)):
        for c in range(ncol):
            x0, x1 = int(c * w / ncol), int((c + 1) * w / ncol)
            for m in (0, int(0.03 * w)):
                crop = im[max(0, y0 - m):min(h, y1 + m), max(0, x0 - m):min(w, x1 + m)]
                crop = cv2.copyMakeBorder(np.ascontiguousarray(crop), 16, 16, 16, 16,
                                          cv2.BORDER_CONSTANT, value=255)
                t = _read(det, crop)
                found.take(t)
                if t:
                    break


def _scan_tiles(det, im: np.ndarray, found: _Parts) -> None:
    """Overlapping quarter-size tiles, for a picture that was cropped or re-laid out."""
    h, w = im.shape
    th, tw = h // 4, w // 4
    for y0 in range(0, h - th + 1, max(1, th // 2)):
        for x0 in range(0, w - tw + 1, max(1, tw // 2)):
            found.take(_read(det, im[y0:y0 + th, x0:x0 + tw]))
            if found.done():
                return


def _from_qr(img: np.ndarray, found: Optional[_Parts] = None) -> Optional[bytes]:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = _Once(cv2.QRCodeDetector())
    found = _Parts() if found is None else found
    h0, w0 = g.shape
    base = 5.0 * 61 / (0.17 * w0)                     # ~5 px per module (codes span ~17% of width)
    first = True                                      # count code-like patches once
    for scale in (1.0, base, base * 1.3, base * 0.8, 2.0, 1.5, 0.5):
        if scale < 0.2 or max(h0, w0) * scale > 3200:   # very large inputs crash the detector
            continue
        gi = g if scale == 1.0 else cv2.resize(g, None, fx=scale, fy=scale,
                                                interpolation=cv2.INTER_CUBIC)
        for j, im in enumerate((gi, cv2.threshold(gi, 0, 255,
                                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])):
            for t in _read_multi(det, im):
                found.take(t)
            if found.done():
                return _assemble(found.parts)
            _scan_patches(det, im, found, count=(j == 0 and first))
            for scan in (_scan_bands, _scan_tiles):
                if found.done():
                    return _assemble(found.parts)
                scan(det, im, found)
            if found.done():
                return _assemble(found.parts)
        first = False
    return _assemble(found.parts)


# ------------------------------------------------------------------ art
# The part of the turbo colour map the views are drawn in: indigo-blue to yellow-green. The red
# end is left out; it turned a wide-reaching calibration into a wall of orange.
ART_RANGE = (0.06, 0.55)


def _turbo() -> np.ndarray:
    ramp = np.uint8(np.linspace(0, 255, 256))[:, None]
    return cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)[:, 0]


def _draw_art(info: dict, src_m, size: int, max_angle_deg: float = 180.0) -> np.ndarray:
    """The square art: incidence rings and azimuth spokes through the lens, the sensor outline,
    and every stored board view (grid lines + detected corners), coloured by its mean incidence
    angle (blue to yellow, normalised to the widest view) and brightened by its weight, with a soft
    glow. Drawn with 4-bit sub-pixel coordinates and anti-aliasing. ``max_angle_deg`` limits the
    rings and corners to the angle off axis the lens is valid for (a converted pinhole lens)."""
    W, H = info["W"], info["H"]
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = INK
    s = size * 0.80 / max(W, H)
    ox, oy = size / 2 - W * s / 2, size / 2 - H * s / 2

    def to(uv):
        # far-off projections (points behind a converted pinhole lens) would overflow int32:
        # clip them well outside the canvas instead of casting garbage
        xy = np.c_[ox + uv[:, 0] * s, oy + uv[:, 1] * s] * 16
        lim = 16.0 * 64 * size
        return np.round(np.clip(np.nan_to_num(xy, nan=-lim, posinf=lim, neginf=-lim),
                                -lim, lim)).astype(np.int32)

    def poly(canvas, uv, col, th=1):
        ok = np.all(np.isfinite(uv), 1)
        for seg in np.split(np.arange(len(uv)), np.where(~ok)[0]):
            seg = seg[ok[seg]]
            if len(seg) > 1:
                cv2.polylines(canvas, [to(uv[seg])], False, col, th, cv2.LINE_AA, 4)

    def rays(th, ph):
        th, ph = np.broadcast_arrays(np.asarray(th, float), np.asarray(ph, float))
        return np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]

    cos_lim = np.cos(np.radians(min(max_angle_deg, 180.0)))

    def through(X):
        """Project, leaving out rays beyond ``max_angle_deg`` (a polyline breaks there)."""
        uv, v = src_m.project(X)
        cz = X[:, 2] / np.maximum(np.linalg.norm(X, axis=1), 1e-12)
        keep = np.asarray(v, bool) & (cz >= cos_lim - 1e-12)
        return np.where(keep[:, None], uv, np.nan)

    # incidence rings every 15 deg (brighter every 90 deg), azimuth spokes every 30 deg
    ph = np.linspace(0, 2 * np.pi, 721)
    for deg in range(15, 181, 15):
        if deg > max_angle_deg:
            break
        major = deg % 90 == 0
        poly(img, through(rays(np.radians(deg), ph)), (190, 160, 110) if major else (120, 96, 70),
             2 if major else 1)
    th = np.linspace(0, np.radians(min(max_angle_deg, 180.0)), 361)
    for deg in range(0, 360, 30):
        poly(img, through(rays(th, np.radians(deg))), (70, 56, 44))
    corners = to(np.array([[0.0, 0.0], [W, H]])) // 16
    cv2.rectangle(img, tuple(int(v) for v in corners[0]), tuple(int(v) for v in corners[1]),
                  (150, 130, 110), 1, cv2.LINE_AA)

    # board views from the payload: colour is how far off the optical axis the view's detected
    # corners sit (the cool part of turbo, ART_RANGE: blue at the centre to yellow at the widest
    # view), brightness is its weight; light views
    # first so the heavy ones sit on top
    def within(p, m):
        """The view's corners within ``max_angle_deg`` of the optical axis."""
        Xc = info["board"] @ rodrigues(np.asarray(p[:3], float)).T + np.asarray(p[3:], float)
        cz = Xc[:, 2] / np.maximum(np.linalg.norm(Xc, axis=1), 1e-12)
        return np.asarray(m, bool) & (np.degrees(np.arccos(np.clip(cz, -1, 1))) <= max_angle_deg)

    views = [(p, w, within(p, m)) for p, w, m in info["views"]]
    views = [v for v in views if v[2].sum() >= 2] or info["views"]
    ws = np.array([v[1] for v in views])
    inc = []
    for p, _w, m in views:
        Xc = info["board"][m] @ rodrigues(np.asarray(p[:3], float)).T + np.asarray(p[3:], float)
        cz = Xc[:, 2] / np.maximum(np.linalg.norm(Xc, axis=1), 1e-12)
        inc.append(float(np.degrees(np.arccos(np.clip(cz, -1, 1))).mean()) if len(Xc) else 0.0)
    inc = np.asarray(inc)
    span = max(float(inc.max()), 1e-9) if len(inc) else 1.0
    cmap = _turbo()
    xs, ys = info["xs"], info["ys"]
    t = np.linspace(0, 1, 120)
    lines = ([np.c_[np.full(len(t), a), ys[0] + t * (ys[-1] - ys[0]), np.zeros(len(t))] for a in xs]
             + [np.c_[xs[0] + t * (xs[-1] - xs[0]), np.full(len(t), a), np.zeros(len(t))] for a in ys])
    over = np.zeros_like(img)
    for (p, _w, m), wi, ai in sorted(zip(views, ws, inc), key=lambda a: a[1]):
        lit = 0.45 + 0.55 * float(np.clip(wi / ws.max(), 0, 1))
        lo, hi = ART_RANGE
        col = tuple(int(c * lit) for c in cmap[int((lo + (hi - lo) * np.clip(ai / span, 0, 1)) * 255)])
        Rm = rodrigues(np.asarray(p[:3], float))
        tv = np.asarray(p[3:], float)
        for Xl in lines:
            poly(over, through(Xl @ Rm.T + tv), col)
        uv = through(info["board"][m] @ Rm.T + tv)
        for u in uv[np.all(np.isfinite(uv), 1)]:
            cv2.circle(over, tuple(int(v) for v in to(u[None])[0]), 24, col, -1, cv2.LINE_AA, 4)
    glow = cv2.GaussianBlur(over, (0, 0), sigmaX=size / 300)
    img = cv2.addWeighted(img, 1.0, glow, 0.2, 0)
    return cv2.addWeighted(img, 1.0, over, 0.85, 0)


def _caption(img: np.ndarray, info: dict, y: int) -> None:
    W, H = info["W"], info["H"]
    c = info.get("converted")
    model = (c.model if c else info["model"]).upper()
    pr = ", ".join(f"{v:.4g}" for v in (c.params if c else info["params"]))
    head = (f"DS-MSP lensinfo  {model}  {W}x{H}  {len(info['views'])} views  "
            f"{len(info['_blob'])} B")
    lines = [head, f"[{pr}]"]
    if c:
        fov = "all its data" if c.max_fov_deg is None else f"{c.max_fov_deg:g} deg field of view"
        lines.append(f"converted from {info['model'].upper()}: {c.fit_rms_px:.3g} px over {fov}")
        y -= 24
    for i, txt in enumerate(lines):
        cv2.putText(img, txt, (24, y + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 185, 165),
                    1, cv2.LINE_AA)


def _add_qr_bands(art: np.ndarray, blob: bytes) -> np.ndarray:
    """One row of codes above and one below the art. Each code is self-checked at 1x and 0.6x;
    if OpenCV cannot read it, ':' filler changes its pattern and it is redrawn.

    Every code, with its white margin, keeps at least ``EDGE`` of the picture's height from the top
    and bottom edges and ``EDGE`` of its width from the sides, so a picture cropped by that much on any side still holds
    every code whole: the columns are packed towards the middle, and background is added above,
    below and (for large codes) at the sides. Older pictures put the rows at the very edge."""
    size = art.shape[1]
    chunks, padb = _chunks(blob)
    ncode = len(chunks)
    nrow = -(-ncode // 2)
    qr = [_qr_img(i, c, padb) for i, c in enumerate(chunks)]
    q = max(m.shape[0] for m in qr) + 2
    cell = max(3, (size // nrow - 20) // (q + 4))     # module size: as large as the width allows
    qpx_max = q * cell
    pitch = qpx_max + 8 * cell                         # white box (code + 2 modules) + 4 modules
    band = qpx_max + 6 * cell
    # outer rows of background put the first code row EDGE * height below the top; the picture is
    # widened past the art when the packed codes would come closer than EDGE * width to a side
    outer = max(0, int(np.ceil((EDGE * (size + 2 * band) - cell) / (1 - 2 * EDGE))))
    h = size + 2 * (band + outer)
    w = max(size, int(np.ceil(((nrow - 1) * pitch + qpx_max + 4 * cell) / (1 - 2 * EDGE))))
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = INK
    ax = (w - size) // 2
    img[band + outer:band + outer + size, ax:ax + size] = art
    det = cv2.QRCodeDetector()
    for k in range(ncode):
        row, col = divmod(k, nrow)
        y = outer + 3 * cell if row == 0 else h - outer - band + 3 * cell
        cx = w // 2 + int(round((col - (nrow - 1) / 2) * pitch))
        for filler in range(12):
            qi = qr[k] if filler == 0 else _qr_img(k, chunks[k], padb, filler)
            qpx = qi.shape[0] * cell
            x = cx - qpx // 2
            img[y - 3 * cell:y + qpx_max + 3 * cell, cx - pitch // 2 + 1:cx + pitch // 2 - 1] = INK
            img[y - 2 * cell:y + qpx + 2 * cell, x - 2 * cell:x + qpx + 2 * cell] = 255
            img[y:y + qpx, x:x + qpx] = cv2.cvtColor(
                cv2.resize(qi, (qpx, qpx), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            tile = cv2.cvtColor(img[y - 3 * cell:y + qpx + 3 * cell, x - 3 * cell:x + qpx + 3 * cell],
                                cv2.COLOR_BGR2GRAY)
            small = cv2.resize(tile, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
            if all(_read(det, t).startswith(f"DSL{k}") for t in (tile, small)):
                break
    return img


def _info_dict(blob: bytes):
    li = decode(blob)
    info = {"W": li.width, "H": li.height, "views": li.views(), "board": li.board_points(),
            "xs": li.xs, "ys": li.ys, "params": li.params, "model": li.model, "_blob": blob,
            "converted": li.converted}
    return info, li.lens_model()


def _valid_angle(c) -> float:
    """How far off axis (deg) a file's lens may be drawn: all of it for a calibration; for a
    conversion, half its valid field of view, and below 90 deg for a pinhole model."""
    if c is None:
        return 180.0
    limit = 180.0 if c.max_fov_deg is None else c.max_fov_deg / 2.0
    return min(limit, 89.0) if c.model in PERSPECTIVE_MODELS else limit


def render(blob: bytes, *, size: int = 1200, qr: bool = False) -> np.ndarray:
    """The ``lens.png`` picture (BGR) for a ``lensinfo`` payload, without the payload chunk.
    ``qr=True`` adds code bands that survive a screenshot within the tested range (0.35x-2x, PNG or
    JPEG quality >= 40, cropped by up to 7% on every side; see
    docs/process/quality/COMPATIBILITY.md) (then ``size`` is at least 1800 so every code keeps
    modules large enough to read)."""
    info, src_m = _info_dict(blob)
    if qr:
        size = max(size, 1800)
    art = _draw_art(info, src_m, size, _valid_angle(info["converted"]))
    _caption(art, info, size - 40)
    return _add_qr_bands(art, blob) if qr else art


def encode_png(blob: bytes, path=None, *, size: int = 1200, qr: bool = False) -> bytes:
    """Render ``lens.png`` for a ``lensinfo`` payload, with the payload in a PNG chunk; write it to
    ``path`` if given. ``qr=True`` makes the shareable picture that a screenshot still decodes.

    The art-only picture is stored with 4-level colour steps (PSNR about 46 dB against the
    rendering, about 30% smaller); the QR picture is stored exactly as drawn."""
    img = render(blob, size=size, qr=qr)
    if not qr:
        img = ((img.astype(np.int32) // QUANT) * QUANT + QUANT // 2).clip(0, 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    data = _png_add_chunk(png.tobytes(), CHUNK, blob)
    if path is not None:
        Path(path).write_bytes(data)
    return data


def decode_png(data) -> bytes:
    """Payload bytes from a ``lens.png`` (file path or bytes): PNG chunk, else its QR codes.
    Raises ``ValueError`` when neither copy passes the CRC."""
    if isinstance(data, (str, Path)):
        data = Path(data).read_bytes()
    b = _png_get_chunk(data, CHUNK)
    if b is not None and is_lensinfo(b):
        return b
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a readable image")
    return decode_image(img)


def decode_image(img: np.ndarray) -> bytes:
    """Payload bytes from an already-loaded image (e.g. a screenshot), via its QR codes. The
    ``ValueError`` says which case it is: too few codes read, codes of an older format, code-like
    patches none of which could be read, or no codes at all."""
    found = _Parts()
    b = _from_qr(img, found)
    if b is not None and is_lensinfo(b):
        return b
    if b is not None:
        raise ValueError("this picture's lensinfo QR codes were all read, but the payload they make up "
                         "fails its checksum. Open the original lensinfo.dsl or lens.png instead")
    if found.parts:
        total = next(iter(found.parts.values()))[0] + NPAR
        miss = [i for i in range(total) if i not in found.parts]
        raise ValueError(
            f"this picture has lensinfo QR codes, but only {len(found.parts)} of its {total} could be "
            f"read (missing: {', '.join(map(str, miss))}; one missing code among the even parts and "
            "one among the odd parts can be rebuilt, no more). They may be cut off by a crop, covered "
            "or too small: use the whole picture, with both rows of codes, or open the original "
            "lensinfo.dsl or lens.png")
    if found.seen:
        raise ValueError("this picture has lensinfo QR codes, but they do not make up a payload this "
                         "version can read: they are from an older lensinfo format. Open the "
                         "original lensinfo.dsl or lens.png instead")
    if found.patches >= 2:
        raise ValueError(
            "this picture has patches that look like QR codes, but none of them could be read: they "
            "are probably cut off by a crop, or too small or blurred. Use the whole picture, with "
            "both rows of codes, or open the original lensinfo.dsl or lens.png")
    raise ValueError(f"no valid lensinfo payload in this image: {NO_QR_HINT}")
