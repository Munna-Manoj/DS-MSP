"""``lensinfo``: a 1 KB calibration export from which another camera model can be re-derived.

A lens-only conversion (:func:`ds_msp.adapt.convert`) knows the source lens and the image
size, but not *where the board was seen* nor that *each view's corners move together under one
rigid pose*. A direct calibration of the target model uses both. ``lensinfo`` keeps exactly
that, compactly: about 95 representative board views (pose + the corners that were actually
detected) chosen by k-medoids over the calibration's views, plus the source lens. A converter
(:func:`ds_msp.adapt.convert_from_lensinfo`) renders those corners through the source lens and
re-fits the target with the poses free. Measured on 4 real cameras (130-190 deg), 7 model pairs
and in-sample / held-out splits (3 view selections, 174 runs), the result is within +1% (worst
+0.52%, median about -1.7%) of a direct DS-MSP calibration of the target, at 1024 bytes. No
images, corner lists or logs.

Binary layout (little-endian), version 2::

    "DSLI" | version u8 | name_len u8 | model name (ascii) | n_params u8 | params f32[n]
    | width u16 | height u16 | nx u8 | ny u8 | board x coords f16[nx] | board y coords f16[ny]
    | robust_scale f16 | K u16 | pose lo f16[6] | pose hi f16[6]
    | origin u8 [ | converted block ] | bit-packed views | CRC32

``origin`` is 0 for a calibration and 1 for a conversion. A conversion keeps the calibration
it came from unchanged (model, parameters, views, noise) and adds the converted lens::

    converted block = name_len u8 | model name | n_params u8 | params f32[n]
                      | fit RMS px f16 | valid field of view deg f16 (0 = all) | fit reach deg f16

so converting a converted file again always starts from the original calibration: any number
of generations gives what one conversion of the original gives. Version 1 (no ``origin``) is
still read, as a calibration.

Board corners are the planar lattice ``(x_i, y_j, 0)`` (checkerboard, ChArUco and AprilGrid
corners all lie on one). Each view, bit-packed LSB first: pose (rvec, tvec) 6 x 8 bits in
``[lo, hi]`` | per-corner weight 4 bits (``2**((q-15)/2)``, relative) | mask mode 1 bit | mode 0: row/col index
ranges (the corners in that rectangle that land in the image), used only when that reproduces
the detected set exactly; mode 1: the raw ``nx*ny``-bit mask.

The model is stored by name, so a file written today stays readable when new models are
added, and conversion targets need only ``project``, ``from_params`` and ``param_bounds``, so models
added later can be converted to; the measured accuracy above is for the tested pairs.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.contracts import CameraModel
from ..core.robust import mad_scale
from ..models.registry import canonical_name, model_class

MAGIC = b"DSLI"
VERSION = 2
READABLE_VERSIONS = (1, 2)
DEFAULT_LIMIT = 1024  #: bytes; met +1% on every measured case (1280 B: worst +0.34%)
POSE_BITS = 8
WEIGHT_BITS = 4


# ---------------------------------------------------------------------------- geometry
def residual_scale(
    model: CameraModel,
    X_world_list: Sequence[np.ndarray],
    keypoints_list: Sequence[np.ndarray],
    visibility_list: Optional[Sequence[np.ndarray]],
    poses: Sequence,
) -> float:
    """The calibration's robust inlier noise in pixels: ``kappa * MAD`` of the per-corner
    reprojection error norms at the solved poses (:func:`ds_msp.core.robust.mad_scale`, the
    estimator ``robust_scale="auto"`` re-estimates each iteration, here without its floor).
    It is the per-axis corner noise sigma for Gaussian noise. ``0.0`` when no corner projects."""
    norms = []
    for i, (X, U, (r, t)) in enumerate(zip(X_world_list, keypoints_list, poses)):
        X = np.asarray(X, float).reshape(-1, 3)
        U = np.asarray(U, float).reshape(-1, 2)
        v = np.ones(len(X), bool) if visibility_list is None else np.asarray(visibility_list[i], bool)
        Xc = X[v] @ rodrigues(np.ravel(r)).T + np.ravel(t)
        uv, ok = model.project(Xc)
        d = np.linalg.norm(np.asarray(uv, float) - U[v], axis=1)
        norms.append(d[np.asarray(ok, bool) & np.isfinite(d)])
    n = np.concatenate(norms) if norms else np.empty(0)
    return mad_scale(n, floor=0.0) if n.size else 0.0


def rodrigues(r: np.ndarray) -> np.ndarray:
    """Rotation matrices for rotation vectors ``r`` (..., 3) -> (..., 3, 3)."""
    r = np.asarray(r, float)
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(th, 1e-12)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    Kx = np.stack(
        [
            np.stack([zero, -kz, ky], -1),
            np.stack([kz, zero, -kx], -1),
            np.stack([-ky, kx, zero], -1),
        ],
        -2,
    )
    c, s = np.cos(th)[..., None], np.sin(th)[..., None]
    eye = np.broadcast_to(np.eye(3), Kx.shape)
    return eye + s * Kx + (1 - c) * (Kx @ Kx)


def transform(X: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Board points ``X`` (N,3) into the camera frame for ``pose`` = (rvec, tvec)."""
    pose = np.asarray(pose, float)
    return X @ rodrigues(pose[:3]).T + pose[3:]


# ---------------------------------------------------------------------------- container
@dataclass
class Conversion:
    """The converted lens a conversion's ``lensinfo`` carries next to the original calibration."""

    model: str
    params: np.ndarray
    fit_rms_px: float  #: RMS of the converted lens on the original's rendered corners
    max_fov_deg: Optional[float]  #: full field of view it is valid for; ``None`` = all the data
    fit_reach_deg: float  #: how far off axis the fitted corners reach

    def camera_model(self) -> CameraModel:
        return model_class(self.model).from_params(np.asarray(self.params, float))


@dataclass
class LensInfo:
    """Decoded ``lensinfo``: the source lens and its representative board views.

    ``model``/``params`` are always the original calibration's, and so is every view; a file
    written by a conversion also holds ``converted``, the lens it was converted to."""

    model: str
    params: np.ndarray
    width: int
    height: int
    xs: np.ndarray  #: board lattice x coordinates
    ys: np.ndarray  #: board lattice y coordinates
    poses: np.ndarray  #: (K, 6) rvec, tvec
    weights: np.ndarray  #: (K,)
    masks: np.ndarray  #: (K, nx*ny) bool, detected corners
    robust_scale: float = 0.0  #: inlier corner noise sigma, px (:func:`residual_scale`); 0 = unknown
    n_bytes: int = 0
    extra: dict = field(default_factory=dict)
    converted: Optional[Conversion] = None

    def source_model(self) -> CameraModel:
        """The original calibration's lens (also for a converted file)."""
        return model_class(self.model).from_params(np.asarray(self.params, float))

    def lens_model(self) -> CameraModel:
        """The lens this file presents: the converted one when there is one, else the original."""
        return self.converted.camera_model() if self.converted else self.source_model()

    def board_points(self) -> np.ndarray:
        """Lattice corners (nx*ny, 3), index ``i*ny + j`` for ``(xs[i], ys[j])``."""
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
        return np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]

    def views(self) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        return [(p, float(w), m) for p, w, m in zip(self.poses, self.weights, self.masks)]


# ---------------------------------------------------------------------------- lattice
def board_lattice(X_world_list: Sequence[np.ndarray], tol: float = 1e-6):
    """Infer the planar lattice ``(xs, ys)`` that holds every board corner, and a function
    mapping corners to lattice indices. Raises ``ValueError`` for a non-planar or non-lattice
    target (those are not supported by format version 1)."""
    allX = np.vstack([np.asarray(x, float).reshape(-1, 3) for x in X_world_list])
    if np.abs(allX[:, 2]).max() > tol:
        raise ValueError("lensinfo v1 needs a planar board (z = 0)")

    def uniq(v):
        v = np.sort(v)
        keep = np.r_[True, np.diff(v) > 1e-6 * max(1.0, np.abs(v).max())]
        return v[keep]

    xs, ys = uniq(allX[:, 0]), uniq(allX[:, 1])
    if len(xs) > 255 or len(ys) > 255:
        raise ValueError("board lattice larger than 255 x 255")

    def index(X):
        X = np.asarray(X, float).reshape(-1, 3)
        i = np.abs(X[:, 0, None] - xs[None]).argmin(1)
        j = np.abs(X[:, 1, None] - ys[None]).argmin(1)
        if np.max(np.abs(xs[i] - X[:, 0])) > 1e-4 * max(1.0, np.ptp(xs)) or np.max(
            np.abs(ys[j] - X[:, 1])
        ) > 1e-4 * max(1.0, np.ptp(ys)):
            raise ValueError("board corners are not on one lattice")
        return i * len(ys) + j

    return xs, ys, index


# ---------------------------------------------------------------------------- selection
def _features(model: CameraModel, X: np.ndarray, pose: np.ndarray, W: int, H: int) -> np.ndarray:
    uv, _ = model.project(transform(X, pose))
    Pc = transform(X, pose)
    th = np.arccos(np.clip(Pc[:, 2] / np.linalg.norm(Pc, axis=1), -1, 1))
    nrm = rodrigues(pose[:3])[:, 2]
    c = pose[3:]
    tilt = abs(nrm @ c) / max(np.linalg.norm(c), 1e-12)
    return np.array(
        [
            np.nanmean(uv[:, 0]) / W,
            np.nanmean(uv[:, 1]) / H,
            np.nanstd(uv[:, 0]) / W,
            np.nanstd(uv[:, 1]) / H,
            th.mean(),
            th.max(),
            tilt,
            np.log(max(np.linalg.norm(c), 1e-12)),
        ]
    )


def select_views(
    model: CameraModel,
    X_list: Sequence[np.ndarray],
    poses: np.ndarray,
    width: int,
    height: int,
    k: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """k-medoids over per-view coverage features (rendered-corner centroid and spread, mean and
    max incidence, board tilt, log distance). Returns medoid indices and per-corner weights:
    the corners a cluster represents divided by the medoid's own corner count, so a partial
    (peripheral) view stands for as many corners as the views it replaces."""
    F = np.asarray([_features(model, X, p, width, height) for X, p in zip(X_list, poses)])
    F = np.nan_to_num((F - F.mean(0)) / (F.std(0) + 1e-9))
    n = np.asarray([len(X) for X in X_list], float)
    if k >= len(F):
        return np.arange(len(F)), np.ones(len(F))
    rng = np.random.default_rng(seed)
    C = [F[rng.integers(len(F))]]
    for _ in range(k - 1):  # k-means++ seeding
        d = np.min(((F[:, None] - np.asarray(C)[None]) ** 2).sum(-1), 1)
        C.append(F[rng.choice(len(F), p=d / d.sum())] if d.sum() > 0 else F[rng.integers(len(F))])
    C = np.asarray(C)
    for _ in range(50):
        lab = np.argmin(((F[:, None] - C[None]) ** 2).sum(-1), 1)
        Cn = np.asarray([F[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(Cn, C):
            break
        C = Cn
    idx, w = [], []
    for j in range(k):
        mem = np.where(lab == j)[0]
        if len(mem):
            med = mem[np.argmin(((F[mem] - C[j]) ** 2).sum(-1))]
            idx.append(med)
            w.append(n[mem].sum() / n[med])
    return np.asarray(idx), np.asarray(w)


# ---------------------------------------------------------------------------- bit stream
class _BitWriter:
    def __init__(self):
        self.acc, self.n = 0, 0

    def put(self, v: int, bits: int):
        self.acc |= (int(v) & ((1 << bits) - 1)) << self.n
        self.n += bits

    def bytes(self) -> bytes:
        return self.acc.to_bytes((self.n + 7) // 8, "little")


class _BitReader:
    def __init__(self, b: bytes):
        self.acc, self.n = int.from_bytes(b, "little"), 0

    def get(self, bits: int) -> int:
        v = (self.acc >> self.n) & ((1 << bits) - 1)
        self.n += bits
        return v


def _nbits(n: int) -> int:
    return max(1, int(np.ceil(np.log2(max(n, 2)))))


def _in_image(model: CameraModel, X: np.ndarray, pose: np.ndarray, W: int, H: int) -> np.ndarray:
    uv, v = model.project(transform(X, pose))
    return (
        np.asarray(v, bool)
        & np.all(np.isfinite(uv), 1)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < W)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < H)
    )


def _rect(mask: np.ndarray, nx: int, ny: int):
    g = mask.reshape(nx, ny)
    r = np.where(g.any(1))[0]
    c = np.where(g.any(0))[0]
    return int(r[0]), int(r[-1]), int(c[0]), int(c[-1])


def _rect_mask(i0, i1, j0, j1, nx, ny) -> np.ndarray:
    o = np.zeros((nx, ny), bool)
    o[i0 : i1 + 1, j0 : j1 + 1] = True
    return o.ravel()


# ---------------------------------------------------------------------------- codec
def _quantise_range(A: np.ndarray):
    lo, hi = A.min(0), A.max(0)
    lo16 = np.nextafter(lo.astype(np.float16), np.float16(-np.inf))
    hi16 = np.nextafter(hi.astype(np.float16), np.float16(np.inf))
    return lo16, hi16


def encode(info: LensInfo) -> bytes:
    """Serialise ``info`` (poses are quantised; masks are exact)."""
    src = info.source_model()
    W, H = int(info.width), int(info.height)
    nx, ny = len(info.xs), len(info.ys)
    Xb = info.board_points()
    name = canonical_name(info.model).encode("ascii")
    pr = np.asarray(info.params, np.float32)
    A = np.asarray(info.poses, float)
    if "pose_lo" in info.extra:  # decoded file: keep its range -> byte-stable
        lo16, hi16 = (
            np.asarray(info.extra["pose_lo"], np.float16),
            np.asarray(info.extra["pose_hi"], np.float16),
        )
    else:
        lo16, hi16 = _quantise_range(A)
    lo, hi = lo16.astype(float), hi16.astype(float)
    span = np.maximum(hi - lo, 1e-6)
    top = (1 << POSE_BITS) - 1
    qp = np.clip(np.round((A - lo) / span * top), 0, top).astype(int)
    Pq = lo + qp / top * span
    w = np.asarray(info.weights, float)
    qw = np.clip(np.round(2 * np.log2(np.maximum(w, 1e-12) / w.max())) + 15, 0, 15).astype(int)
    bw = _BitWriter()
    bx, by = _nbits(nx), _nbits(ny)
    for k in range(len(A)):
        for j in range(6):
            bw.put(qp[k, j], POSE_BITS)
        bw.put(qw[k], WEIGHT_BITS)
        m = np.asarray(info.masks[k], bool)
        i0, i1, j0, j1 = _rect(m, nx, ny)
        if np.array_equal(_rect_mask(i0, i1, j0, j1, nx, ny) & _in_image(src, Xb, Pq[k], W, H), m):
            bw.put(0, 1)
            bw.put(i0, bx)
            bw.put(i1, bx)
            bw.put(j0, by)
            bw.put(j1, by)
        else:
            bw.put(1, 1)
            for bit in m:
                bw.put(int(bit), 1)
    b = bytearray(MAGIC) + struct.pack("<BB", VERSION, len(name)) + name
    b += struct.pack("<B", len(pr)) + pr.tobytes() + struct.pack("<HHBB", W, H, nx, ny)
    b += np.asarray(info.xs, "<f2").tobytes() + np.asarray(info.ys, "<f2").tobytes()
    b += struct.pack("<eH", float(info.robust_scale), len(A))
    b += np.r_[lo16, hi16].astype("<f2").tobytes() + _origin_block(info.converted) + bw.bytes()
    b += struct.pack("<I", zlib.crc32(bytes(b)))
    return bytes(b)


def _origin_block(c: Optional[Conversion]) -> bytes:
    if c is None:
        return b"\x00"
    name = canonical_name(c.model).encode("ascii")
    pr = np.asarray(c.params, np.float32)
    fov = 0.0 if c.max_fov_deg is None else float(c.max_fov_deg)
    return (b"\x01" + struct.pack("<B", len(name)) + name + struct.pack("<B", len(pr)) + pr.tobytes()
            + struct.pack("<eee", float(c.fit_rms_px), fov, float(c.fit_reach_deg)))


def _read_origin(b: bytes, o: int) -> Tuple[Optional[Conversion], int]:
    (origin,) = struct.unpack_from("<B", b, o)
    o += 1
    if origin == 0:
        return None, o
    if origin != 1:
        raise ValueError(f"unknown lensinfo origin {origin}")
    (nl,) = struct.unpack_from("<B", b, o)
    name = b[o + 1 : o + 1 + nl].decode("ascii")
    o += 1 + nl
    (npar,) = struct.unpack_from("<B", b, o)
    pr = np.frombuffer(b, "<f4", npar, o + 1).astype(float)
    o += 1 + 4 * npar
    rms, fov, reach = struct.unpack_from("<eee", b, o)
    return Conversion(name, pr, float(rms), None if fov == 0 else float(fov), float(reach)), o + 6


def with_conversion(info: LensInfo, model: CameraModel, *, fit_rms_px: float,
                    max_fov_deg: Optional[float], fit_reach_deg: float) -> bytes:
    """The payload of ``info``'s original calibration plus ``model`` as the converted lens.
    Any conversion ``info`` already held is replaced: the original is all a later conversion
    needs, so only the latest is kept."""
    out = LensInfo(info.model, info.params, info.width, info.height, info.xs, info.ys, info.poses,
                   info.weights, info.masks, info.robust_scale, extra=dict(info.extra),
                   converted=Conversion(canonical_name(model.name), np.asarray(model.params, float),
                                        fit_rms_px, max_fov_deg, fit_reach_deg))
    return encode(out)


def is_lensinfo(b: bytes) -> bool:
    return len(b) > 12 and b[:4] == MAGIC and struct.unpack("<I", b[-4:])[0] == zlib.crc32(b[:-4])


def decode(b: bytes) -> LensInfo:
    """Parse and CRC-check a ``lensinfo`` payload."""
    b = bytes(b)
    if b[:4] != MAGIC:
        raise ValueError("not a DS-MSP lensinfo payload (bad magic)")
    if struct.unpack("<I", b[-4:])[0] != zlib.crc32(b[:-4]):
        raise ValueError("lensinfo payload is corrupt (CRC32 mismatch)")
    ver, nl = struct.unpack_from("<BB", b, 4)
    o = 6
    if ver not in READABLE_VERSIONS:
        raise ValueError(f"unsupported lensinfo version {ver}")
    name = b[o : o + nl].decode("ascii")
    o += nl
    (npar,) = struct.unpack_from("<B", b, o)
    o += 1
    pr = np.frombuffer(b, "<f4", npar, o).astype(float)
    o += 4 * npar
    W, H, nx, ny = struct.unpack_from("<HHBB", b, o)
    o += 6
    xs = np.frombuffer(b, "<f2", nx, o).astype(float)
    o += 2 * nx
    ys = np.frombuffer(b, "<f2", ny, o).astype(float)
    o += 2 * ny
    rs, K = struct.unpack_from("<eH", b, o)
    o += 4
    r = np.frombuffer(b, "<f2", 12, o).astype(float)
    o += 24
    converted = None
    if ver >= 2:
        converted, o = _read_origin(b, o)
    lo, hi = r[:6], r[6:]
    span = np.maximum(hi - lo, 1e-6)
    top = (1 << POSE_BITS) - 1
    info = LensInfo(
        name,
        pr,
        W,
        H,
        xs,
        ys,
        np.zeros((0, 6)),
        np.zeros(0),
        np.zeros((0, nx * ny), bool),
        float(rs),
        len(b),
    )
    src = info.source_model()
    Xb = info.board_points()
    br = _BitReader(b[o:-4])
    bx, by = _nbits(nx), _nbits(ny)
    P, Wt, M = [], [], []
    for _ in range(K):
        p = lo + np.array([br.get(POSE_BITS) for _ in range(6)]) / top * span
        wq = br.get(WEIGHT_BITS)
        if br.get(1) == 0:
            i0, i1, j0, j1 = br.get(bx), br.get(bx), br.get(by), br.get(by)
            m = _rect_mask(i0, i1, j0, j1, nx, ny) & _in_image(src, Xb, p, W, H)
        else:
            m = np.array([br.get(1) for _ in range(nx * ny)], bool)
        P.append(p)
        Wt.append(2.0 ** ((wq - 15) / 2))
        M.append(m)
    info.poses, info.weights, info.masks = np.asarray(P), np.asarray(Wt), np.asarray(M, bool)
    info.extra = {"pose_lo": r[:6].astype(np.float16), "pose_hi": r[6:].astype(np.float16)}
    info.converted = converted
    return info


# ---------------------------------------------------------------------------- writer
def build_lensinfo(
    model: CameraModel,
    X_world_list: Sequence[np.ndarray],
    visibility_list: Optional[Sequence[np.ndarray]],
    poses: Sequence,
    width: int,
    height: int,
    *,
    limit: int = DEFAULT_LIMIT,
    seed: int = 0,
    robust_scale: float = 0.0,
) -> bytes:
    """Write the export for a finished calibration.

    ``X_world_list``/``visibility_list`` are the per-view board corners and detection masks the
    calibration used, ``poses`` its solved per-view poses as ``(rvec, tvec)``. As many
    representative views as fit in ``limit`` bytes are kept (1024 B holds about 95).
    ``robust_scale`` is the calibration's inlier corner noise in px (:func:`residual_scale`);
    it is recorded for the reader and not used by the conversion. ``0`` means unknown."""
    xs, ys, index = board_lattice(X_world_list)
    V = (
        [np.ones(len(x), bool) for x in X_world_list]
        if visibility_list is None
        else [np.asarray(v, bool) for v in visibility_list]
    )
    Xv = [np.asarray(x, float).reshape(-1, 3)[v] for x, v in zip(X_world_list, V)]
    P = np.asarray([np.r_[np.ravel(a), np.ravel(b)] for a, b in poses], float)
    keep = [i for i, x in enumerate(Xv) if len(x) >= 4]
    Xv, P = [Xv[i] for i in keep], P[keep]
    masks_all = []
    for x in Xv:
        m = np.zeros(len(xs) * len(ys), bool)
        m[index(x)] = True
        masks_all.append(m)
    name = canonical_name(model.name)
    K = min(len(P), 65535, max(1, (limit - 64) * 8 // (6 * POSE_BITS + WEIGHT_BITS + 13)))
    while True:
        idx, w = select_views(model, Xv, P, width, height, K, seed=seed)
        info = LensInfo(
            name,
            np.asarray(model.params, float),
            width,
            height,
            xs,
            ys,
            P[idx],
            np.asarray(w, float),
            np.asarray([masks_all[i] for i in idx]),
            robust_scale,
        )
        blob = encode(info)
        if len(blob) <= limit or K <= 1:
            return blob
        K = max(1, min(K - 1, int(K * limit / len(blob))))


def write_lensinfo(path, blob: bytes) -> Path:
    path = Path(path)
    path.write_bytes(blob)
    return path


def read_lensinfo(path) -> LensInfo:
    """Read a raw ``.dsl`` payload, a ``lens.png`` (PNG chunk first, then its QR codes), or a
    screenshot of a QR ``lens.png`` saved in any format OpenCV reads (JPEG, WebP, ...)."""
    data = Path(path).read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        from .lens_png import decode_png

        return decode(decode_png(data))
    if is_lensinfo(data):
        return decode(data)
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:  # neither a payload nor a picture: report it as a bad payload
        return decode(data)
    from .lens_png import decode_image

    return decode(decode_image(img))
