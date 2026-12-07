// Read a DS-MSP lensinfo payload (ds_msp/io/lensinfo.py, DSLI versions 1 and 2) from a .dsl file
// or from the private `dsLi` chunk of a lens.png (ds_msp/io/lens_png.py), and write the payload
// of a conversion's result (`with_conversion`). Every payload is checked against its CRC32.
import { modelOf } from "./models.ts";

export interface Conversion {
  model: string;
  params: number[];
  fitRmsPx: number;
  maxFovDeg: number | null;
  fitReachDeg: number;
}

export interface LensInfo {
  version: number;
  model: string;
  params: number[];
  width: number;
  height: number;
  xs: number[];
  ys: number[];
  /** (rvec, tvec) per stored view. */
  poses: number[][];
  weights: number[];
  /** Detected corners per view, index i*ny + j for (xs[i], ys[j]). */
  masks: boolean[][];
  robustScale: number;
  nBytes: number;
  converted: Conversion | null;
  /** The payload itself, and where its origin byte (or, for version 1, the views) begins and
   *  where the bit-packed views begin: a conversion's payload reuses them unchanged. */
  raw: Uint8Array;
  originAt: number;
  viewsAt: number;
}

const MAGIC = [0x44, 0x53, 0x4c, 0x49]; // "DSLI"
const POSE_BITS = 8;
const WEIGHT_BITS = 4;

let CRC_TABLE: Uint32Array | null = null;
export function crc32(b: Uint8Array, start = 0, end = b.length): number {
  if (!CRC_TABLE) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ b[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/** IEEE half, rounded to nearest even (as Python's struct "e"). */
export function floatToHalf(v: number): number {
  if (Number.isNaN(v)) return 0x7e00;
  const sign = v < 0 || Object.is(v, -0) ? 0x8000 : 0;
  const a = Math.abs(v);
  if (a === 0) return sign;
  if (a >= 65520) return sign | 0x7c00;
  if (a < 2 ** -14) {
    // subnormal: units of 2^-24
    const q = roundHalfEven(a / 2 ** -24);
    return sign | q; // q may reach 1024 = smallest normal, which is the right bit pattern
  }
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1;
  if (2 ** (e + 1) <= a) e += 1;
  let m = roundHalfEven((a / 2 ** e - 1) * 1024);
  if (m === 1024) { m = 0; e += 1; }
  if (e + 15 >= 31) return sign | 0x7c00;
  return sign | ((e + 15) << 10) | m;
}

export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

const nbits = (n: number) => Math.max(1, Math.ceil(Math.log2(Math.max(n, 2))));

class BitReader {
  private n = 0;
  private b: Uint8Array;
  private start: number;
  private end: number;
  constructor(b: Uint8Array, start: number, end: number) { this.b = b; this.start = start; this.end = end; }
  get(bits: number): number {
    let v = 0;
    for (let i = 0; i < bits; i++, this.n++) {
      const byte = this.start + (this.n >> 3);
      const bit = byte < this.end ? (this.b[byte] >> (this.n & 7)) & 1 : 0;
      v |= bit << i;
    }
    return v;
  }
}

export function isLensinfo(b: Uint8Array): boolean {
  if (b.length <= 12 || MAGIC.some((m, i) => b[i] !== m)) return false;
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  return dv.getUint32(b.length - 4, true) === crc32(b, 0, b.length - 4);
}

/** Lattice corners (nx*ny, 3) flattened, index i*ny + j for (xs[i], ys[j]). */
export function boardPoints(info: Pick<LensInfo, "xs" | "ys">): Float64Array {
  const nx = info.xs.length, ny = info.ys.length;
  const X = new Float64Array(nx * ny * 3);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = i * ny + j;
    X[3 * k] = info.xs[i]; X[3 * k + 1] = info.ys[j];
  }
  return X;
}

/** Camera-frame point of board point X for pose (rvec, tvec): the Rodrigues formula of
 *  `lensinfo.rodrigues`, written per point. */
export function toCamera(p: ArrayLike<number>, o: number, X: number, Y: number, Z: number, out: Float64Array) {
  const rx = p[o], ry = p[o + 1], rz = p[o + 2];
  const th = Math.sqrt(rx * rx + ry * ry + rz * rz);
  const d = Math.max(th, 1e-12);
  const kx = rx / d, ky = ry / d, kz = rz / d;
  const c = Math.cos(th), s = Math.sin(th);
  const dot = (kx * X + ky * Y + kz * Z) * (1 - c);
  out[0] = X * c + (ky * Z - kz * Y) * s + kx * dot + p[o + 3];
  out[1] = Y * c + (kz * X - kx * Z) * s + ky * dot + p[o + 4];
  out[2] = Z * c + (kx * Y - ky * X) * s + kz * dot + p[o + 5];
}

/** Parse and CRC-check a payload (`lensinfo.decode`). */
export function decode(b: Uint8Array): LensInfo {
  if (b.length < 12 || MAGIC.some((m, i) => b[i] !== m)) throw new Error("not a DS-MSP lensinfo payload (bad magic)");
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (dv.getUint32(b.length - 4, true) !== crc32(b, 0, b.length - 4))
    throw new Error("lensinfo payload is corrupt (CRC32 mismatch)");
  const ver = b[4], nl = b[5];
  if (ver !== 1 && ver !== 2) throw new Error(`unsupported lensinfo version ${ver}`);
  let o = 6;
  const ascii = (s: number, n: number) => String.fromCharCode(...b.subarray(s, s + n));
  const name = ascii(o, nl); o += nl;
  const npar = b[o]; o += 1;
  const params: number[] = [];
  for (let i = 0; i < npar; i++, o += 4) params.push(dv.getFloat32(o, true));
  const W = dv.getUint16(o, true), H = dv.getUint16(o + 2, true), nx = b[o + 4], ny = b[o + 5];
  o += 6;
  const xs: number[] = [], ys: number[] = [];
  for (let i = 0; i < nx; i++, o += 2) xs.push(halfToFloat(dv.getUint16(o, true)));
  for (let i = 0; i < ny; i++, o += 2) ys.push(halfToFloat(dv.getUint16(o, true)));
  const rs = halfToFloat(dv.getUint16(o, true)), K = dv.getUint16(o + 2, true);
  o += 4;
  const r: number[] = [];
  for (let i = 0; i < 12; i++, o += 2) r.push(halfToFloat(dv.getUint16(o, true)));
  const originAt = o;
  let converted: Conversion | null = null;
  if (ver >= 2) {
    const origin = b[o]; o += 1;
    if (origin === 1) {
      const cnl = b[o]; const cname = ascii(o + 1, cnl); o += 1 + cnl;
      const cn = b[o]; o += 1;
      const cp: number[] = [];
      for (let i = 0; i < cn; i++, o += 4) cp.push(dv.getFloat32(o, true));
      const rms = halfToFloat(dv.getUint16(o, true)), fov = halfToFloat(dv.getUint16(o + 2, true)),
        reach = halfToFloat(dv.getUint16(o + 4, true));
      o += 6;
      converted = { model: cname, params: cp, fitRmsPx: rms, maxFovDeg: fov === 0 ? null : fov, fitReachDeg: reach };
    } else if (origin !== 0) throw new Error(`unknown lensinfo origin ${origin}`);
  }
  const viewsAt = o;
  const lo = r.slice(0, 6), hi = r.slice(6);
  const span = lo.map((l, i) => Math.max(hi[i] - l, 1e-6));
  const top = (1 << POSE_BITS) - 1;
  const src = modelOf(name);
  const Xb = boardPoints({ xs, ys });
  const br = new BitReader(b, viewsAt, b.length - 4);
  const bx = nbits(nx), by = nbits(ny);
  const poses: number[][] = [], weights: number[] = [], masks: boolean[][] = [];
  const Pc = new Float64Array(3), uv = new Float64Array(2);
  for (let k = 0; k < K; k++) {
    const p = lo.map((l, j) => l + (br.get(POSE_BITS) / top) * span[j]);
    const wq = br.get(WEIGHT_BITS);
    let m: boolean[];
    if (br.get(1) === 0) {
      const i0 = br.get(bx), i1 = br.get(bx), j0 = br.get(by), j1 = br.get(by);
      m = new Array(nx * ny).fill(false);
      for (let i = i0; i <= i1 && i < nx; i++) for (let j = j0; j <= j1 && j < ny; j++) {
        const q = i * ny + j;
        toCamera(p, 0, Xb[3 * q], Xb[3 * q + 1], Xb[3 * q + 2], Pc);
        const ok = src.project(params, Pc[0], Pc[1], Pc[2], uv);
        m[q] = ok && Number.isFinite(uv[0]) && Number.isFinite(uv[1]) && uv[0] >= 0 && uv[0] < W && uv[1] >= 0 && uv[1] < H;
      }
    } else {
      m = [];
      for (let q = 0; q < nx * ny; q++) m.push(br.get(1) === 1);
    }
    poses.push(p); weights.push(2 ** ((wq - 15) / 2)); masks.push(m);
  }
  return { version: ver, model: name, params, width: W, height: H, xs, ys, poses, weights, masks,
    robustScale: rs, nBytes: b.length, converted, raw: b, originAt, viewsAt };
}

/** The `dsLi` chunk of a PNG whose own CRC matches, else null (`lens_png._png_get_chunk`). */
export function pngChunk(png: Uint8Array, type = "dsLi"): Uint8Array | null {
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (png.length < 8 || sig.some((s, i) => png[i] !== s)) return null;
  const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
  const want = [...type].map((c) => c.charCodeAt(0));
  let o = 8;
  while (o + 8 <= png.length) {
    const n = dv.getUint32(o, false);
    if (o + 12 + n > png.length) break;
    const isType = want.every((c, i) => png[o + 4 + i] === c);
    if (isType && dv.getUint32(o + 8 + n, false) === crc32(png, o + 4, o + 8 + n))
      return png.slice(o + 8, o + 8 + n);
    o += 12 + n;
  }
  return null;
}

/** A lensinfo payload from a dropped file: a .dsl as is, a lens.png through its chunk. */
export function readLensFile(bytes: Uint8Array): LensInfo {
  const isPng = bytes.length > 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47;
  if (isPng) {
    const chunk = pngChunk(bytes);
    if (chunk && isLensinfo(chunk)) return decode(chunk);
    throw new Error("this picture carries no lensinfo chunk: open the lens.png file itself or its lensinfo.dsl");
  }
  if (MAGIC.every((m, i) => bytes[i] === m)) return decode(bytes);
  throw new Error("this is neither a lensinfo.dsl nor a lens.png");
}

/** `with_conversion`: the original calibration unchanged plus `params` of `model` as the converted
 *  lens. The views are copied bit for bit; Python re-encodes them to the same bits. */
export function withConversion(info: LensInfo, model: string, params: ArrayLike<number>,
  fitRmsPx: number, maxFovDeg: number | null, fitReachDeg: number): Uint8Array {
  const b = info.raw;
  const head = b.slice(0, info.originAt);
  head[4] = 2;
  const name = [...model].map((c) => c.charCodeAt(0));
  const block = new Uint8Array(1 + 1 + name.length + 1 + 4 * params.length + 6);
  const dv = new DataView(block.buffer);
  let o = 0;
  block[o++] = 1;
  block[o++] = name.length;
  name.forEach((c) => (block[o++] = c));
  block[o++] = params.length;
  for (let i = 0; i < params.length; i++, o += 4) dv.setFloat32(o, params[i], true);
  dv.setUint16(o, floatToHalf(fitRmsPx), true);
  dv.setUint16(o + 2, floatToHalf(maxFovDeg == null ? 0 : maxFovDeg), true);
  dv.setUint16(o + 4, floatToHalf(fitReachDeg), true);
  const views = b.subarray(info.viewsAt, b.length - 4);
  const out = new Uint8Array(head.length + block.length + views.length + 4);
  out.set(head, 0); out.set(block, head.length); out.set(views, head.length + block.length);
  new DataView(out.buffer).setUint32(out.length - 4, crc32(out, 0, out.length - 4), true);
  return out;
}
