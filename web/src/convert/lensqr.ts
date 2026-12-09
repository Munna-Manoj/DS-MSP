// The QR codes of a shareable lens.png, read from its pixels: what lets a screenshot, a resized
// or a re-encoded copy still open after its PNG chunk is gone. A port of the reading half of
// ds_msp/io/lens_png.py (_chunks text format, _assemble, _scan_patches, _scan_bands); the
// payload's own CRC32 decides, the pixels are never trusted without it.
import jsQR from "jsqr";
import { decode, isLensinfo, pngChunk, type LensInfo } from "./lensinfo.ts";

/** RGBA pixels, as a canvas's ImageData holds them. */
export interface Pixels { data: Uint8ClampedArray | Uint8Array; width: number; height: number }

const NQR = 8;   // data codes (lens_png.NQR)
const NPAR = 2;  // XOR parity codes (lens_png.NPAR)
const B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/** base32 text without '=' padding (and any ':' filler) -> bytes, or null (`lens_png._b32`). */
export function b32decode(s: string): Uint8Array | null {
  s = s.replace(/:+$/, "");
  if (s.length % 8 === 1 || s.length % 8 === 3 || s.length % 8 === 6) return null;
  const out: number[] = [];
  let bits = 0, acc = 0;
  for (const c of s) {
    const v = B32.indexOf(c);
    if (v < 0) return null;
    acc = (acc << 5) | v; bits += 5;
    if (bits >= 8) { bits -= 8; out.push((acc >> bits) & 0xff); }
  }
  return new Uint8Array(out);
}

type Part = { n: number; pad: number; chunk: Uint8Array };

/** One code's text "DSL" + index + n + pad (2 hex) + base32(chunk) -> its part (`_Parts.take`). */
export function parseCode(t: string): [number, Part] | null {
  if (!t.startsWith("DSL") || t.length <= 7 || !/\d/.test(t[3]) || !/\d/.test(t[4])) return null;
  const pad = parseInt(t.slice(5, 7), 16);
  const chunk = b32decode(t.slice(7));
  if (!/^[0-9A-Fa-f]{2}$/.test(t.slice(5, 7)) || chunk === null) return null;
  return [Number(t[3]), { n: Number(t[4]), pad, chunk }];
}

/** Parts by index -> payload, or null while parts are missing; one missing data part per parity
 *  group (even / odd) is rebuilt from the group's XOR (`lens_png._assemble`). */
export function assemble(parts: Map<number, Part>): Uint8Array | null {
  if (parts.size === 0) return null;
  const { n, pad } = parts.values().next().value as Part;
  const ch = new Map<number, Uint8Array>();
  parts.forEach((p, i) => ch.set(i, p.chunk));
  for (const g of [0, 1]) {
    const grp: number[] = [];
    for (let i = g; i < n; i += 2) grp.push(i);
    const miss = grp.filter((i) => !ch.has(i));
    if (miss.length === 1 && ch.has(n + g)) {
      const x = Uint8Array.from(ch.get(n + g)!);
      for (const i of grp) if (ch.has(i)) { const c = ch.get(i)!; for (let k = 0; k < x.length; k++) x[k] ^= c[k]; }
      ch.set(miss[0], x);
    }
  }
  for (let i = 0; i < n; i++) if (!ch.has(i)) return null;
  const len = [...Array(n).keys()].reduce((s, i) => s + ch.get(i)!.length, 0);
  const d = new Uint8Array(len);
  let o = 0;
  for (let i = 0; i < n; i++) { d.set(ch.get(i)!, o); o += ch.get(i)!.length; }
  return pad ? d.slice(0, d.length - pad) : d;
}

function grayOf(px: Pixels): Uint8Array {
  const { data, width, height } = px;
  const g = new Uint8Array(width * height);
  for (let i = 0, j = 0; i < g.length; i++, j += 4)  // BT.601, as cv2.cvtColor BGR2GRAY
    g[i] = Math.round(0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]);
  return g;
}

function resize(g: Uint8Array, w: number, h: number, s: number): [Uint8Array, number, number] {
  const W = Math.max(1, Math.round(w * s)), H = Math.max(1, Math.round(h * s));
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = Math.min(h - 1, Math.max(0, (y + 0.5) / s - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(w - 1, Math.max(0, (x + 0.5) / s - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      const a = g[y0 * w + x0] * (1 - tx) + g[y0 * w + x1] * tx;
      const b = g[y1 * w + x0] * (1 - tx) + g[y1 * w + x1] * tx;
      out[y * W + x] = Math.round(a * (1 - ty) + b * ty);
    }
  }
  return [out, W, H];
}

/** Bounding box and pixel count of each 4-connected bright (> 200) region. */
function brightRegions(g: Uint8Array, w: number, h: number): { x: number; y: number; bw: number; bh: number; area: number }[] {
  const label = new Int32Array(w * h).fill(-1);
  const stack = new Int32Array(w * h);
  const out = [];
  for (let s = 0; s < g.length; s++) {
    if (g[s] <= 200 || label[s] >= 0) continue;
    let top = 0, x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
    stack[top++] = s; label[s] = out.length;
    while (top) {
      const p = stack[--top], x = p % w, y = (p - x) / w;
      area++;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      const nb = [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1];
      for (const q of nb) if (q >= 0 && g[q] > 200 && label[q] < 0) { label[q] = out.length; stack[top++] = q; }
    }
    out.push({ x: x0, y: y0, bw: x1 - x0 + 1, bh: y1 - y0 + 1, area });
  }
  return out;
}

/** The code text inside a grey crop given a white margin, or "". */
function readCrop(g: Uint8Array, w: number, h: number, x: number, y: number, bw: number, bh: number, pad: number): string {
  x = Math.max(0, x); y = Math.max(0, y); bw = Math.min(bw, w - x); bh = Math.min(bh, h - y);
  const W = bw + 2 * pad, H = bh + 2 * pad;
  const rgba = new Uint8ClampedArray(W * H * 4).fill(255);
  for (let r = 0; r < bh; r++)
    for (let c = 0; c < bw; c++) {
      const v = g[(y + r) * w + x + c], o = ((r + pad) * W + c + pad) * 4;
      rgba[o] = rgba[o + 1] = rgba[o + 2] = v;
    }
  const code = jsQR(rgba, W, H, { inversionAttempts: "dontInvert" });
  return code ? code.data : "";
}

class Found {
  parts = new Map<number, Part>();
  take(t: string) { const p = parseCode(t); if (p) this.parts.set(p[0], p[1]); }
  done() { return assemble(this.parts) !== null; }
}

/** Every bright, roughly square patch (a code's white box) read on its own (`_scan_patches`). */
function scanPatches(g: Uint8Array, w: number, h: number, found: Found) {
  const side = Math.max(30, Math.floor(Math.min(h, w) / 60));
  const cand = brightRegions(g, w, h).filter(({ bw, bh, area }) =>
    bw >= side && bh >= side && Math.max(bw, bh) <= 2.5 * Math.min(bw, bh) && bw < 0.6 * w &&
    area / (bw * bh) > 0.3 && area / (bw * bh) < 0.9).sort((a, b) => b.area - a.area).slice(0, 24);
  for (const { x, y, bw, bh } of cand) {
    found.take(readCrop(g, w, h, x, y, bw, bh, Math.max(16, Math.floor(Math.max(bw, bh) / 5))));
    if (found.done()) return;
  }
}

/** Layout-aligned crops of the bands above and below the art (`_scan_bands`). */
function scanBands(g: Uint8Array, w: number, h: number, found: Found) {
  const ncol = (NQR + NPAR) / 2, band = Math.round(h * 0.14);
  for (const [y0, y1] of [[0, band], [h - band, h]])
    for (let c = 0; c < ncol; c++) {
      const x0 = Math.floor(c * w / ncol), x1 = Math.floor((c + 1) * w / ncol);
      for (const m of [0, Math.floor(0.03 * w)]) {
        const t = readCrop(g, w, h, x0 - m, y0 - m, x1 - x0 + 2 * m, y1 - y0 + 2 * m, 16);
        found.take(t);
        if (found.done()) return;
        if (t) break;
      }
    }
}

/** The lensinfo payload carried by the QR codes of a picture, or null when they cannot all be
 *  read (or rebuilt). Its CRC is checked by the caller's decode, as in `lens_png._from_qr`. */
export function qrPayload(px: Pixels): Uint8Array | null {
  const g0 = grayOf(px), w0 = px.width, h0 = px.height;
  const found = new Found();
  const base = 5.0 * 61 / (0.17 * w0);               // ~5 px per module (codes span ~17% of width)
  for (const s of [1.0, base, base * 1.3, base * 0.8, 2.0, 1.5, 0.5]) {
    if (s < 0.2 || Math.max(h0, w0) * s > 3200) continue;
    const [g, w, h] = s === 1.0 ? [g0, w0, h0] as const : resize(g0, w0, h0, s);
    scanPatches(g, w, h, found);
    if (found.done()) break;
    scanBands(g, w, h, found);
    if (found.done()) break;
  }
  return assemble(found.parts);
}

/** How a lens file was read: a lensinfo.dsl, a lens.png's chunk, or a picture's QR codes. */
export type ReadVia = "dsl" | "chunk" | "qr";

const isImage = (b: Uint8Array) =>
  (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) || (b[0] === 0xff && b[1] === 0xd8);

/** A dropped file's lens: a lensinfo.dsl as is, a lens.png through its chunk, and any other
 *  picture of a shareable lens.png (a screenshot, a resized or JPEG copy) through its QR codes
 *  (`lens_png.decode_png`: chunk -> QR codes -> error). `pixels` turns the file into RGBA. */
export async function readLens(bytes: Uint8Array, pixels: (b: Uint8Array) => Promise<Pixels>):
  Promise<{ info: LensInfo; via: ReadVia }> {
  if (isLensinfo(bytes)) return { info: decode(bytes), via: "dsl" };
  if (!isImage(bytes)) throw new Error("this is neither a lensinfo.dsl nor a picture of a lens.png");
  const chunk = pngChunk(bytes);
  if (chunk && isLensinfo(chunk)) return { info: decode(chunk), via: "chunk" };
  const payload = qrPayload(await pixels(bytes));
  if (payload && isLensinfo(payload)) return { info: decode(payload), via: "qr" };
  throw new Error("no lens found in this picture: it has no lens data and no readable QR codes. " +
    "Open the lens.png file itself, or a copy saved with QR codes (ds-msp convert --lensinfo lensinfo.dsl --png lens_share.png --qr).");
}
