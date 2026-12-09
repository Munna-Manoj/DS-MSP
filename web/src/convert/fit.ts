// Convert a lens to another camera model from its lensinfo alone, in the browser: a port of
// ds_msp/adapt/lensinfo.py (convert_from_lensinfo, _fit, _sweep) and of the lens-only seed it
// starts from, ds_msp/adapt/convert.py (convert, profile "calibration"). Same corners, same
// objective, same bounds and the same field-of-view rule; the solvers are Levenberg-Marquardt
// with a numeric Jacobian (the bundle adjustment through the Schur complement of the poses)
// instead of SciPy's trust-region reflective. The conversion is a generator, so a page can draw
// every iteration; run it to the end with `runConversion`.
import { boardPoints, toCamera, type LensInfo } from "./lensinfo.ts";
import { MODELS, modelOf, type LensModel, type ModelId } from "./models.ts";

export const DEFAULT_FOV_TOL_PX = 1.0;
export const FOV_STEP_DEG = 10.0;
export const MIN_FOV_DEG = 40.0;
export const SANE_FIT_FRACTION = 0.25;
export const BOUND_TOL_FRACTION = 1e-4;
/** Iteration cap of each bundle adjustment (SciPy's is 100 evaluations). */
export const MAX_ITER = 100;

// ------------------------------------------------------------------ small helpers
const clip = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

export function median(a: ArrayLike<number>): number { return percentile(a, 50); }
/** numpy.percentile with linear interpolation. */
export function percentile(a: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(a).sort();
  if (!s.length) return NaN;
  const pos = (q / 100) * (s.length - 1), i = Math.floor(pos), f = pos - i;
  return i + 1 < s.length ? s[i] + f * (s[i + 1] - s[i]) : s[i];
}

/** Python's round() on a float: half to even. */
function pyRound(x: number) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** Solve the symmetric positive (semi)definite system A x = b in place (Gaussian elimination
 *  with partial pivoting; n is at most a few tens here). */
function solve(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const M = A.slice(), x = b.slice();
  for (let k = 0; k < n; k++) {
    let p = k, best = Math.abs(M[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(M[i * n + k]); if (v > best) { best = v; p = i; } }
    if (best < 1e-300) continue;
    if (p !== k) {
      for (let j = 0; j < n; j++) { const t = M[k * n + j]; M[k * n + j] = M[p * n + j]; M[p * n + j] = t; }
      const t = x[k]; x[k] = x[p]; x[p] = t;
    }
    const d = M[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = M[i * n + k] / d;
      if (f === 0) continue;
      for (let j = k; j < n; j++) M[i * n + j] -= f * M[k * n + j];
      x[i] -= f * x[k];
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    let s = x[k];
    for (let j = k + 1; j < n; j++) s -= M[k * n + j] * x[j];
    const d = M[k * n + k];
    x[k] = Math.abs(d) > 1e-300 ? s / d : 0;
  }
  return x;
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ the rendered views
/** `_Views`: each stored view's detected corners drawn through the source lens, once. */
export interface Views {
  info: LensInfo;
  src: LensModel;
  srcParams: number[];
  n: number;
  X: Float64Array; // board point (3 per corner)
  U: Float64Array; // rendered pixel (2 per corner)
  w: Float64Array; // sqrt of the view weight
  view: Int32Array; // index into poses
  angle: Float64Array; // deg off the optical axis
  poses: number[][];
  reach: number;
}

export function renderViews(info: LensInfo): Views {
  const src = modelOf(info.model), sp = info.params;
  const Xb = boardPoints(info);
  const X: number[] = [], U: number[] = [], w: number[] = [], V: number[] = [], A: number[] = [];
  const poses: number[][] = [];
  const Pc = new Float64Array(3), uv = new Float64Array(2);
  info.poses.forEach((p, k) => {
    const rows: number[][] = [];
    info.masks[k].forEach((on, q) => {
      if (!on) return;
      toCamera(p, 0, Xb[3 * q], Xb[3 * q + 1], Xb[3 * q + 2], Pc);
      const ok = src.project(sp, Pc[0], Pc[1], Pc[2], uv);
      if (!(ok && Number.isFinite(uv[0]) && Number.isFinite(uv[1]))) return;
      const nrm = Math.hypot(Pc[0], Pc[1], Pc[2]);
      const ang = (Math.acos(clip(Pc[2] / nrm, -1, 1)) * 180) / Math.PI;
      rows.push([Xb[3 * q], Xb[3 * q + 1], Xb[3 * q + 2], uv[0], uv[1], ang]);
    });
    if (rows.length < 4) return;
    const vi = poses.length;
    poses.push(p.slice());
    for (const r of rows) {
      X.push(r[0], r[1], r[2]); U.push(r[3], r[4]); w.push(Math.sqrt(info.weights[k])); V.push(vi); A.push(r[5]);
    }
  });
  if (!poses.length) throw new Error("lensinfo has no usable views");
  const angle = Float64Array.from(A);
  return { info, src, srcParams: sp, n: w.length, X: Float64Array.from(X), U: Float64Array.from(U),
    w: Float64Array.from(w), view: Int32Array.from(V), angle, poses, reach: Math.max(...angle) };
}

// ------------------------------------------------------------------ generic small LM
interface SmallFit { x: number[]; cost: number }

/** Bounded Levenberg-Marquardt for a few parameters, optionally on a Cauchy loss of scale C
 *  (SciPy's rho(z) = ln(1 + z) per residual, minimised through its IRLS weights). */
function lmSmall(res: (x: number[]) => Float64Array, x0: number[], lb: number[], ub: number[],
  cauchy: number | null = null, maxIter = 200, onIter?: (x: number[]) => void): SmallFit {
  const n = x0.length;
  let x = x0.map((v, i) => clip(v, lb[i], ub[i]));
  const costOf = (r: Float64Array) => {
    let c = 0;
    if (cauchy == null) for (let i = 0; i < r.length; i++) c += r[i] * r[i];
    else for (let i = 0; i < r.length; i++) c += cauchy * cauchy * Math.log1p((r[i] * r[i]) / (cauchy * cauchy));
    return 0.5 * c;
  };
  let r = res(x), cost = costOf(r), lambda = 1e-3;
  for (let it = 0; it < maxIter; it++) {
    const m = r.length;
    const J = new Float64Array(m * n);
    for (let j = 0; j < n; j++) {
      const h = 1e-6 * Math.max(1, Math.abs(x[j]));
      const up = x[j] + h <= ub[j], dn = x[j] - h >= lb[j];
      const xp = x.slice(), xm = x.slice();
      if (up) xp[j] += h;
      if (dn) xm[j] -= h;
      const rp = up ? res(xp) : r, rm = dn ? res(xm) : r;
      const d = (up ? h : 0) + (dn ? h : 0);
      for (let i = 0; i < m; i++) {
        const v = (rp[i] - rm[i]) / d;
        J[i * n + j] = Number.isFinite(v) ? v : 0;
      }
    }
    const H = new Float64Array(n * n), g = new Float64Array(n);
    for (let i = 0; i < m; i++) {
      const wi = cauchy == null ? 1 : 1 / (1 + (r[i] * r[i]) / (cauchy * cauchy));
      for (let a = 0; a < n; a++) {
        const ja = J[i * n + a] * wi;
        if (ja === 0) continue;
        g[a] += ja * r[i];
        for (let b = a; b < n; b++) H[a * n + b] += ja * J[i * n + b];
      }
    }
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) H[a * n + b] = H[b * n + a];
    const active = x.map((v, j) => (v - lb[j] <= 1e-12 * Math.max(1, Math.abs(lb[j])) && g[j] > 0) ||
      (ub[j] - v <= 1e-12 * Math.max(1, Math.abs(ub[j])) && g[j] < 0));
    let accepted = false, done = false;
    while (!accepted) {
      const A = H.slice(), b = new Float64Array(n);
      for (let j = 0; j < n; j++) { A[j * n + j] += lambda * Math.max(H[j * n + j], 1e-12); b[j] = -g[j]; }
      for (let j = 0; j < n; j++) if (active[j]) {
        for (let k = 0; k < n; k++) { A[j * n + k] = 0; A[k * n + j] = 0; }
        A[j * n + j] = 1; b[j] = 0;
      }
      const d = solve(A, b, n);
      const xn = x.map((v, j) => clip(v + d[j], lb[j], ub[j]));
      const rn = res(xn), cn = costOf(rn);
      if (cn < cost) {
        let dx = 0, nx = 0;
        for (let j = 0; j < n; j++) { dx += (xn[j] - x[j]) ** 2; nx += x[j] ** 2; }
        done = cost - cn <= 1e-12 * cost || Math.sqrt(dx) <= 1e-12 * (Math.sqrt(nx) + 1e-12);
        x = xn; r = rn; cost = cn; lambda = Math.max(lambda / 10, 1e-15); accepted = true;
        onIter?.(x);
      } else {
        lambda *= 10;
        if (lambda > 1e12) { done = true; break; }
      }
    }
    if (done) break;
  }
  return { x, cost };
}

// ------------------------------------------------------------------ the lens-only seed
/** `sample_image_grid`: pixel centres of a grid of about n cells, aspect preserved. */
function sampleGrid(W: number, H: number, n = 500): Float64Array {
  const nx = Math.max(2, pyRound(Math.sqrt((n * W) / H))), ny = Math.max(2, pyRound(Math.sqrt((n * H) / W)));
  const cw = W / nx, ch = H / ny, out = new Float64Array(2 * nx * ny);
  let o = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { out[o++] = (i + 0.5) * cw; out[o++] = (j + 0.5) * ch; }
  return out;
}

/** `convert(source, target, width, height, max_fov_deg)` with profile "calibration" (domain
 *  "lens", region "disk", Cauchy loss with a 0.5 px floor): the target's starting point. */
export function lensSeed(src: LensModel, sp: number[], tgt: LensModel, W: number, H: number,
  maxFov: number | null, onSeed?: (p: number[], rms: number) => void): number[] {
  const grid = sampleGrid(W, H);
  const ray = new Float64Array(3);
  const R: number[] = [], P: number[] = [];
  const cx = sp[2], cy = sp[3];
  for (let i = 0; i < grid.length / 2; i++) {
    const u = grid[2 * i], v = grid[2 * i + 1];
    const ok = src.unproject(sp, u, v, ray);
    if (!(ok && Number.isFinite(ray[0]) && Number.isFinite(ray[1]) && Number.isFinite(ray[2]))) continue;
    if (tgt.perspective && !(ray[2] > 1e-6)) continue;
    if (maxFov != null) {
      const nr = Math.hypot(ray[0], ray[1], ray[2]);
      const inc = (Math.acos(clip(ray[2] / (nr > 0 ? nr : 1), -1, 1)) * 180) / Math.PI;
      if (!(inc <= maxFov / 2)) continue;
    }
    if (!(Math.hypot(u - cx, v - cy) <= Math.max(W, H) / 2)) continue;
    R.push(ray[0], ray[1], ray[2]); P.push(u, v);
  }
  const n = P.length / 2;
  if (n < tgt.paramNames.length)
    throw new Error(`Too few forward correspondences (${n}) to fit ${tgt.id}; increase n_samples or max_fov_deg.`);
  const rays = Float64Array.from(R), pix = Float64Array.from(P);
  const { lb, ub } = tgt;
  const base = tgt.seed({ fx: sp[0], fy: sp[1], cx: sp[2], cy: sp[3] }, rays, pix, n).map((v, i) => clip(v, lb[i], ub[i]));
  const uv = new Float64Array(2);
  const residual = (p: number[]) => {
    const r = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      tgt.project(p, rays[3 * i], rays[3 * i + 1], rays[3 * i + 2], uv);
      const a = uv[0] - pix[2 * i], b = uv[1] - pix[2 * i + 1];
      r[2 * i] = Number.isFinite(a) ? a : 1e6; r[2 * i + 1] = Number.isFinite(b) ? b : 1e6;
    }
    return r;
  };
  // the linear seed, a sweep of each bounded shape parameter over its range, 4 random restarts
  const seeds = [base.slice()];
  const shape = tgt.paramNames.map((nm, i) => (["fx", "fy", "cx", "cy"].includes(nm) ? -1 : i)).filter((i) => i >= 0);
  for (const i of shape) for (const f of [0.2, 0.5, 0.8]) {
    const p = base.slice(); p[i] = lb[i] + f * (ub[i] - lb[i]); seeds.push(p.map((v, j) => clip(v, lb[j], ub[j])));
  }
  const rnd = mulberry32(0);
  for (let k = 0; k < 4; k++) {
    const p = base.slice();
    for (const i of shape) {
      const s = base[i], w = Math.min(0.5 * (ub[i] - lb[i]), Math.max(Math.abs(s), 1));
      const lo = Math.max(lb[i], s - w), hi = Math.min(ub[i], s + w);
      p[i] = lo + rnd() * (hi - lo);
    }
    seeds.push(p.map((v, j) => clip(v, lb[j], ub[j])));
  }
  const rmsOf = (p: number[]) => {
    const r = residual(p);
    let ss = 0;
    for (let i = 0; i < r.length; i++) ss += r[i] * r[i];
    return Math.sqrt((2 * ss) / r.length);
  };
  onSeed?.(base, rmsOf(base));
  let best: SmallFit = { x: base, cost: Infinity };
  seeds.forEach((x0, k) => {
    const f = lmSmall(residual, x0, lb, ub, null, 200, k === 0 && onSeed ? (p) => onSeed(p, rmsOf(p)) : undefined);
    if (f.cost < best.cost) { best = f; if (k > 0) onSeed?.(best.x, rmsOf(best.x)); }
  });
  let x = best.x;
  for (let k = 0; k < 3; k++) {
    const r = residual(x), e = new Float64Array(n);
    for (let i = 0; i < n; i++) e[i] = Math.hypot(r[2 * i], r[2 * i + 1]);
    const med = median(e);
    const mad = 1.4826 * median(e.map((v) => Math.abs(v - med)));
    const scale = Math.max(Math.hypot(mad, 0.5), 1e-3);
    x = lmSmall(residual, x, lb, ub, scale).x;
    onSeed?.(x, rmsOf(x));
  }
  return x;
}

// ------------------------------------------------------------------ the bundle adjustment
export interface FitStats {
  n_views: number;
  n_corners: number;
  fit_rms_px: number;
  median_px: number;
  p95_px: number;
  max_px: number;
  /** The objective at the fit: half the sum of squared weighted residuals (SciPy's cost). */
  cost: number;
  fit_reach_deg: number;
  iterations: number;
  max_iter: number;
  hit_max_iter: boolean;
  at_bounds: AtBound[];
}
export interface AtBound { param: string; value: number; bound: number; side: "lower" | "upper"; lower: number; upper: number }

export interface Progress {
  stage: "seed" | "fit";
  /** Field of view being fitted (full angle, deg); null for every corner the target can image. */
  fov: number | null;
  iter: number;
  params: number[];
  /** Per-corner error (px) of the corners in `sel`, during the bundle adjustment. */
  errors?: Float64Array;
  sel?: Int32Array;
  rms?: number;
  /** The first iteration of a solve (a new bundle adjustment starts from its own seed). */
  restart?: boolean;
}

interface FitOut { params: number[]; stats: FitStats; sel: Int32Array; errors: Float64Array; poses: number[][] }

/** `_fov_keep` */
function fovKeep(D: Views, perspective: boolean, maxFov: number | null): Uint8Array {
  const keep = new Uint8Array(D.n);
  for (let i = 0; i < D.n; i++)
    keep[i] = (!perspective || D.angle[i] < 90) && (maxFov == null || D.angle[i] <= maxFov / 2) ? 1 : 0;
  return keep;
}

function atBounds(tgt: LensModel, p: number[]): AtBound[] {
  const out: AtBound[] = [];
  p.forEach((v, i) => {
    const lo = tgt.lb[i], hi = tgt.ub[i];
    const tol = Number.isFinite(hi - lo) ? BOUND_TOL_FRACTION * (hi - lo) : 0;
    for (const [side, b] of [["lower", lo], ["upper", hi]] as const) {
      if (Number.isFinite(b) && Math.abs(v - b) <= tol) {
        out.push({ param: tgt.paramNames[i], value: v, bound: b, side, lower: lo, upper: hi });
        break;
      }
    }
  });
  return out;
}

/** `_fit`: bundle-adjust the target to the kept corners, each kept view's pose free. */
function* fitTarget(D: Views, tgt: LensModel, keep: Uint8Array, maxFov: number | null): Generator<Progress, FitOut> {
  const W = D.info.width, H = D.info.height;
  const count = new Map<number, number>();
  for (let i = 0; i < D.n; i++) if (keep[i]) count.set(D.view[i], (count.get(D.view[i]) ?? 0) + 1);
  const used = [...count.keys()].filter((k) => (count.get(k) ?? 0) >= 4).sort((a, b) => a - b);
  if (!used.length) throw new Error("no view keeps 4 corners inside this field of view");
  const remap = new Map(used.map((k, i) => [k, i]));
  const selA: number[] = [];
  for (let i = 0; i < D.n; i++) if (keep[i] && remap.has(D.view[i])) selA.push(i);
  const sel = Int32Array.from(selA), N = sel.length, K = used.length;
  const vid = new Int32Array(N);
  sel.forEach((i, q) => (vid[q] = remap.get(D.view[i]) as number));

  // the lens-only seed, replayed afterwards: its starting point, each iteration of the solve
  // from the linear seed, every better start and the robust refinements
  const seedSteps: [number[], number][] = [];
  const t0 = lensSeed(D.src, D.srcParams, tgt, W, H, maxFov, (p, rms) => seedSteps.push([p.slice(), rms]));
  for (let k = 0; k < seedSteps.length; k++)
    yield { stage: "seed", fov: maxFov, iter: k + 1, params: seedSteps[k][0], rms: seedSteps[k][1], restart: k === 0 };
  const npi = t0.length, { lb, ub } = tgt;

  const Pc = new Float64Array(3), uv = new Float64Array(2);
  // residual of corner q for intrinsics a and the pose at c[o..o+6]
  const corner = (a: ArrayLike<number>, c: ArrayLike<number>, o: number, q: number, out: Float64Array, at: number) => {
    const i = sel[q];
    toCamera(c, o, D.X[3 * i], D.X[3 * i + 1], D.X[3 * i + 2], Pc);
    tgt.project(a, Pc[0], Pc[1], Pc[2], uv);
    const wq = D.w[i];
    const ru = (uv[0] - D.U[2 * i]) * wq, rv = (uv[1] - D.U[2 * i + 1]) * wq;
    out[at] = Number.isFinite(ru) ? ru : 1e3;
    out[at + 1] = Number.isFinite(rv) ? rv : 1e3;
  };
  const residuals = (a: ArrayLike<number>, c: ArrayLike<number>) => {
    const r = new Float64Array(2 * N);
    for (let q = 0; q < N; q++) corner(a, c, 6 * vid[q], q, r, 2 * q);
    return r;
  };
  const cost = (r: Float64Array) => { let s = 0; for (let i = 0; i < r.length; i++) s += r[i] * r[i]; return 0.5 * s; };
  const errorsOf = (r: Float64Array) => {
    const e = new Float64Array(N);
    for (let q = 0; q < N; q++) e[q] = Math.hypot(r[2 * q], r[2 * q + 1]) / D.w[sel[q]];
    return e;
  };

  function* lm(a0: number[], c0: Float64Array, bounded: boolean): Generator<Progress, { a: number[]; c: Float64Array; cost: number; iters: number; capped: boolean }> {
    let a = a0.slice(), c = c0.slice();
    if (bounded) a = a.map((v, j) => clip(v, lb[j], ub[j]));
    let r = residuals(a, c), F = cost(r), lambda = 1e-3, iters = 0, capped = true, first = true;
    const ri = new Float64Array(2), rp = new Float64Array(2), rm = new Float64Array(2);
    for (; iters < MAX_ITER; iters++) {
      const Haa = new Float64Array(npi * npi), ga = new Float64Array(npi);
      const Hac = new Float64Array(K * npi * 6), Hcc = new Float64Array(K * 36), gc = new Float64Array(K * 6);
      const Ja = new Float64Array(2 * npi), Jc = new Float64Array(12);
      const ap = a.slice(), cp = c.slice();
      for (let q = 0; q < N; q++) {
        const k = vid[q], o = 6 * k;
        ri[0] = r[2 * q]; ri[1] = r[2 * q + 1];
        const dead0 = ri[0] === 1e3, dead1 = ri[1] === 1e3;
        for (let j = 0; j < npi; j++) {
          const h = 1e-6 * Math.max(1, Math.abs(a[j]));
          ap[j] = a[j] + h; corner(ap, c, o, q, rp, 0);
          ap[j] = a[j] - h; corner(ap, c, o, q, rm, 0);
          ap[j] = a[j];
          const d0 = (rp[0] - rm[0]) / (2 * h), d1 = (rp[1] - rm[1]) / (2 * h);
          Ja[j] = dead0 || rp[0] === 1e3 || rm[0] === 1e3 ? 0 : d0;
          Ja[npi + j] = dead1 || rp[1] === 1e3 || rm[1] === 1e3 ? 0 : d1;
        }
        for (let m = 0; m < 6; m++) {
          const h = (m < 3 ? 1e-7 : 1e-7 * Math.max(1, Math.abs(c[o + m])));
          cp[o + m] = c[o + m] + h; corner(a, cp, o, q, rp, 0);
          cp[o + m] = c[o + m] - h; corner(a, cp, o, q, rm, 0);
          cp[o + m] = c[o + m];
          const d0 = (rp[0] - rm[0]) / (2 * h), d1 = (rp[1] - rm[1]) / (2 * h);
          Jc[m] = dead0 || rp[0] === 1e3 || rm[0] === 1e3 ? 0 : d0;
          Jc[6 + m] = dead1 || rp[1] === 1e3 || rm[1] === 1e3 ? 0 : d1;
        }
        for (let row = 0; row < 2; row++) {
          const ja = row * npi, jc = row * 6, res = ri[row];
          for (let x = 0; x < npi; x++) {
            const vx = Ja[ja + x];
            if (vx === 0) continue;
            ga[x] += vx * res;
            for (let y = x; y < npi; y++) Haa[x * npi + y] += vx * Ja[ja + y];
            for (let y = 0; y < 6; y++) Hac[(k * npi + x) * 6 + y] += vx * Jc[jc + y];
          }
          for (let x = 0; x < 6; x++) {
            const vx = Jc[jc + x];
            if (vx === 0) continue;
            gc[o + x] += vx * res;
            for (let y = x; y < 6; y++) Hcc[k * 36 + x * 6 + y] += vx * Jc[jc + y];
          }
        }
      }
      for (let x = 0; x < npi; x++) for (let y = 0; y < x; y++) Haa[x * npi + y] = Haa[y * npi + x];
      for (let k = 0; k < K; k++) for (let x = 0; x < 6; x++) for (let y = 0; y < x; y++) Hcc[k * 36 + x * 6 + y] = Hcc[k * 36 + y * 6 + x];
      const active = a.map((v, j) => bounded && ((v - lb[j] <= 1e-12 * Math.max(1, Math.abs(lb[j])) && ga[j] > 0) ||
        (ub[j] - v <= 1e-12 * Math.max(1, Math.abs(ub[j])) && ga[j] < 0)));
      let accepted = false, done = false;
      while (!accepted) {
        // Schur complement of the pose blocks
        const S = Haa.slice(), b = new Float64Array(npi);
        for (let j = 0; j < npi; j++) { S[j * npi + j] += lambda * Math.max(Haa[j * npi + j], 1e-12); b[j] = -ga[j]; }
        const Cinv: Float64Array[] = [];
        for (let k = 0; k < K; k++) {
          const C = Hcc.slice(k * 36, k * 36 + 36);
          for (let j = 0; j < 6; j++) C[j * 6 + j] += lambda * Math.max(C[j * 6 + j], 1e-12);
          const inv = new Float64Array(36);
          for (let j = 0; j < 6; j++) {
            const e = new Float64Array(6); e[j] = 1;
            const col = solve(C, e, 6);
            for (let i = 0; i < 6; i++) inv[i * 6 + j] = col[i];
          }
          Cinv.push(inv);
          // B = Hac_k Cinv (npi x 6)
          const B = new Float64Array(npi * 6);
          for (let x = 0; x < npi; x++) for (let y = 0; y < 6; y++) {
            let s = 0;
            for (let z = 0; z < 6; z++) s += Hac[(k * npi + x) * 6 + z] * inv[z * 6 + y];
            B[x * 6 + y] = s;
          }
          for (let x = 0; x < npi; x++) {
            for (let y = 0; y < npi; y++) {
              let s = 0;
              for (let z = 0; z < 6; z++) s += B[x * 6 + z] * Hac[(k * npi + y) * 6 + z];
              S[x * npi + y] -= s;
            }
            let s = 0;
            for (let z = 0; z < 6; z++) s += B[x * 6 + z] * gc[6 * k + z];
            b[x] += s;
          }
        }
        for (let j = 0; j < npi; j++) if (active[j]) {
          for (let i = 0; i < npi; i++) { S[j * npi + i] = 0; S[i * npi + j] = 0; }
          S[j * npi + j] = 1; b[j] = 0;
        }
        const da = solve(S, b, npi);
        const an = a.map((v, j) => (bounded ? clip(v + da[j], lb[j], ub[j]) : v + da[j]));
        const cn = c.slice();
        for (let k = 0; k < K; k++) {
          const rhs = new Float64Array(6);
          for (let y = 0; y < 6; y++) {
            let s = -gc[6 * k + y];
            for (let x = 0; x < npi; x++) s -= Hac[(k * npi + x) * 6 + y] * (an[x] - a[x]);
            rhs[y] = s;
          }
          for (let y = 0; y < 6; y++) {
            let s = 0;
            for (let z = 0; z < 6; z++) s += Cinv[k][y * 6 + z] * rhs[z];
            cn[6 * k + y] += s;
          }
        }
        const rn = residuals(an, cn), Fn = cost(rn);
        if (Fn < F) {
          let dx = 0, nx = 0;
          for (let j = 0; j < npi; j++) { dx += (an[j] - a[j]) ** 2; nx += a[j] ** 2; }
          for (let j = 0; j < cn.length; j++) { dx += (cn[j] - c[j]) ** 2; nx += c[j] ** 2; }
          done = F - Fn <= 1e-12 * F || Math.sqrt(dx) <= 1e-12 * (Math.sqrt(nx) + 1e-12);
          a = an; c = cn; r = rn; F = Fn; lambda = Math.max(lambda / 10, 1e-15); accepted = true;
          const e = errorsOf(r);
          let ss = 0;
          for (let q = 0; q < N; q++) ss += e[q] * e[q];
          yield { stage: "fit", fov: maxFov, iter: iters + 1, params: a.slice(), errors: e, sel, rms: Math.sqrt(ss / N), restart: first };
          first = false;
        } else {
          lambda *= 10;
          if (lambda > 1e12) { done = true; break; }
        }
      }
      if (done) { capped = false; iters++; break; }
    }
    return { a, c, cost: F, iters, capped };
  }

  const z0a = t0.map((v, j) => clip(v, lb[j], ub[j]));
  const z0c = new Float64Array(6 * K);
  used.forEach((k, i) => D.poses[k].forEach((v, m) => (z0c[6 * i + m] = v)));
  // unbounded first; if the model leaves its valid range, bounded from there and from the seed
  let s = yield* lm(z0a, z0c, false);
  let iters = s.iters;
  if (s.a.some((v, j) => v < lb[j] || v > ub[j])) {
    const z1 = s.a.map((v, j) => clip(v, lb[j] + 1e-9 * (ub[j] - lb[j]), ub[j] - 1e-9 * (ub[j] - lb[j])));
    const c1 = yield* lm(z1, s.c, true);
    const c2 = yield* lm(z0a, z0c, true);
    s = c1.cost <= c2.cost ? c1 : c2;
    iters += c1.iters + c2.iters;
  }
  const p = s.a.map((v, j) => clip(v, lb[j], ub[j]));
  const rFinal = residuals(p, s.c);
  const e = errorsOf(rFinal);
  let ss = 0, reach = 0, mx = 0;
  for (let q = 0; q < N; q++) { ss += e[q] * e[q]; reach = Math.max(reach, D.angle[sel[q]]); mx = Math.max(mx, e[q]); }
  const poses: number[][] = [];
  for (let k = 0; k < K; k++) poses.push(Array.from(s.c.subarray(6 * k, 6 * k + 6)));
  return {
    params: p, sel, errors: e, poses,
    stats: {
      n_views: K, n_corners: N, fit_rms_px: Math.sqrt(ss / N), median_px: median(e), p95_px: percentile(e, 95),
      max_px: mx, cost: cost(rFinal), fit_reach_deg: reach, iterations: iters, max_iter: MAX_ITER, hit_max_iter: s.capped,
      at_bounds: atBounds(tgt, p),
    },
  };
}

// ------------------------------------------------------------------ the conversion
export interface SweepRow { max_fov_deg: number | null; fit_rms_px: number; p95_px: number; n_corners: number; fit_reach_deg: number }

export interface Report extends FitStats {
  source: string;
  input_converted_to: string | null;
  target: ModelId;
  perspective: boolean;
  n_corners_total: number;
  n_left_out: number;
  n_beyond_90deg: number;
  reach_deg: number;
  max_fov_deg: number | null;
  fov_mode: "all" | "auto" | "given";
  fov_tol_px: number;
  converged: boolean;
  fov_sweep?: SweepRow[];
  warning: string | null;
  notes: string[];
  lensinfo_bytes: number;
}

export interface Conversion {
  target: ModelId;
  params: number[];
  report: Report;
  views: Views;
  /** The fitted corners (indices into `views`), their errors (px) and the fitted poses. */
  sel: Int32Array;
  errors: Float64Array;
  poses: number[][];
}

export interface ConvertOptions { maxFovDeg?: number | null; fovTolPx?: number }

/** `convert_from_lensinfo`, as a generator of progress that returns the conversion. */
export function* convertLens(info: LensInfo, target: ModelId, opts: ConvertOptions = {}): Generator<Progress, Conversion> {
  const tgt = MODELS[target];
  const tol = opts.fovTolPx ?? DEFAULT_FOV_TOL_PX;
  const D = renderViews(info);
  const persp = tgt.perspective;
  let mode: Report["fov_mode"];
  let maxFov: number | null = opts.maxFovDeg ?? null;
  let out: FitOut;
  let sweep: SweepRow[] | undefined;
  if (maxFov != null) {
    mode = "given";
    out = yield* fitTarget(D, tgt, fovKeep(D, persp, maxFov), maxFov);
  } else {
    mode = "all";
    out = yield* fitTarget(D, tgt, fovKeep(D, persp, null), null);
    if (persp && out.stats.fit_rms_px > tol) {
      // `_sweep`: narrowing fields of view, widest first, until one fits within tol
      const top = 2 * Math.min(D.reach, 89.999);
      const fovs: (number | null)[] = [null];
      let f = Math.floor(top / FOV_STEP_DEG) * FOV_STEP_DEG;
      if (f >= top) f -= FOV_STEP_DEG;
      for (; f >= MIN_FOV_DEG; f -= FOV_STEP_DEG) fovs.push(f);
      sweep = [];
      let best: [number | null, FitOut] | null = null, lowest: [number | null, FitOut] | null = null;
      for (const fov of fovs) {
        let o: FitOut;
        if (fov == null) o = out;
        else {
          try { o = yield* fitTarget(D, tgt, fovKeep(D, persp, fov), fov); } catch { continue; }
        }
        sweep.push({ max_fov_deg: fov, fit_rms_px: o.stats.fit_rms_px, p95_px: o.stats.p95_px,
          n_corners: o.stats.n_corners, fit_reach_deg: o.stats.fit_reach_deg });
        if (!lowest || o.stats.fit_rms_px < lowest[1].stats.fit_rms_px) lowest = [fov, o];
        if (o.stats.fit_rms_px <= tol) { best = [fov, o]; break; }
      }
      const pick = best ?? lowest;
      if (pick && pick[0] != null) { mode = "auto"; maxFov = pick[0]; out = pick[1]; }
    }
  }
  const diag = Math.hypot(info.width, info.height);
  let beyond = 0;
  if (persp) for (let i = 0; i < D.n; i++) if (D.angle[i] >= 90) beyond++;
  const st = out.stats;
  const report: Report = {
    source: info.model, input_converted_to: info.converted ? info.converted.model : null, target, perspective: persp,
    ...st, n_corners_total: D.n, n_left_out: D.n - st.n_corners, n_beyond_90deg: beyond, reach_deg: D.reach,
    max_fov_deg: maxFov, fov_mode: mode, fov_tol_px: tol,
    converged: Number.isFinite(st.fit_rms_px) && st.fit_rms_px < SANE_FIT_FRACTION * diag,
    warning: null, notes: [], lensinfo_bytes: info.nBytes,
  };
  if (sweep) report.fov_sweep = sweep;
  report.warning = warningOf(report, diag);
  report.notes = notesOf(report);
  return { target, params: out.params, report, views: D, sel: out.sel, errors: out.errors, poses: out.poses };
}

/** Run a conversion to the end. */
export function runConversion(info: LensInfo, target: ModelId, opts: ConvertOptions = {}): Conversion {
  const g = convertLens(info, target, opts);
  for (;;) { const s = g.next(); if (s.done) return s.value; }
}

const g3 = (v: number) => String(Number(v.toPrecision(3)));
const gfmt = (v: number) => String(Number(v.toPrecision(6)));

function warningOf(r: Report, diag: number): string | null {
  if (!r.converged)
    return `${r.target} did not fit this lens: ${g3(r.fit_rms_px)} px RMS is more than ${SANE_FIT_FRACTION * 100}% of the ` +
      `${diag.toFixed(0)} px image diagonal. Fit a narrower field of view (max_fov_deg).`;
  if (r.n_left_out === 0) return null;
  const parts: string[] = [];
  if (r.n_beyond_90deg) parts.push(`${r.n_beyond_90deg} lie 90 deg or more off the optical axis, where a pinhole model has no image`);
  const rest = r.n_left_out - r.n_beyond_90deg;
  if (rest && r.max_fov_deg != null) {
    const why = r.fov_mode === "auto" ? `to keep the fit within ${gfmt(r.fov_tol_px)} px` : "as asked";
    parts.push(`${rest} lie outside the ${gfmt(r.max_fov_deg)} deg field of view it was fitted over, ${why}`);
  }
  return `${r.target} is fitted only up to ${r.fit_reach_deg.toFixed(1)} deg off axis; this lens has data up to ` +
    `${r.reach_deg.toFixed(1)} deg. Of ${r.n_corners_total} corners, ${parts.join("; ")}. Do not use the model beyond that field of view.`;
}

function notesOf(r: Report): string[] {
  const notes = r.at_bounds.map((b) => `${b.param}=${b.value.toFixed(4)} is at the edge of ${r.target}'s valid range ` +
    `[${Number(b.lower.toPrecision(4))}, ${Number(b.upper.toPrecision(4))}]: this is the best ${r.target} fit within it`);
  if (r.hit_max_iter) notes.push(`The fit stopped at its cap of ${r.max_iter} iterations before it converged`);
  return notes;
}

/** Pixels of the ring of rays `thetaDeg` off the optical axis, through a model (NaN where the
 *  model has no image, so a drawing can break the line there). */
export function ring(model: LensModel, params: ArrayLike<number>, thetaDeg: number, n = 120): Float64Array {
  const out = new Float64Array(2 * (n + 1)), uv = new Float64Array(2);
  const t = (thetaDeg * Math.PI) / 180, st = Math.sin(t), ct = Math.cos(t);
  for (let i = 0; i <= n; i++) {
    const ph = (2 * Math.PI * i) / n;
    const ok = model.project(params, st * Math.cos(ph), st * Math.sin(ph), ct, uv);
    out[2 * i] = ok ? uv[0] : NaN; out[2 * i + 1] = ok ? uv[1] : NaN;
  }
  return out;
}

// ------------------------------------------------------------------ lens-only conversion
/** What `ds_msp.convert(model, Target, width=, height=)` reports, plus the 95th percentile. */
export interface ModelReport {
  source: ModelId;
  target: ModelId;
  width: number;
  height: number;
  rms_px: number;
  median_px: number;
  p95_px: number;
  max_px: number;
  n_sampled: number;
  n_forward: number;
  n_target_valid: number;
  fov_covered_deg: number;
  converged: boolean;
}

export interface ModelConversion {
  params: number[];
  report: ModelReport;
  /** The evaluated pixels (2 per point) and their errors (px), NaN where the target has no image. */
  pixels: Float64Array;
  errors: Float64Array;
}

/** `ds_msp.adapt.convert(source, target, width=W, height=H)` with its defaults (profile
 *  "calibration", no field-of-view limit, 4 random restarts): the lens-only seed above, then
 *  `reprojection_report` over a 2000-point pixel grid (domain "lens", region "disk"). */
export function convertModel(source: ModelId, sp: number[], target: ModelId, W: number, H: number): ModelConversion {
  const src = MODELS[source], tgt = MODELS[target];
  if (sp.length !== src.paramNames.length || !sp.every(Number.isFinite))
    throw new Error(`${source} needs ${src.paramNames.length} numbers: ${src.paramNames.join(", ")}`);
  if (!(W > 0 && H > 0)) throw new Error("the image size must be positive");
  const params = lensSeed(src, sp, tgt, W, H, null);
  // reprojection_report(source, target, W, H, domain="lens", region="disk")
  const grid = sampleGrid(W, H, 2000), n = grid.length / 2;
  const ray = new Float64Array(3), uv = new Float64Array(2);
  const errors = new Float64Array(n).fill(NaN), kept: number[] = [];
  let nKeep = 0, maxAng = -Infinity;
  for (let i = 0; i < n; i++) {
    const u = grid[2 * i], v = grid[2 * i + 1];
    const ok = src.unproject(sp, u, v, ray);
    if (!(ok && Number.isFinite(ray[0]) && Number.isFinite(ray[1]) && Number.isFinite(ray[2]))) continue;
    if (!(Math.hypot(u - sp[2], v - sp[3]) <= Math.max(W, H) / 2)) continue;
    nKeep++;
    const nr = Math.hypot(ray[0], ray[1], ray[2]);
    maxAng = Math.max(maxAng, (Math.acos(clip(ray[2] / (nr > 0 ? nr : 1), -1, 1)) * 180) / Math.PI);
    if (!tgt.project(params, ray[0], ray[1], ray[2], uv)) continue;
    errors[i] = Math.hypot(uv[0] - u, uv[1] - v);
    kept.push(errors[i]);
  }
  let ss = 0, mx = -Infinity;
  for (const e of kept) { ss += e * e; mx = Math.max(mx, e); }
  const rms = kept.length ? Math.sqrt(ss / kept.length) : NaN;
  return {
    params,
    pixels: grid,
    errors,
    report: {
      source, target, width: W, height: H, rms_px: rms, median_px: kept.length ? median(kept) : NaN,
      p95_px: kept.length ? percentile(kept, 95) : NaN, max_px: kept.length ? mx : NaN, n_sampled: n,
      n_forward: nKeep, n_target_valid: kept.length, fov_covered_deg: nKeep ? 2 * maxAng : NaN,
      converged: Number.isFinite(rms) && rms < SANE_FIT_FRACTION * Math.hypot(W, H),
    },
  };
}
