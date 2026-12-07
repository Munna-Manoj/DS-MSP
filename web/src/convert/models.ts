// The five camera models as the lens converter needs them: project and unproject with the
// validity rules, the out-of-domain conventions, the optimizer bounds and the linear seed of
// ds_msp/models/*.py and *_math.py, line for line. The Learn demo's ports (lib/cameras.ts) draw
// the models; this file reproduces the Python numerics a conversion depends on (for example
// Kannala-Brandt's one-to-one limit theta_max, EUCM's half-space test and the pixel an invalid
// point gets), so a fit in the browser lands where `ds-msp convert` lands.

export type ModelId = "ds" | "ucm" | "eucm" | "kb" | "radtan";

export interface LensModel {
  id: ModelId;
  paramNames: string[];
  lb: number[];
  ub: number[];
  /** Divides by depth: no image at or beyond 90 deg off axis (RadTan). */
  perspective: boolean;
  /** Pixel of camera-frame point (x, y, z) into out[0..1]; returns validity. */
  project(p: ArrayLike<number>, x: number, y: number, z: number, out: Float64Array): boolean;
  /** Unit bearing of pixel (u, v) into out[0..2] (zeroed when invalid); returns validity. */
  unproject(p: ArrayLike<number>, u: number, v: number, out: Float64Array): boolean;
  /** `initialize_from_correspondences`: intrinsics from the source K, distortion seeded linearly. */
  seed(K: { fx: number; fy: number; cx: number; cy: number }, rays: Float64Array, pixels: Float64Array, n: number): number[];
}

const halfSpace = (alpha: number) => (alpha > 0.5 ? (1 - alpha) / alpha : alpha / (1 - alpha));

function normInto(out: Float64Array, x: number, y: number, z: number) {
  const n = Math.max(Math.sqrt(x * x + y * y + z * z), 1e-10);
  out[0] = x / n; out[1] = y / n; out[2] = z / n;
}

/** Linear least-squares alpha of the UCM closed form (DS with xi = 0, EUCM with beta = 1). */
function alphaSeed(fx: number, fy: number, cx: number, cy: number, rays: Float64Array, pixels: Float64Array, n: number) {
  let AA = 0, Ab = 0;
  for (let i = 0; i < n; i++) {
    const x = rays[3 * i], y = rays[3 * i + 1], z = rays[3 * i + 2];
    const mx = (pixels[2 * i] - cx) / fx, my = (pixels[2 * i + 1] - cy) / fy;
    const a1 = mx * (1 - z), a2 = my * (1 - z);
    AA += a1 * a1 + a2 * a2;
    Ab += a1 * (x - mx * z) + a2 * (y - my * z);
  }
  return AA > 1e-12 ? Math.min(Math.max(Ab / AA, 1e-6), 1 - 1e-6) : 0.5;
}

// ---------------------------------------------------------------- Double Sphere (ds_math.py)
const DS: LensModel = {
  id: "ds",
  paramNames: ["fx", "fy", "cx", "cy", "xi", "alpha"],
  lb: [1, 1, -1e5, -1e5, -1, 1e-6],
  ub: [1e5, 1e5, 1e5, 1e5, 1, 1 - 1e-6],
  perspective: false,
  project(p, x, y, z, out) {
    const [fx, fy, cx, cy, xi, alpha] = [p[0], p[1], p[2], p[3], p[4], p[5]];
    const d1 = Math.sqrt(x * x + y * y + z * z);
    const z1 = z + xi * d1;
    const d2 = Math.sqrt(x * x + y * y + z1 * z1);
    let den = alpha * d2 + (1 - alpha) * z1;
    const w1 = alpha > 0.5 ? (1 - alpha) / alpha : alpha / (1 - alpha);
    const w2 = (w1 + xi) / Math.sqrt(Math.max(2 * w1 * xi + xi * xi + 1, 1e-12));
    const valid = z > -w2 * d1 && den > 1e-8;
    den = Math.max(den, 1e-8);
    out[0] = (fx * x) / den + cx;
    out[1] = (fy * y) / den + cy;
    return valid;
  },
  unproject(p, u, v, out) {
    const [fx, fy, cx, cy, xi, alpha] = [p[0], p[1], p[2], p[3], p[4], p[5]];
    const mx = (u - cx) / fx, my = (v - cy) / fy;
    const r2 = mx * mx + my * my;
    let s = 1 - (2 * alpha - 1) * r2;
    const validS = s >= 0;
    s = Math.max(s, 0);
    const den = alpha * Math.sqrt(s) + (1 - alpha);
    const validDen = den > 1e-9;
    const mz = (1 - alpha * alpha * r2) / Math.max(den, 1e-9);
    const arg = mz * mz + (1 - xi * xi) * r2;
    const valid = validS && validDen && arg >= 0;
    const k = (mz * xi + Math.sqrt(Math.max(arg, 0))) / Math.max(mz * mz + r2, 1e-10);
    normInto(out, k * mx, k * my, k * mz - xi);
    if (!valid) out.fill(0);
    return valid;
  },
  seed(K, rays, pixels, n) {
    return [K.fx, K.fy, K.cx, K.cy, 0, alphaSeed(K.fx, K.fy, K.cx, K.cy, rays, pixels, n)];
  },
};

// ---------------------------------------------------------------- UCM (ucm_math.py)
const UCM: LensModel = {
  id: "ucm",
  paramNames: ["fx", "fy", "cx", "cy", "alpha"],
  lb: [1, 1, -1e5, -1e5, 1e-6],
  ub: [1e5, 1e5, 1e5, 1e5, 1 - 1e-6],
  perspective: false,
  project(p, x, y, z, out) {
    const [fx, fy, cx, cy, alpha] = [p[0], p[1], p[2], p[3], p[4]];
    const d = Math.sqrt(x * x + y * y + z * z);
    let den = alpha * d + (1 - alpha) * z;
    const valid = z > -halfSpace(alpha) * d && den > 1e-8;
    den = Math.max(den, 1e-8);
    out[0] = (fx * x) / den + cx;
    out[1] = (fy * y) / den + cy;
    return valid;
  },
  unproject(p, u, v, out) {
    const [fx, fy, cx, cy, alpha] = [p[0], p[1], p[2], p[3], p[4]];
    const mx = (u - cx) / fx, my = (v - cy) / fy;
    const r2 = mx * mx + my * my;
    let s = 1 - (2 * alpha - 1) * r2;
    let valid = s >= 0;
    s = Math.max(s, 0);
    const den = alpha * Math.sqrt(s) + (1 - alpha);
    valid = valid && den > 1e-9;
    const mz = (1 - alpha * alpha * r2) / Math.max(den, 1e-9);
    normInto(out, mx, my, mz);
    if (!valid) out.fill(0);
    return valid;
  },
  seed(K, rays, pixels, n) {
    return [K.fx, K.fy, K.cx, K.cy, alphaSeed(K.fx, K.fy, K.cx, K.cy, rays, pixels, n)];
  },
};

// ---------------------------------------------------------------- EUCM (eucm_math.py)
const EUCM: LensModel = {
  id: "eucm",
  paramNames: ["fx", "fy", "cx", "cy", "alpha", "beta"],
  lb: [1, 1, -1e5, -1e5, 1e-6, 1e-3],
  ub: [1e5, 1e5, 1e5, 1e5, 1 - 1e-6, 10],
  perspective: false,
  project(p, x, y, z, out) {
    const [fx, fy, cx, cy, alpha, beta] = [p[0], p[1], p[2], p[3], p[4], p[5]];
    const d = Math.sqrt(beta * (x * x + y * y) + z * z);
    let den = alpha * d + (1 - alpha) * z;
    const valid = z > -halfSpace(alpha) * d && den > 1e-8;
    if (!valid) den = 1;
    out[0] = (fx * x) / den + cx;
    out[1] = (fy * y) / den + cy;
    return valid;
  },
  unproject(p, u, v, out) {
    const [fx, fy, cx, cy, alpha, beta] = [p[0], p[1], p[2], p[3], p[4], p[5]];
    const mx = (u - cx) / fx, my = (v - cy) / fy;
    const r2 = mx * mx + my * my;
    let s = 1 - (2 * alpha - 1) * beta * r2;
    let valid = s >= 0;
    s = Math.max(s, 0);
    const den = alpha * Math.sqrt(s) + (1 - alpha);
    valid = valid && den > 1e-9;
    const mz = (1 - beta * alpha * alpha * r2) / Math.max(den, 1e-9);
    normInto(out, mx, my, mz);
    if (!valid) out.fill(0);
    return valid;
  },
  seed(K, rays, pixels, n) {
    return [K.fx, K.fy, K.cx, K.cy, alphaSeed(K.fx, K.fy, K.cx, K.cy, rays, pixels, n), 1];
  },
};

// ---------------------------------------------------------------- Kannala-Brandt (kb_math.py)
const thetaD = (t: number, k1: number, k2: number, k3: number, k4: number) => {
  const t2 = t * t;
  return t * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
};
const dThetaD = (t: number, k1: number, k2: number, k3: number, k4: number) => {
  const t2 = t * t;
  return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)));
};

const tmaxCache = new Map<string, number>();
/** `_theta_max`: the first positive zero of d(theta_d)/d(theta), capped at pi. Only zeros with
 *  theta < pi change the result, so the quartic in s = theta^2 is searched on (0, pi^2]. */
export function kbThetaMax(k1: number, k2: number, k3: number, k4: number): number {
  const key = `${k1},${k2},${k3},${k4}`;
  const hit = tmaxCache.get(key);
  if (hit !== undefined) return hit;
  const f = (s: number) => 1 + s * (3 * k1 + s * (5 * k2 + s * (7 * k3 + s * 9 * k4)));
  const S = Math.PI * Math.PI, steps = 4000;
  let res = Math.PI, prev = f(0);
  for (let i = 1; i <= steps; i++) {
    const s = (S * i) / steps, cur = f(s);
    if (cur <= 0 && prev > 0) {
      let lo = (S * (i - 1)) / steps, hi = s;
      for (let j = 0; j < 100; j++) { const m = 0.5 * (lo + hi); if (f(m) > 0) lo = m; else hi = m; }
      res = Math.min(Math.PI, Math.sqrt(0.5 * (lo + hi)));
      break;
    }
    prev = cur;
  }
  if (tmaxCache.size > 4096) tmaxCache.clear();
  tmaxCache.set(key, res);
  return res;
}

const KB: LensModel = {
  id: "kb",
  paramNames: ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"],
  lb: [1, 1, -1e5, -1e5, -1, -1, -1, -1],
  ub: [1e5, 1e5, 1e5, 1e5, 1, 1, 1, 1],
  perspective: false,
  project(p, x, y, z, out) {
    const [fx, fy, cx, cy, k1, k2, k3, k4] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]];
    const r = Math.sqrt(x * x + y * y);
    const theta = Math.atan2(r, z);
    const td = thetaD(theta, k1, k2, k3, k4);
    const ax = r <= 1e-9 * z;
    const scale = ax ? 1 / z : td / (r === 0 ? 1 : r);
    out[0] = fx * scale * x + cx;
    out[1] = fy * scale * y + cy;
    return theta < kbThetaMax(k1, k2, k3, k4) && (r > 0 || z > 0) && Number.isFinite(out[0]) && Number.isFinite(out[1]);
  },
  unproject(p, u, v, out) {
    const [fx, fy, cx, cy, k1, k2, k3, k4] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]];
    const mx = (u - cx) / fx, my = (v - cy) / fy;
    const ru = Math.sqrt(mx * mx + my * my);
    const rusafe = Math.max(ru, 1e-12);
    const tmax = kbThetaMax(k1, k2, k3, k4);
    let lo = 0, hi = tmax, theta = Math.min(Math.max(ru, 0), tmax);
    for (let it = 0; it < 60; it++) {
      const f = thetaD(theta, k1, k2, k3, k4) - ru;
      if (Math.abs(f) < 1e-14) break;
      if (f < 0) lo = theta;
      if (f > 0) hi = theta;
      const fp = dThetaD(theta, k1, k2, k3, k4);
      const step = theta - f / (fp > 0 ? fp : 1);
      theta = fp > 0 && step > lo && step < hi ? step : 0.5 * (lo + hi);
    }
    const valid = Math.abs(thetaD(theta, k1, k2, k3, k4) - ru) < 1e-6 && theta < tmax;
    const st = Math.sin(theta);
    out[0] = (st * mx) / rusafe; out[1] = (st * my) / rusafe; out[2] = Math.cos(theta);
    if (ru < 1e-9) { out[0] = 0; out[1] = 0; out[2] = 1; }
    if (!valid) out.fill(0);
    return valid;
  },
  seed(K, rays, pixels, n) {
    // ru - theta = k1 th^3 + k2 th^5 + k3 th^7 + k4 th^9, solved by least squares (QR).
    const A: number[][] = [], b: number[] = [];
    for (let i = 0; i < n; i++) {
      const x = rays[3 * i], y = rays[3 * i + 1], z = rays[3 * i + 2];
      const th = Math.atan2(Math.sqrt(x * x + y * y), z);
      const mx = (pixels[2 * i] - K.cx) / K.fx, my = (pixels[2 * i + 1] - K.cy) / K.fy;
      A.push([th ** 3, th ** 5, th ** 7, th ** 9]);
      b.push(Math.sqrt(mx * mx + my * my) - th);
    }
    return [K.fx, K.fy, K.cx, K.cy, ...lstsq(A, b)];
  },
};

// ---------------------------------------------------------------- RadTan (radtan_math.py)
const RADTAN: LensModel = {
  id: "radtan",
  paramNames: ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"],
  lb: [1, 1, -1e5, -1e5, -2, -2, -1, -1, -2],
  ub: [1e5, 1e5, 1e5, 1e5, 2, 2, 1, 1, 2],
  perspective: true,
  project(p, x, y, z, out) {
    const [fx, fy, cx, cy, k1, k2, p1, p2, k3] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]];
    const valid = z > 1e-9;
    if (!valid) { out[0] = 0; out[1] = 0; return false; }
    const a = x / z, b = y / z;
    const r2 = a * a + b * b;
    const radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const xp = a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a);
    const yp = b * radial + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b;
    out[0] = fx * xp + cx;
    out[1] = fy * yp + cy;
    return true;
  },
  unproject(p, u, v, out) {
    const [fx, fy, cx, cy, k1, k2, p1, p2, k3] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]];
    const a0 = (u - cx) / fx, b0 = (v - cy) / fy;
    let a = a0, b = b0;
    for (let i = 0; i < 20; i++) {
      const r2 = a * a + b * b;
      let radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
      radial = radial > 1e-12 ? radial : NaN;
      const dx = 2 * p1 * a * b + p2 * (r2 + 2 * a * a);
      const dy = p1 * (r2 + 2 * b * b) + 2 * p2 * a * b;
      a = (a0 - dx) / radial;
      b = (b0 - dy) / radial;
    }
    const r2 = a * a + b * b;
    const radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const xp = a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a);
    const yp = b * radial + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b;
    const valid = Math.abs(xp - a0) < 1e-6 && Math.abs(yp - b0) < 1e-6 && radial > 0;
    if (!valid) { out.fill(0); return false; }
    normInto(out, a, b, 1);
    return true;
  },
  seed(K) {
    return [K.fx, K.fy, K.cx, K.cy, 0, 0, 0, 0, 0];
  },
};

export const MODELS: Record<ModelId, LensModel> = { ds: DS, ucm: UCM, eucm: EUCM, kb: KB, radtan: RADTAN };

const ALIAS: Record<string, ModelId> = {
  double_sphere: "ds", doublesphere: "ds", kannala: "kb", kannala_brandt: "kb", fisheye: "kb",
  brown: "radtan", perspective: "radtan", opencv: "radtan", "0": "radtan", "1": "kb",
};

/** `registry.model_class` by name, aliases included. */
export function modelOf(name: string): LensModel {
  const s = name.trim().toLowerCase();
  const id = (s in MODELS ? s : ALIAS[s]) as ModelId | undefined;
  if (!id) throw new Error(`unknown camera model ${JSON.stringify(name)}; known: ds, eucm, kb, radtan, ucm`);
  return MODELS[id];
}

/** Least squares min |A x - b| by Householder QR (the columns are well scaled here). */
export function lstsq(A: number[][], b: number[]): number[] {
  const m = A.length, n = A[0]?.length ?? 0;
  const R = A.map((r) => r.slice());
  const y = b.slice();
  for (let k = 0; k < n; k++) {
    let nrm = 0;
    for (let i = k; i < m; i++) nrm += R[i][k] * R[i][k];
    nrm = Math.sqrt(nrm);
    if (nrm === 0) continue;
    const alpha = R[k][k] > 0 ? -nrm : nrm;
    const v = new Array(m).fill(0);
    for (let i = k; i < m; i++) v[i] = R[i][k];
    v[k] -= alpha;
    let vv = 0;
    for (let i = k; i < m; i++) vv += v[i] * v[i];
    if (vv === 0) continue;
    for (let j = k; j < n; j++) {
      let s = 0;
      for (let i = k; i < m; i++) s += v[i] * R[i][j];
      s = (2 * s) / vv;
      for (let i = k; i < m; i++) R[i][j] -= s * v[i];
    }
    let s = 0;
    for (let i = k; i < m; i++) s += v[i] * y[i];
    s = (2 * s) / vv;
    for (let i = k; i < m; i++) y[i] -= s * v[i];
  }
  const x = new Array(n).fill(0);
  for (let k = n - 1; k >= 0; k--) {
    let s = y[k];
    for (let j = k + 1; j < n; j++) s -= R[k][j] * x[j];
    x[k] = Math.abs(R[k][k]) > 1e-300 ? s / R[k][k] : 0;
  }
  return x;
}
