// What the camera-models page reads off a lens: its image size, where the picked 3D point lands,
// how much of the world the image covers, and where an overlay label can go without covering
// another. Pure functions of a model's project/unproject, so they run in Node as well.
import type { CameraModel, Params, Projection, Vec3 } from "./cameras.ts";
import { flipY } from "./raymap.ts";

/** The sensor size in pixels: the lens's own size, or twice the principal point for parameter
 *  sets that do not carry one. */
export function imageSize(p: Params): { W: number; H: number } {
  return { W: p.width ?? p.cx * 2, H: p.height ?? p.cy * 2 };
}

export interface PickedPixel extends Projection {
  /** The point projects and lands inside the W x H image. */
  inImage: boolean;
}

/** The pixel of a point of the y-up 3D scene. The models work in the camera frame (y down), so
 *  every view of the picked point (3D label, image crosshair, readout) goes through here. */
export function pickedPixel(model: CameraModel, p: Params, world: Vec3): PickedPixel {
  const pr = model.project(flipY(world), p);
  const { W, H } = imageSize(p);
  const inImage = pr.valid && Number.isFinite(pr.u) && Number.isFinite(pr.v)
    && pr.u >= 0 && pr.u <= W && pr.v >= 0 && pr.v <= H;
  return { ...pr, inImage };
}

const STEP = Math.PI / 1800;

/** The largest angle off the optical axis (rad) the model maps to the image one to one: the
 *  projection is valid and the image radius still grows. Past it the model's formula is either
 *  undefined or folds rays back over pixels already used. */
export function lensLimit(model: CameraModel, p: Params): number {
  let last = 0;
  let rPrev = 0;
  for (let t = STEP; t <= Math.PI + 1e-12; t += STEP) {
    const pr = model.project([Math.sin(t), 0, Math.cos(t)], p);
    const r = pr.u - p.cx;
    if (!pr.valid || !Number.isFinite(r) || r <= rPrev) break;
    last = t;
    rPrev = r;
  }
  return last;
}

/** The angle off axis (rad) of the ray seen at pixel (u, v), or null where the model images no
 *  ray (outside the lens's image circle, or where projecting back does not return the pixel). */
export function angleAt(model: CameraModel, p: Params, u: number, v: number): number | null {
  const un = model.unproject(u, v, p);
  if (!un.valid || un.ray.some((x) => !Number.isFinite(x))) return null;
  const back = model.project(un.ray, p);
  if (!back.valid || !(Math.hypot(back.u - u, back.v - v) < 0.5)) return null;
  const [x, y, z] = un.ray;
  return Math.atan2(Math.hypot(x, y), z);
}

/** Where the 3D view starts. */
export const VIEW_FROM: Vec3 = [3.6, 2.2, 4.4];
/** Where the ball starts, in the y-up scene: up and to the left, so the ray from the camera
 *  centre to it crosses the view 60 deg off the line of sight. From the old start [1.3, 0.5, 1.6]
 *  the ray pointed 8 deg off it, and the camera centre, the bearing and the ball sat on one spot
 *  with their labels stacked. */
export const BALL_START: Vec3 = [-0.6, 0.4, 1.3];

export interface FieldOfView {
  /** Degrees covered from the left edge to the right edge, through the principal point. */
  acrossDeg: number;
  /** Degrees covered from one corner to the opposite corner, through the principal point. */
  diagonalDeg: number;
  /** The lens's image circle ends inside the frame: some edge or corner pixel sees no ray. */
  acrossInCircle: boolean;
  diagonalInCircle: boolean;
  /** Twice lensLimit, in degrees: the widest cone the model maps one to one. */
  limitDeg: number;
}

const deg = (r: number) => (r * 180) / Math.PI;

export function fieldOfView(model: CameraModel, p: Params): FieldOfView {
  const { W, H } = imageSize(p);
  const lim = lensLimit(model, p);
  const side = (u: number, v: number) => {
    const a = angleAt(model, p, u, v);
    return a === null || a > lim ? { a: lim, cut: true } : { a, cut: false };
  };
  const l = side(0, p.cy), r = side(W, p.cy);
  const c1 = side(0, 0), c2 = side(W, H);
  return {
    acrossDeg: deg(l.a + r.a),
    diagonalDeg: deg(c1.a + c2.a),
    acrossInCircle: l.cut || r.cut,
    diagonalInCircle: c1.cut || c2.cut,
    limitDeg: deg(2 * lim),
  };
}

/** One plain line for the field of view: what the image covers, never the formula's limit
 *  dressed up as a lens. */
export function fovLabel(f: FieldOfView): string {
  const n = (x: number) => `${x.toFixed(0)}°`;
  if (f.acrossInCircle) return `covers ${n(f.limitDeg)}: the whole image circle is in the frame`;
  if (f.diagonalInCircle) return `covers ${n(f.acrossDeg)} across, ${n(f.limitDeg)} image circle`;
  return `covers ${n(f.acrossDeg)} across, ${n(f.diagonalDeg)} corner to corner`;
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

const overlaps = (a: Box, b: Box) =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

/** The first candidate box that stays inside W x H and clear of every obstacle; the first
 *  candidate inside the image when none is clear. */
export function placeLabel(candidates: Box[], obstacles: Box[], W: number, H: number): Box {
  const inside = (b: Box) => b.x >= 0 && b.y >= 0 && b.x + b.w <= W && b.y + b.h <= H;
  return candidates.find((b) => inside(b) && !obstacles.some((o) => overlaps(b, o)))
    ?? candidates.find(inside) ?? candidates[0];
}

export interface Ring {
  kind: "horizon" | "limit";
  /** Angle off axis (rad) the ring marks, and its radius along x in pixels. */
  theta: number;
  radius: number;
}

/** The rings the image overlay draws, only those that reach into the frame: where rays 90° off
 *  axis land (the edge of a 180° view) and where the model's one-to-one range ends. */
export function ringsInFrame(model: CameraModel, p: Params): Ring[] {
  const { W, H } = imageSize(p);
  const reach = Math.hypot(Math.max(p.cx, W - p.cx), Math.max(p.cy, H - p.cy) * (p.fx / p.fy));
  const lim = lensLimit(model, p);
  const out: Ring[] = [];
  const add = (kind: Ring["kind"], theta: number) => {
    const pr = model.project([Math.sin(theta), 0, Math.cos(theta)], p);
    const radius = Math.abs(pr.u - p.cx);
    if (pr.valid && Number.isFinite(radius) && radius < reach) out.push({ kind, theta, radius });
  };
  if (lim > Math.PI / 2 + 1e-3) add("horizon", Math.PI / 2);
  if (lim < Math.PI - 1e-3) add("limit", lim - 1e-3);
  return out;
}
