// The sample lenses the public site ships (web/public/samples/*.dsl), each written out in every
// camera model the page shows. The source model's parameters are the calibration itself; the
// others are that lens converted with ds-msp convert (the values of the converter reference,
// web/src/convert/reference.json, to six significant digits). They give each model a real lens to
// start from instead of slider values no lens has.
import type { Params } from "./cameras.ts";

export interface Lens {
  id: string;
  /** The sample's file under web/public/samples. */
  file: string;
  label: string;
  sub: string;
  /** The model the lens was calibrated in; the other models are conversions of it. */
  source: string;
  width: number;
  height: number;
  /** Parameters per model id, including fx, fy, cx, cy. */
  params: Record<string, Params>;
}

export const LENSES: Lens[] = [
  {
    id: "fisheye", file: "one_camera_kb.dsl", label: "Fisheye", sub: "KB, 2592 x 1800",
    source: "kb", width: 2592, height: 1800,
    params: {
      kb: { fx: 995.41, fy: 995.406, cx: 1276.42, cy: 875.208, k1: 0.239476, k2: -0.0278772, k3: -0.088919, k4: 0.0284774 },
      ucm: { fx: 1038.77, fy: 1033.16, cx: 1273.03, cy: 876.834, alpha: 0.47303 },
      eucm: { fx: 1007.52, fy: 1004.75, cx: 1273.69, cy: 872.875, alpha: 0.999999, beta: 0.37504 },
      ds: { fx: 1039.97, fy: 1034.36, cx: 1273.03, cy: 876.82, xi: 0.00115908, alpha: 0.472967 },
      radtan: { fx: 1003.81, fy: 1003.72, cx: 1275.74, cy: 874.867, k1: -0.144045, k2: 0.0154911, p1: 1.7222e-05, p2: 6.21285e-05, k3: -0.000640838 },
    },
  },
  {
    id: "wide", file: "synthetic_190deg_kb.dsl", label: "Synthetic fisheye", sub: "KB, 1280 x 960",
    source: "kb", width: 1280, height: 960,
    params: {
      kb: { fx: 482.578, fy: 482.483, cx: 642.935, cy: 478.031, k1: 0.0216829, k2: -0.0118158, k3: 0.00374014, k4: -0.000602343 },
      ucm: { fx: 481.918, fy: 482.449, cx: 643.22, cy: 480.06, alpha: 0.627949 },
      eucm: { fx: 484.33, fy: 484.257, cx: 643.079, cy: 478.288, alpha: 0.614125, beta: 1.05102 },
      ds: { fx: 632.176, fy: 632.039, cx: 643.044, cy: 478.168, xi: 0.305746, alpha: 0.697112 },
      radtan: { fx: 483.049, fy: 484.301, cx: 641.74, cy: 473.948, k1: -0.233884, k2: 0.0511097, p1: 0.000170289, p2: 8.93144e-05, k3: -0.00485833 },
    },
  },
  {
    id: "pinhole", file: "stereo_left_radtan.dsl", label: "Pinhole", sub: "RadTan, 1824 x 1376",
    source: "radtan", width: 1824, height: 1376,
    params: {
      kb: { fx: 1634.83, fy: 2179.71, cx: 911.327, cy: 687.81, k1: 0.332105, k2: 0.142397, k3: 0.0513366, k4: -0.061265 },
      ucm: { fx: 1634.85, fy: 2179.75, cx: 911.328, cy: 687.816, alpha: 1.00081e-06 },
      eucm: { fx: 1634.85, fy: 2179.75, cx: 911.328, cy: 687.816, alpha: 0.00463469, beta: 0.001 },
      ds: { fx: 1634.67, fy: 2179.52, cx: 911.328, cy: 687.816, xi: -0.000102435, alpha: 1.59401e-06 },
      radtan: { fx: 1634.87, fy: 2179.77, cx: 911.531, cy: 688.232, k1: -0.00122888, k2: 0.0109344, p1: 6.06667e-05, p2: 4.15624e-05, k3: -0.0269031 },
    },
  },
];

export const DEFAULT_LENS = LENSES[0];
export const DEFAULT_MODEL_ID = DEFAULT_LENS.source;

/** The parameters (with the image size) of `lens` written in model `modelId`. */
export function presetFor(lens: Lens, modelId: string): Params {
  return { ...lens.params[modelId], width: lens.width, height: lens.height };
}

/** A note when the lens's Double Sphere fit has xi ~ 0. Double Sphere with xi = 0 is exactly the
 *  Unified model (Usenko et al. 2018), so the two models show the same picture for that lens. */
export function sameAsUcm(lens: Lens, modelId: string): string | null {
  if (modelId !== "ds" && modelId !== "ucm") return null;
  const xi = lens.params.ds.xi;
  if (Math.abs(xi) >= 0.01) return null;
  return `For this lens the best Double Sphere fit has ξ = ${xi.toFixed(4)}, and Double Sphere ` +
    "with ξ = 0 is the Unified model, so the two show the same picture.";
}
