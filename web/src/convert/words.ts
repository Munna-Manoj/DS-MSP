// What the public Convert page says and starts from: its example lenses, the example numbers
// of the "type a camera model" form, and the sentences and colour scale of a result. Kept apart
// from the page so they can be checked without a browser.
import type { ModelId } from "./models.ts";

/** One sentence: what a lens file is and what converting it gives. */
export const INTRO =
  "A lens file is what a DS-MSP calibration saves, the fitted camera model plus where the board was seen, " +
  "as lens.png or lensinfo.dsl; Convert gives you the same lens in another camera model without re-taking photos.";

/** The example lenses (web/public/samples): each as lens.png to download and as lensinfo.dsl;
 *  `shot` is a screenshot of the shareable lens.png (QR codes, no PNG chunk). */
export const SAMPLES: readonly { id: string; title: string; line: string; shot?: string }[] = [
  { id: "one_camera_kb", title: "Fisheye", line: "Fisheye camera, 2592 x 1800, 58 board views",
    shot: "one_camera_kb_screenshot" },
  { id: "synthetic_190deg_kb", title: "190 deg fisheye", line: "Simulated 190 deg fisheye, 1280 x 960, 40 board views" },
  { id: "stereo_left_radtan", title: "Pinhole", line: "Pinhole camera, 1824 x 1376, 99 board views" },
];

/** Numbers the form starts from, per model. KB and RadTan are the calibrations of the
 *  "Fisheye" and "Pinhole" examples; DS, EUCM and UCM are the 190 deg example converted to them
 *  from its lens file (median corner error 0.05, 0.06 and 0.12 px). */
export const EXAMPLES: Record<ModelId, { params: number[]; width: number; height: number }> = {
  kb: { params: [995.41, 995.406, 1276.42, 875.208, 0.239476, -0.0278772, -0.088919, 0.0284774], width: 2592, height: 1800 },
  ds: { params: [632.176, 632.039, 643.044, 478.168, 0.305746, 0.697112], width: 1280, height: 960 },
  eucm: { params: [484.33, 484.257, 643.079, 478.288, 0.614125, 1.05102], width: 1280, height: 960 },
  ucm: { params: [481.918, 482.449, 643.22, 480.06, 0.627949], width: 1280, height: 960 },
  radtan: { params: [1634.87, 2179.77, 911.531, 688.232, -0.00122888, 0.0109344, 6.06667e-05, 4.15624e-05, -0.0269031], width: 1824, height: 1376 },
};

/** A pixel error for a sentence: two significant digits below 10 px. */
export function px(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (v >= 10) return v.toFixed(1);
  return String(Number(v.toPrecision(2)));
}

/** The top of the error colour scale: the smallest 1-2-5 step at or above the run's 95th
 *  percentile, so a result colours by its own spread instead of a fixed range. */
export function errorScale(p95: number | null | undefined): number {
  if (p95 == null || !Number.isFinite(p95) || p95 <= 0) return 1;
  const e = Math.floor(Math.log10(p95));
  for (let k = e - 1; k <= e + 1; k++) for (const m of [1, 2, 5]) {
    const v = Number((m * 10 ** k).toPrecision(1));
    if (v >= p95 * (1 - 1e-9)) return v;
  }
  return p95;
}

/** One plain line under a result: what its median and 95% mean on this lens. */
export function resultLine(target: string, median: number, p95: number, what: "corners" | "points"): string {
  const thing = what === "corners" ? "the board corners" : "the image points";
  return `With ${target}, half of ${thing} land within ${px(median)} px of where this lens puts them, and 95% within ${px(p95)} px.`;
}

/** How an opened file was read, after its name. */
export const READ_VIA = {
  dsl: "read from the lensinfo file",
  chunk: "read from the lens data inside the PNG file",
  qr: "read from the QR codes in the picture (the file carries no lens data)",
} as const;
