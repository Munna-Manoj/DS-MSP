import { useEffect, useRef } from "react";
import { type CameraModel, type Params, type Vec3 } from "../lib/cameras";
import { imageSize, lensLimit, pickedPixel, placeLabel, ringsInFrame, type Box } from "../lib/lensView";

// Transparent overlay on the rendered image: a ring where rays 90° off axis land (the edge of a
// 180° view), a ring at the model's limit when it falls inside the frame, a crosshair on the
// picked point and the image size. Drawn in sensor pixels; CSS stretches it over the panel, so
// text and strokes scale with the image size to read the same at any resolution.

interface Props {
  model: CameraModel;
  params: Params;
  active: Vec3;
}

export function FisheyeOverlay({ model, params, active }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;

    const { W, H } = imageSize(params);
    const s = Math.max(W, H) / 640; // one overlay "pixel" at the 640 px design size
    // the canvas only needs the displayed resolution, not the sensor's
    const k = Math.min(window.devicePixelRatio || 1, 2) * Math.min(1, 1400 / Math.max(W, H));
    cv.width = Math.round(W * k);
    cv.height = Math.round(H * k);
    ctx.setTransform(k, 0, 0, k, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const { cx, cy } = params;
    const aspect = params.fy / params.fx;
    const lim = lensLimit(model, params);
    const font = (px: number, w = "") => `${w} ${px * s}px 'IBM Plex Mono', monospace`;
    const taken: Box[] = [];

    // the image-size badge, bottom left
    ctx.font = font(15);
    const badge = `${Math.round(W)} × ${Math.round(H)} px`;
    ctx.fillStyle = "rgba(230,234,242,0.6)";
    ctx.fillText(badge, 10 * s, H - 10 * s);
    taken.push({ x: 0, y: H - 30 * s, w: ctx.measureText(badge).width + 20 * s, h: 30 * s });

    const rings = ringsInFrame(model, params).map((g) => g.kind === "horizon"
      ? { ...g, color: "255,197,110", text: "180°" }
      : { ...g, color: "255,93,108", text: `${((2 * lim * 180) / Math.PI).toFixed(0)}° limit` });
    for (const ring of rings) {
      const r = ring.radius;
      const ry = r * aspect;
      ctx.lineWidth = 2 * s;
      ctx.strokeStyle = `rgba(${ring.color},0.55)`;
      ctx.beginPath();
      ctx.ellipse(cx, cy, r, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = font(15);
      const w = ctx.measureText(ring.text).width;
      const h = 18 * s;
      const pad = 6 * s;
      const at = placeLabel([
        { x: cx - w / 2, y: cy - ry + pad, w, h }, // just inside the top of the ring
        { x: cx + r - w - pad, y: cy - h - pad, w, h }, // inside its right side
        { x: cx - w / 2, y: cy + ry - h - pad, w, h }, // inside its bottom
      ], taken, W, H);
      if (at.x < 0 || at.y < 0 || at.x + at.w > W || at.y + at.h > H) continue; // ring is off the image
      taken.push(at);
      ctx.fillStyle = `rgba(${ring.color},0.9)`;
      ctx.fillText(ring.text, at.x, at.y + h - 4 * s);
    }

    // the picked point, from the same projection as the 3D label and the readout
    const pp = pickedPixel(model, params, active);
    if (pp.valid && Number.isFinite(pp.u) && Number.isFinite(pp.v)) {
      const x = pp.u;
      const y = pp.v;
      ctx.strokeStyle = "#6e8bff";
      ctx.lineWidth = 2.5 * s;
      ctx.beginPath();
      ctx.arc(x, y, 14 * s, 0, Math.PI * 2);
      ctx.moveTo(x - 24 * s, y);
      ctx.lineTo(x + 24 * s, y);
      ctx.moveTo(x, y - 24 * s);
      ctx.lineTo(x, y + 24 * s);
      ctx.stroke();
      ctx.font = font(18, "600");
      const text = `(${pp.u.toFixed(0)}, ${pp.v.toFixed(0)})`;
      const w = ctx.measureText(text).width;
      const h = 22 * s;
      const g = 22 * s;
      const at = placeLabel([
        { x: x + g, y: y - g - h, w, h },
        { x: x + g, y: y + g, w, h },
        { x: x - g - w, y: y - g - h, w, h },
        { x: x - g - w, y: y + g, w, h },
      ], taken, W, H);
      ctx.fillStyle = "rgba(11,14,20,0.7)";
      ctx.fillRect(at.x - 4 * s, at.y, at.w + 8 * s, at.h);
      ctx.fillStyle = "rgba(140,160,255,1)";
      ctx.fillText(text, at.x, at.y + h - 5 * s);
    }
  }, [model, params, active]);

  return (
    <canvas ref={ref} className="absolute inset-0 w-full h-full pointer-events-none" aria-hidden />
  );
}
