import { type ReactNode } from "react";
import { type CameraModel, type Params, type ParamSpec, type Vec3 } from "../lib/cameras";
import { fieldOfView, imageSize, pickedPixel } from "../lib/lensView";

interface Props {
  model: CameraModel;
  params: Params;
  onParams: (patch: Params) => void;
}

function fmt(v: number, step: number) {
  if (step >= 1) return v.toFixed(0);
  if (step >= 0.01) return v.toFixed(2);
  if (step >= 0.001) return v.toFixed(3);
  return v.toExponential(1);
}

export function Controls({ model, params, onParams }: Props) {
  const { W, H } = imageSize(params);

  const setSpec = (spec: ParamSpec, v: number) => {
    const patch: Params = {};
    const keys = spec.link ?? [spec.key];
    // linked keys (fx, fy) keep their ratio, so a lens with non-square pixels stays one
    for (const key of keys) patch[key] = key === spec.key ? v : v * (params[key] / params[spec.key]);
    onParams(patch);
  };
  // a smaller sensor crops the image about its centre, so the principal point moves with it
  const setWidth = (w: number) => onParams({ width: w, cx: params.cx + (w - W) / 2 });
  const setHeight = (h: number) => onParams({ height: h, cy: params.cy + (h - H) / 2 });

  return (
    <div className="flex flex-col gap-6">
      <Section title={`${model.name} parameters`}>
        <div className="flex flex-col gap-4">
          {model.params.map((spec) => (
            <Slider
              key={spec.key}
              symbol={spec.symbol}
              label={spec.label}
              value={params[spec.key]}
              min={spec.min}
              max={spec.max}
              step={spec.step}
              onChange={(v) => setSpec(spec, v)}
              format={(v) => fmt(v, spec.step)}
            />
          ))}
        </div>
        <p className="mt-3 text-[11px] leading-snug text-faint">{model.blurb}</p>
      </Section>

      <Section title="Image size (crops about the centre)">
        <div className="flex flex-col gap-4">
          <Slider symbol="W" label="width" value={W} min={320} max={3200} step={16}
            onChange={setWidth} format={(v) => `${v.toFixed(0)} px`} />
          <Slider symbol="H" label="height" value={H} min={240} max={2400} step={16}
            onChange={setHeight} format={(v) => `${v.toFixed(0)} px`} />
        </div>
      </Section>
    </div>
  );
}

/** Where the picked point lands, read off the same projection as the 3D label and the image
 *  crosshair (pickedPixel), so the three always agree. */
export function PickedReadout({ model, params, active }: { model: CameraModel; params: Params; active: Vec3 }) {
  const pp = pickedPixel(model, params, active);
  const fov = fieldOfView(model, params);
  const landed = pp.inImage ? "yes" : pp.valid && Number.isFinite(pp.u) ? "outside the frame" : "no pixel";
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line">
      <Stat label="angle off axis" value={`${((pp.theta * 180) / Math.PI).toFixed(1)}°`} />
      <Stat label="in the image" value={landed}
        color={pp.inImage ? "var(--color-valid)" : "var(--color-invalid)"} />
      <Stat label="pixel u" value={pp.valid && Number.isFinite(pp.u) ? pp.u.toFixed(1) : "—"} />
      <Stat label="pixel v" value={pp.valid && Number.isFinite(pp.v) ? pp.v.toFixed(1) : "—"} />
      <Stat label="across the image" value={`${fov.acrossDeg.toFixed(0)}°`} />
      <Stat label="corner to corner" value={`${fov.diagonalDeg.toFixed(0)}°`} />
    </dl>
  );
}

interface SliderProps {
  label: string;
  symbol: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format: (v: number) => string;
}

function Slider({ label, symbol, value, min, max, step, onChange, format }: SliderProps) {
  return (
    <label className="block">
      <div className="flex items-baseline justify-between gap-2 mb-1.5">
        <span className="text-[12px] text-muted">
          {label.charAt(0).toUpperCase() + label.slice(1)} <span className="font-mono text-[10px] text-faint">{symbol}</span>
        </span>
        <span className="font-mono text-sm text-primary tnum">{format(value)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} aria-label={label}
        onChange={(e) => onChange(parseFloat(e.target.value))} />
    </label>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h3 className="text-[11px] uppercase tracking-[0.14em] text-faint mb-3">{title}</h3>
      {children}
    </section>
  );
}

function Stat({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <div className="bg-panel px-3 py-2.5">
      <dt className="text-[11px] text-faint">{label}</dt>
      <dd className="font-mono text-sm tnum" style={{ color: color ?? "var(--color-text)" }}>
        {value}
      </dd>
    </div>
  );
}
