// A lens fingerprint: the lens.png picture a calibration writes, shown as a print, with what its
// 1 KB lensinfo file holds, its downloads, and conversion to another camera model through
// `ds-msp convert` (ds_msp.studio.lensprint). The picture is drawn from the file's own bytes:
// the board views the calibration kept, drawn through the lens over rings of equal angle.
import { useEffect, useState } from "react";

import { api, type Converted, type LensPrint, type LensTarget } from "./api";
import { Segmented } from "./setup/kit";
import { Button, Callout, Note } from "./ui";

/** The models' own names, as their papers give them. */
export const MODEL_NAME: Record<string, string> = {
  ds: "Double Sphere",
  eucm: "Enhanced Unified",
  ucm: "Unified",
  kb: "Kannala–Brandt",
  radtan: "Pinhole, radial-tangential",
};
const modelName = (m: string) => MODEL_NAME[m] ?? m;
/** The short names everyone uses for the models. */
const SHORT: Record<string, string> = { ds: "DS", eucm: "EUCM", ucm: "UCM", kb: "KB", radtan: "RadTan" };

function value(v: number): string {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(2);
  if (a >= 1) return v.toFixed(4);
  return v.toPrecision(4);
}

/** Parameter names beside their values, two columns from small screens up. */
export function ParamTable({ names, values }: { names: string[]; values: number[] }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] sm:grid-cols-[auto_1fr_auto_1fr] gap-x-4 gap-y-1 text-[15px]">
      {names.map((n, i) => (
        <div key={n} className="contents">
          <dt className="text-s-muted">{n}</dt>
          <dd className="tnum font-medium">{values[i] != null ? value(values[i]) : "—"}</dd>
        </div>
      ))}
    </dl>
  );
}

/** The picture, presented as a print on the dark ground the 3D views use. It resolves from a soft
 * blur once it has loaded (not at all when the reader prefers less motion). */
export function Print({ src, alt }: { src: string; alt: string }) {
  const [loaded, setLoaded] = useState(false);
  useEffect(() => { setLoaded(false); }, [src]);
  return (
    <div className="rounded-xl bg-[var(--s-viewport)] p-3 sm:p-5 shadow-[inset_0_0_0_1px_rgb(255_255_255/0.06)]">
      <div className="relative aspect-square overflow-hidden rounded-md">
        {!loaded && <div className="absolute inset-0 grid place-items-center text-sm text-white/50" role="status">Drawing the lens…</div>}
        <img src={src} alt={alt} onLoad={() => setLoaded(true)} draggable={false}
          className={`size-full object-contain transition-[filter,opacity] duration-700 ease-out motion-reduce:transition-none ${
            loaded ? "opacity-100 blur-0" : "opacity-0 blur-md"}`} />
      </div>
    </div>
  );
}

/** What the file holds, said in one breath. */
function Facts({ p }: { p: LensPrint }) {
  const corners = p.n_corners.toLocaleString();
  return (
    <p className="text-[15px] leading-relaxed text-s-muted max-w-[60ch]">
      {p.n_views} board views and {corners} detected corners, reaching {p.reach_deg}° off the optical axis
      on a {p.width} × {p.height} image.
      {p.noise_px != null && <> The calibration's corner noise was {p.noise_px.toFixed(2)} px.</>}
      {" "}The whole file is {p.bytes.toLocaleString()} bytes.
    </p>
  );
}

const LINK = "inline-flex items-center rounded-lg px-3.5 min-h-10 text-[15px] font-semibold border-[1.5px] " +
  "border-s-field-line/70 bg-s-surface shadow-sm hover:bg-s-sunken hover:border-s-strong/50 " +
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-s-accent";

/** A lens fingerprint in full: print, identity, downloads and conversion. ``pictureSrc`` is the
 * calibration's own lens.png when there is one; otherwise the picture is drawn from the bytes. */
export function LensPrintView({ print, pictureSrc, dslHref, title }: {
  print: LensPrint; pictureSrc?: string | null; dslHref?: string; title?: string;
}) {
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)] items-start min-w-0">
      <Print src={pictureSrc ?? api.lensPictureUrl(print.key)} alt={`The board views of this ${modelName(print.model)} lens, drawn through it`} />
      <div className="grid gap-5 min-w-0">
        <div className="grid gap-2">
          {title && <div className="text-[15px] text-s-muted">{title}</div>}
          <h3 className="font-display text-[clamp(1.6rem,3vw,2.25rem)] leading-tight font-semibold tracking-tight">
            {modelName(print.model)}
          </h3>
          <Facts p={print} />
        </div>
        <ParamTable names={print.param_names} values={print.params} />
        <div className="grid gap-2">
          <div className="flex flex-wrap gap-2">
            <a className={LINK} href={dslHref ?? api.lensFileUrl(print.key)} download>Download lensinfo.dsl</a>
            <a className={LINK} href={api.lensPictureUrl(print.key, false, true)} download>Download lens.png</a>
            <a className={LINK} href={api.lensPictureUrl(print.key, true, true)} download>Download a picture to share</a>
          </div>
          <Note>
            The picture to share adds QR codes above and below the print, so a screenshot or a resized copy of it still
            opens here. The plain lens.png keeps its data only in the file itself.
          </Note>
        </div>
        <ConvertPanel print={print} />
      </div>
    </div>
  );
}

/** Convert this lens to another model with `ds-msp convert`, and download the result. */
export function ConvertPanel({ print }: { print: LensPrint }) {
  const [targets, setTargets] = useState<LensTarget[] | null>(null);
  const [allowed, setAllowed] = useState(true);
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<Converted | null>(null);

  useEffect(() => {
    api.lensTargets().then((d) => {
      setTargets(d.targets);
      setAllowed(d.convert);
      setTarget((t) => t || (d.targets.find((x) => x.name !== print.model)?.name ?? d.targets[0]?.name ?? ""));
    }, (e: Error) => setError(e.message));
  }, [print.model]);
  useEffect(() => { setDone(null); setError(null); }, [print.key, target]);

  if (!targets) return null;
  const run = () => {
    setBusy(true); setError(null);
    api.convertLens(print.key, target).then(setDone, (e: Error) => setError(e.message)).finally(() => setBusy(false));
  };
  const r = done?.report;
  return (
    <div className="grid gap-3 rounded-lg border border-s-rule bg-s-sunken/60 p-4">
      <div className="grid gap-1">
        <div className="text-base font-semibold">Convert to another model</div>
        <Note>
          Re-fits the model to the board views in this file, each with its own pose, so the result is close to calibrating
          that model on the original photos. No photos are needed.
        </Note>
      </div>
      <div className="overflow-x-auto">
        <Segmented label="Model to convert to" value={target} onChange={setTarget}
          options={targets.map((t) => ({ id: t.name, title: SHORT[t.name] ?? t.name }))} />
      </div>
      {allowed
        ? <div><Button kind="primary" busy={busy} disabled={!target} onClick={run}>Convert to {modelName(target)}</Button></div>
        : <Note>This Studio is read-only, so it does not run conversions. Run the command below instead.</Note>}
      {error && <Callout tone="bad" title="Not converted">{error}</Callout>}
      {done && (
        <div className="grid gap-3" aria-live="polite">
          <div className="text-[15px]">
            <span className="font-semibold">{modelName(done.model)}</span>
            {r?.fit_rms_px != null && <> fits the stored views to {r.fit_rms_px.toFixed(3)} px RMS</>}
            {r?.n_views != null && <>, over {r.n_views} views</>}
            {r?.seconds != null && <>, in {r.seconds.toFixed(2)} s</>}.
          </div>
          <ParamTable names={done.param_names} values={done.params} />
          <div className="flex flex-wrap gap-2">
            <a className={LINK} href={api.convertedUrl(done.result, "yaml")} download>Download Kalibr camchain</a>
            <a className={LINK} href={api.convertedUrl(done.result, "json")} download>Download JSON</a>
          </div>
        </div>
      )}
      <div className="grid gap-1">
        <div className="text-[14px] text-s-muted">The same conversion from a terminal</div>
        <code className="block overflow-x-auto whitespace-nowrap rounded-md bg-s-surface border border-s-rule px-3 py-2 text-[13px] font-studio-mono">
          ds-msp convert --lensinfo lensinfo.dsl --to {target} --output {target}.json
        </code>
      </div>
    </div>
  );
}
