// A lens fingerprint: the lens.png picture a calibration writes, shown as a print, with what its
// 1 KB lensinfo file holds, its downloads, and conversion to another camera model through
// `ds-msp convert` (ds_msp.studio.lensprint). The picture is drawn from the file's own bytes:
// the board views the calibration kept, drawn through the lens over rings of equal angle.
import { useEffect, useState } from "react";

import { api, type Converted, type FovRow, type LensPrint, type LensTarget } from "./api";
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
  const c = p.converted;
  return (
    <>
    {c && (
      <p className="text-[15px] leading-relaxed max-w-[60ch]">
        Converted from a {modelName(p.source_model)} calibration: it fits that calibration's views to{" "}
        <span className="font-semibold tnum">{c.fit_rms_px.toFixed(2)} px</span>
        {c.max_fov_deg != null ? <> over a {c.max_fov_deg}° field of view</> : <> over all of them</>}.
        Converting this file again starts from the original {modelName(p.source_model)} calibration.
      </p>
    )}
    <p className="text-[15px] leading-relaxed text-s-muted max-w-[60ch]">
      {p.n_views} board views and {corners} detected corners, reaching {p.reach_deg}° off the optical axis
      on a {p.width} × {p.height} image.
      {p.noise_px != null && <> The calibration's corner noise was {p.noise_px.toFixed(2)} px.</>}
      {" "}The whole file is {p.bytes.toLocaleString()} bytes.
    </p>
    </>
  );
}

const LINK = "inline-flex items-center rounded-lg px-3.5 min-h-10 text-[15px] font-semibold border-[1.5px] " +
  "border-s-field-line/70 bg-s-surface shadow-sm hover:bg-s-sunken hover:border-s-strong/50 " +
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-s-accent";

/** A lens fingerprint in full: print, identity, downloads and conversion. ``pictureSrc`` is the
 * calibration's own lens.png when there is one; otherwise the picture is drawn from the bytes. */
export function LensPrintView({ print, pictureSrc, dslHref, title, onOpen }: {
  print: LensPrint; pictureSrc?: string | null; dslHref?: string; title?: string;
  /** Show a converted lens in place of this one (the Convert page). */
  onOpen?: (p: LensPrint) => void;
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
        <ConvertPanel print={print} onOpen={onOpen} />
      </div>
    </div>
  );
}

const deg = (v: number) => `${v.toFixed(v >= 10 ? 0 : 1)}°`;
const fovLabel = (v: number | null) => (v == null ? "All it can image" : `${v}°`);

/** What to know before converting: a pinhole model cannot image the edge of a fisheye, and a
 * fisheye model fitted from a pinhole calibration only covers what that calibration saw. */
function BeforeConvert({ print, target }: { print: LensPrint; target: LensTarget }) {
  const fromPinhole = print.source_model === "radtan";
  if (target.perspective && !fromPinhole) {
    return (
      <Callout tone={print.reach_deg >= 60 ? "warn" : "info"} title={`${SHORT[target.name] ?? target.name} is a pinhole model`}>
        It cannot image a ray 90° or more off the optical axis, and close to 90° its image runs off
        towards infinity. This lens has data up to {deg(print.reach_deg)} off axis. The conversion fits the
        widest field of view the pinhole model holds to within 1 px and says what it left out.
      </Callout>
    );
  }
  if (fromPinhole && !target.perspective) {
    return (
      <Note>
        The {modelName(target.name)} model is fitted over the field of view this pinhole calibration saw,
        up to {deg(print.reach_deg)} off axis. Outside it, both models are guessing.
      </Note>
    );
  }
  return null;
}

/** The fields of view tried for a pinhole target, widest first, with the one used marked. */
function FovTable({ rows, used, busy, diag, onUse }: {
  rows: FovRow[]; used: number | null; busy: boolean; diag: number; onUse: (fov: number | null) => void;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="text-sm tnum w-full">
        <caption className="text-left text-[14px] text-s-muted pb-1.5">Fields of view tried, widest first</caption>
        <thead>
          <tr className="text-left text-xs text-s-faint">
            <th className="pr-4 py-1 font-medium">Field of view</th>
            <th className="pr-4 py-1 font-medium text-right">Fit RMS</th>
            <th className="pr-4 py-1 font-medium text-right">Corners</th>
            <th className="py-1" />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const on = r.max_fov_deg === used;
            return (
              <tr key={String(r.max_fov_deg)} className={`border-t border-s-rule ${on ? "bg-s-accent-soft/50" : ""}`}>
                <td className="pr-4 py-1.5">{fovLabel(r.max_fov_deg)}</td>
                <td className={`pr-4 py-1.5 text-right ${r.fit_rms_px > 25 ? "text-s-bad" : ""}`}>
                  {r.fit_rms_px >= 1000 ? Math.round(r.fit_rms_px).toLocaleString() : r.fit_rms_px.toFixed(2)} px
                </td>
                <td className="pr-4 py-1.5 text-right">{r.n_corners.toLocaleString()}</td>
                <td className="py-1.5 text-right">
                  {on ? <span className="text-[13px] font-semibold text-s-accent">Used</span>
                    : r.fit_rms_px >= 0.25 * diag ? <span className="text-[13px] text-s-bad">No fit</span>
                    : r.max_fov_deg == null ? null
                    : <button type="button" disabled={busy} onClick={() => onUse(r.max_fov_deg)}
                        className="text-[13px] font-semibold text-s-accent hover:underline disabled:opacity-50 cursor-pointer">
                        Use this
                      </button>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** The result of a conversion: how well it fits and, when corners were left out, where the
 * model stops being valid. */
function Result({ done, sweep, busy, onUse, onOpen }: {
  done: Converted; sweep: FovRow[] | null; busy: boolean; onUse: (fov: number) => void;
  onOpen?: (p: LensPrint) => void;
}) {
  const r = done.report;
  const limited = r.n_left_out > 0;
  return (
    <div className="grid gap-3" aria-live="polite">
      <div className="text-[15px] leading-relaxed">
        <span className="font-semibold">{modelName(done.model)}</span> fits the stored views to{" "}
        <span className="font-semibold tnum">{r.fit_rms_px.toFixed(3)} px</span> RMS (95% under{" "}
        {r.p95_px.toFixed(2)} px), over {r.n_views} views, in {r.seconds.toFixed(1)} s.
      </div>
      {(r.notes ?? []).map((n) => <Note key={n}>{n}.</Note>)}
      {limited && (
        <Callout tone="warn" title={`Valid up to ${deg(r.fit_reach_deg)} off axis${r.max_fov_deg != null ? `, a ${r.max_fov_deg}° field of view` : ""}`}>
          {r.n_left_out.toLocaleString()} of {r.n_corners_total.toLocaleString()} corners were left out
          {r.n_beyond_90deg > 0 && <> ({r.n_beyond_90deg} of them 90° or more off axis, where a pinhole model has no image)</>}.
          This lens has data up to {deg(r.reach_deg)}. Do not use this model outside that field of view.
          {r.fov_mode === "given" && r.fit_rms_px > r.fov_tol_px && (
            <> This field of view fits to {r.fit_rms_px.toFixed(2)} px, above the {r.fov_tol_px} px the automatic choice keeps to.</>
          )}
        </Callout>
      )}
      {sweep && sweep.length > 1 && (
        <FovTable rows={sweep} used={r.max_fov_deg} busy={busy} diag={Math.hypot(done.width, done.height)}
          onUse={(f) => { if (f != null) onUse(f); }} />
      )}
      <ParamTable names={done.param_names} values={done.params} />
      <div className="flex flex-wrap gap-2">
        <a className={LINK} href={api.convertedUrl(done.result, "yaml")} download>Download Kalibr camchain</a>
        <a className={LINK} href={api.convertedUrl(done.result, "json")} download>Download JSON</a>
      </div>
      <div className="grid grid-cols-[6.5rem_minmax(0,1fr)] gap-4 items-center rounded-lg border border-s-rule bg-s-surface p-3">
        <img src={api.lensPictureUrl(done.lens.key)} alt={`The converted ${modelName(done.model)} lens`}
          className="size-[6.5rem] rounded-md bg-[var(--s-viewport)] object-contain" />
        <div className="grid gap-2 min-w-0">
          <div className="text-[14px] text-s-muted">
            The converted lens as its own lensinfo file ({done.lens.bytes.toLocaleString()} bytes). It keeps the
            original {modelName(done.source_model)} calibration, so converting it again starts from that.
          </div>
          <div className="flex flex-wrap gap-2">
            <a className={LINK} href={api.lensFileUrl(done.lens.key)} download>Download lensinfo.dsl</a>
            <a className={LINK} href={api.lensPictureUrl(done.lens.key, false, true)} download>Download lens.png</a>
            {onOpen && <Button onClick={() => onOpen(done.lens)}>Open this lens</Button>}
          </div>
        </div>
      </div>
    </div>
  );
}

/** Convert this lens to another model with `ds-msp convert`, and download the result. */
export function ConvertPanel({ print, onOpen }: { print: LensPrint; onOpen?: (p: LensPrint) => void }) {
  const [targets, setTargets] = useState<LensTarget[] | null>(null);
  const [allowed, setAllowed] = useState(true);
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<Converted | null>(null);
  // The sweep comes from the automatic run; it stays on screen when a row is picked.
  const [sweep, setSweep] = useState<FovRow[] | null>(null);

  useEffect(() => {
    api.lensTargets().then((d) => {
      setTargets(d.targets);
      setAllowed(d.convert);
      setTarget((t) => t || (d.targets.find((x) => x.name !== print.model)?.name ?? d.targets[0]?.name ?? ""));
    }, (e: Error) => setError(e.message));
  }, [print.model]);
  useEffect(() => { setDone(null); setError(null); setSweep(null); }, [print.key, target]);

  if (!targets) return null;
  const chosen = targets.find((t) => t.name === target);
  const run = (fov?: number | null) => {
    setBusy(true); setError(null);
    api.convertLens(print.key, target, fov).then((d) => {
      setDone(d);
      if (fov === undefined) setSweep(d.report.fov_sweep ?? null);
    }, (e: Error) => setError(e.message)).finally(() => setBusy(false));
  };
  const fovArg = done?.report.fov_mode === "given" && done.report.max_fov_deg != null ? ` --max-fov ${done.report.max_fov_deg}` : "";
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
      {chosen && <BeforeConvert print={print} target={chosen} />}
      {allowed
        ? <div><Button kind="primary" busy={busy} disabled={!target} onClick={() => run()}>Convert to {modelName(target)}</Button></div>
        : <Note>This Studio is read-only, so it does not run conversions. Run the command below instead.</Note>}
      {error && <Callout tone="bad" title={`${modelName(target)} did not fit this lens`}>{error}</Callout>}
      {done && <Result done={done} sweep={sweep} busy={busy} onUse={(f) => run(f)} onOpen={onOpen} />}
      <div className="grid gap-1">
        <div className="text-[14px] text-s-muted">The same conversion from a terminal</div>
        <code className="block overflow-x-auto whitespace-nowrap rounded-md bg-s-surface border border-s-rule px-3 py-2 text-[13px] font-studio-mono">
          ds-msp convert --lensinfo lensinfo.dsl --to {target}{fovArg} --output {target}.json
        </code>
      </div>
    </div>
  );
}
