// Convert a lens to another camera model in the browser, and watch the fit. A first visit starts
// from one of three cards: an example lens (its lens.png to download, or opened here), the
// visitor's own lens.png or lensinfo.dsl, or a camera model typed in as numbers. A lens file is
// converted with ./fit.ts one iteration at a time and each one is drawn: the converted model's
// rings of equal angle closing onto the source's, the corners coloured by their error, the error
// against the angle off axis, the convergence and the parameters. A typed model is converted
// from the model alone (convertModel). Nothing leaves the browser.
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { MODEL_NAME } from "../studio/LensPrint";
import { Segmented } from "../studio/setup/kit";
import { Button, Callout } from "../studio/ui";
import { convertLens, convertModel, percentile, ring, type Conversion, type ModelConversion, type Progress, type Views, renderViews } from "./fit";
import { withConversion, type LensInfo } from "./lensinfo";
import { readLens, type Pixels, type ReadVia } from "./lensqr";
import { MODELS, modelOf, type ModelId } from "./models";
import { EXAMPLES, INTRO, READ_VIA, SAMPLES, errorScale, resultLine } from "./words";

const TARGETS: { id: ModelId; title: string }[] = [
  { id: "kb", title: "KB" }, { id: "ds", title: "DS" }, { id: "eucm", title: "EUCM" },
  { id: "ucm", title: "UCM" }, { id: "radtan", title: "RadTan" },
];
const SRC = "#4ed7c0"; // source lens
const TGT = "#ffc56e"; // converted lens
const NO_TARGET = "" as ModelId; // a Segmented with nothing chosen yet

interface Trace { iter: number; rms: number; brk: boolean; seed: boolean }
interface Live { params: number[]; errors: Float64Array | null; sel: Int32Array | null; fov: number | null; trace: Trace[]; stage: string }

/** A query in the hash (#/convert?sample=...&to=...), for links straight to a conversion. */
function hashQuery(): URLSearchParams {
  const h = window.location.hash, i = h.indexOf("?");
  return new URLSearchParams(i >= 0 ? h.slice(i + 1) : "");
}

const sampleUrl = (file: string) => `${import.meta.env.BASE_URL}samples/${file}`;

/** A picture file as RGBA pixels, colour values as stored (no colour-space conversion). */
async function pixelsOf(bytes: Uint8Array): Promise<Pixels> {
  const bmp = await createImageBitmap(new Blob([bytes as BlobPart]), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = document.createElement("canvas");
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("this browser cannot read the picture's pixels");
  ctx.drawImage(bmp, 0, 0); bmp.close();
  return ctx.getImageData(0, 0, c.width, c.height);
}

function download(blob: Blob, file: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = file; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function ConvertLivePage() {
  const [mode, setMode] = useState<"start" | "file" | "typed">("start");
  const [info, setInfo] = useState<LensInfo | null>(null);
  const [name, setName] = useState("");
  const [via, setVia] = useState<ReadVia | null>(null);
  const [target, setTarget] = useState<ModelId | null>(null);
  const [live, setLive] = useState<Live | null>(null);
  const [result, setResult] = useState<Conversion | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runId, setRunId] = useState(0);
  const linkTarget = useRef<ModelId | null>(null); // a target named in the link, for its lens

  const [views, viewsError] = useMemo<[Views | null, string | null]>(() => {
    if (!info) return [null, null];
    try { return [renderViews(info), null]; } catch (e) { return [null, (e as Error).message]; }
  }, [info]);

  const open = useCallback((bytes: Uint8Array, label: string) => {
    readLens(bytes, pixelsOf).then(({ info: li, via: how }) => {
      modelOf(li.model);
      setInfo(li); setVia(how); setName(label); setError(null); setResult(null); setLive(null); setMode("file");
      // a new lens waits for its target to be picked, unless the link named one
      setTarget(linkTarget.current); linkTarget.current = null;
      setRunId((r) => r + 1);
    }).catch((e: Error) => setError(e.message));
  }, []);
  const openSample = useCallback((file: string) => {
    fetch(sampleUrl(file))
      .then((r) => { if (!r.ok) throw new Error(`could not load the example (${r.status})`); return r.arrayBuffer(); })
      .then((b) => open(new Uint8Array(b), file), (e: Error) => setError(e.message));
  }, [open]);
  const openFile = (f: File | undefined) => { if (f) f.arrayBuffer().then((b) => open(new Uint8Array(b), f.name)); };

  // a link may name a sample and a target
  useEffect(() => {
    const q = hashQuery(), s = q.get("sample"), to = q.get("to") as ModelId | null;
    if (to && to in MODELS) linkTarget.current = to;
    const hit = SAMPLES.find((x) => x.id === s?.replace(/\.(dsl|png)$/, ""));
    if (hit) openSample(`${hit.id}.png`);
  }, [openSample]);

  // run the conversion one iteration per frame, once a target is chosen
  useEffect(() => {
    if (!info || !target) return;
    let alive = true, timer = 0;
    const g = convertLens(info, target);
    const trace: Trace[] = [];
    let last: Live = { params: [], errors: null, sel: null, fov: null, trace, stage: "seed" };
    setResult(null); setLive(null); setError(null);
    // The first iterations of each field of view's fit are shown one by one; the rest run at full speed.
    let shown = 0, fits = 0;
    const step = () => {
      if (!alive) return;
      const t0 = performance.now();
      let slow = true;
      for (;;) {
        let s: IteratorResult<Progress, Conversion>;
        try { s = g.next(); } catch (e) { setError((e as Error).message); return; }
        if (s.done) {
          const c = s.value;
          setLive({ ...last, params: c.params, errors: c.errors, sel: c.sel, fov: c.report.max_fov_deg, trace: trace.slice(), stage: "done" });
          setResult(c);
          return;
        }
        const p = s.value;
        if (p.stage === "seed" && p.restart) { shown = 0; fits++; }
        shown++;
        if (p.rms != null) trace.push({ iter: trace.length + 1, rms: p.rms, brk: !!p.restart, seed: p.stage === "seed" });
        last = { params: p.params, errors: p.errors ?? last.errors, sel: p.sel ?? last.sel, fov: p.fov, trace, stage: p.stage };
        slow = shown <= (fits <= 1 ? 40 : 10);
        if (slow || performance.now() - t0 > 24) break;
      }
      setLive({ ...last, trace: trace.slice() });
      timer = window.setTimeout(step, !slow ? 0 : last.stage === "seed" ? 110 : 90);
    };
    timer = window.setTimeout(step, 120);
    return () => { alive = false; window.clearTimeout(timer); };
  }, [info, target, runId]);

  const base = name.replace(/\.(dsl|png)$/i, "") || "lens";
  const back = () => { setMode("start"); setInfo(null); setTarget(null); setResult(null); setLive(null); setError(null); };
  const scale = errorScale(result ? result.report.p95_px : live?.errors?.length ? percentile(live.errors, 95) : null);

  return (
    <main className="mx-auto w-full max-w-7xl px-4 sm:px-6 py-8 grid gap-6">
      <div className="grid gap-1.5">
        <h1 className="font-display text-[clamp(1.9rem,4vw,2.6rem)] leading-tight font-semibold tracking-tight">Convert a lens</h1>
        <p className="text-[16px] text-s-muted max-w-4xl">{INTRO}</p>
      </div>

      {mode === "start" && (
        <Start onSample={openSample} onFile={openFile} onType={() => { setMode("typed"); setError(null); }} error={error} />
      )}

      {mode === "typed" && <TypedConvert onBack={back} />}

      {mode === "file" && info && (
        <>
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-2 rounded-lg bg-s-sunken border border-s-rule px-3 py-2 text-[15px]">
              <span className="size-2.5 rounded-full" style={{ background: SRC }} aria-hidden="true" />
              <span className="font-semibold">{MODEL_NAME[info.model] ?? info.model}</span>
              <span className="text-s-muted tnum">{info.width} x {info.height} · {info.poses.length} views</span>
            </span>
            <span className="text-s-faint hidden sm:inline" aria-hidden="true">→</span>
            <Segmented label="Convert to" value={target ?? NO_TARGET} options={TARGETS} onChange={(t) => setTarget(t)} />
            <Button kind="quiet" onClick={back}>Open another</Button>
          </div>
          {via && <p className="-mt-1 text-[14px] text-s-muted" data-testid="read-via">{name}: {READ_VIA[via]}</p>}
          {!target && <p className="text-[16px] font-semibold text-s-accent" role="status">Pick the model to convert this lens to.</p>}
          {(error ?? viewsError) && <Callout tone="bad" title="The conversion stopped">{error ?? viewsError}</Callout>}
          {views && (
            <div className="grid gap-5 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] items-start">
              <Panel className="p-2 sm:p-3">
                <Overlay views={views} target={target} live={live} scale={scale} />
                <div className="flex flex-wrap gap-4 px-2 pt-2 text-[13px] text-white/70">
                  <Key color={SRC}>{MODEL_NAME[info.model] ?? info.model}</Key>
                  {target && <Key color={TGT} dashed>{MODEL_NAME[target]}</Key>}
                  {target && <ScaleKey scale={scale} />}
                </div>
              </Panel>
              {target && (
                <div className="grid gap-4">
                  <Numbers {...liveNumbers(live, result)} last={{ k: "Field of view", v: live?.fov == null ? "all" : `${live.fov}`, unit: live?.fov == null ? "" : "deg" }} />
                  {result && <p className="text-[15px]" data-testid="result-line">{resultLine(MODEL_NAME[target], result.report.median_px, result.report.p95_px, "corners")}</p>}
                  <Panel className="p-3">
                    <ErrorByAngle views={views} live={live} scale={scale} />
                  </Panel>
                  <Panel className="p-3">
                    <Convergence trace={live?.trace ?? []} />
                  </Panel>
                  <Params target={target} params={live?.params ?? []} done={!!result} />
                  {result && (
                    <div className="flex flex-wrap gap-2">
                      <Button kind="primary" onClick={() => {
                        const r = result.report;
                        const bytes = withConversion(info, target, result.params, r.fit_rms_px, r.max_fov_deg, r.fit_reach_deg);
                        download(new Blob([bytes as BlobPart], { type: "application/octet-stream" }), `${base}_${target}.dsl`);
                      }}>Download .dsl</Button>
                      <Button onClick={() => download(new Blob([JSON.stringify({ model: target, params: result.params, width: info.width,
                        height: info.height, source_model: info.model, report: result.report }, null, 2)], { type: "application/json" }), `${base}_${target}.json`)}>
                        Download JSON
                      </Button>
                      <Button kind="quiet" onClick={() => setRunId((r) => r + 1)}>Run again</Button>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </main>
  );
}

// ------------------------------------------------------------------ the three ways to start
function Card({ title, line, children }: { title: string; line: string; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-s-rule bg-s-surface p-4 sm:p-5 grid content-start gap-4 min-w-0">
      <div className="grid gap-1">
        <h2 className="font-display text-[1.3rem] font-semibold leading-tight">{title}</h2>
        <p className="text-[15px] text-s-muted">{line}</p>
      </div>
      {children}
    </section>
  );
}

function Start({ onSample, onFile, onType, error }: {
  onSample: (file: string) => void; onFile: (f: File | undefined) => void; onType: () => void; error: string | null;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div className="grid gap-4">
      <div className="grid gap-4 lg:grid-cols-3 items-stretch">
        <Card title="Try an example lens" line="Download a lens.png and drop it back in, or open it here.">
          <SharePair onSample={onSample} />
          <ul className="grid gap-3" aria-label="Example lenses">
            {SAMPLES.filter((s) => !s.shot).map((s) => (
              <li key={s.id} className="grid grid-cols-[4.5rem_minmax(0,1fr)] gap-3 items-center">
                <img src={sampleUrl(`${s.id}.png`)} alt={`lens.png of the ${s.title} example`} width={72} height={72}
                  className="size-18 rounded-lg bg-[var(--s-viewport)] object-cover" loading="lazy" />
                <div className="grid gap-1.5 min-w-0">
                  <span className="text-[14px] leading-snug">{s.line}</span>
                  <span className="flex flex-wrap gap-x-3 gap-y-1">
                    <a href={sampleUrl(`${s.id}.png`)} download={`${s.id}.png`}
                      className="text-[14px] font-semibold text-s-accent hover:underline">Download lens.png</a>
                    <button type="button" onClick={() => onSample(`${s.id}.png`)}
                      className="text-[14px] font-semibold text-s-accent hover:underline cursor-pointer">Open it here</button>
                  </span>
                </div>
              </li>
            ))}
          </ul>
        </Card>

        <Card title="Open your own lens file" line="Drop or pick the lens.png or lensinfo.dsl that DS-MSP saved, or a screenshot of a lens.png.">
          <button type="button" onClick={() => input.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files?.[0]); }}
            className={`relative grid place-items-center aspect-square w-[min(15rem,70vw)] justify-self-center rounded-full cursor-pointer
              bg-[radial-gradient(circle_at_50%_50%,#16223b_0%,var(--s-viewport)_68%)] text-white
              shadow-[0_0_0_1px_rgb(255_255_255/0.08),0_30px_80px_-40px_rgb(56_189_248/0.55)] transition
              focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-s-accent/50
              ${over ? "ring-4 ring-s-accent/60 scale-[1.01]" : ""} motion-reduce:transition-none`}>
            <Rings />
            <span className="relative grid gap-1 text-center px-8">
              <span className="font-display text-[1.2rem] font-semibold">{over ? "Drop to open" : "Drop a lens here"}</span>
              <span className="text-[13px] text-white/60">or click to pick one</span>
            </span>
          </button>
          <input ref={input} type="file" className="sr-only" accept=".dsl,.png,.jpg,.jpeg" aria-label="Lens file"
            onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
        </Card>

        <Card title="Type a camera model" line="Enter a model's numbers and image size, starting from a real example.">
          <button type="button" onClick={onType}
            className="relative grid place-items-center aspect-square w-[min(15rem,70vw)] justify-self-center rounded-full cursor-pointer
              bg-[radial-gradient(circle_at_50%_50%,#16223b_0%,var(--s-viewport)_68%)] text-white
              shadow-[0_0_0_1px_rgb(255_255_255/0.08)] transition hover:ring-4 hover:ring-s-accent/40
              focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-s-accent/50">
            <Rings dashed />
            <span className="relative grid gap-1 text-center px-8">
              <span className="font-display text-[1.2rem] font-semibold">Type a model</span>
              <span className="text-[13px] text-white/60 font-mono">fx fy cx cy k1 ...</span>
            </span>
          </button>
        </Card>
      </div>
      {error && <div className="w-full max-w-xl"><Callout tone="bad" title="This file did not open">{error}</Callout></div>}
    </div>
  );
}

function Rings({ dashed }: { dashed?: boolean }) {
  return (
    <svg className="absolute inset-0 size-full" viewBox="0 0 100 100" aria-hidden="true">
      {[14, 26, 37, 47].map((r) => <circle key={r} cx="50" cy="50" r={r} fill="none" stroke="rgb(255 255 255 / 0.09)" strokeWidth="0.35" />)}
      {dashed && [13, 24.5, 35].map((r) => <circle key={r} cx="50" cy="50" r={r} fill="none" stroke={TGT} strokeOpacity="0.55" strokeWidth="0.5" strokeDasharray="2 1.6" />)}
    </svg>
  );
}

// ------------------------------------------------------------------ a typed camera model
const TYPED_TARGETS = TARGETS;

function TypedConvert({ onBack }: { onBack: () => void }) {
  const [source, setSource] = useState<ModelId>("kb");
  const [values, setValues] = useState<string[]>(() => EXAMPLES.kb.params.map(String));
  const [size, setSize] = useState<[string, string]>([String(EXAMPLES.kb.width), String(EXAMPLES.kb.height)]);
  const [target, setTarget] = useState<ModelId | null>(null);
  const [out, setOut] = useState<ModelConversion | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pick = (m: ModelId) => {
    setSource(m); setValues(EXAMPLES[m].params.map(String));
    setSize([String(EXAMPLES[m].width), String(EXAMPLES[m].height)]);
  };
  const names = MODELS[source].paramNames;

  // convert whenever the numbers or the target change (after a short pause while typing)
  useEffect(() => {
    setOut(null); setError(null);
    if (!target) return;
    const p = values.map(Number), W = Number(size[0]), H = Number(size[1]);
    if (values.some((v) => v.trim() === "") || !p.every(Number.isFinite) || !(Number.isInteger(W) && Number.isInteger(H) && W > 0 && H > 0)) {
      setError("Every number and a whole-pixel image size are needed."); return;
    }
    setBusy(true);
    const t = window.setTimeout(() => {
      try { setOut(convertModel(source, p, target, W, H)); } catch (e) { setError((e as Error).message); }
      setBusy(false);
    }, 250);
    return () => { window.clearTimeout(t); setBusy(false); };
  }, [source, values, size, target]);

  const field = (label: string, value: string, set: (v: string) => void) => (
    <label key={label} className="grid gap-1 min-w-0">
      <span className="text-xs text-s-muted font-mono">{label}</span>
      <input type="text" inputMode="decimal" value={value} onChange={(e) => set(e.target.value)} aria-label={label}
        className="w-full min-w-0 rounded-md border-[1.5px] border-s-field-line/70 bg-s-surface px-2 py-1.5 text-[15px] tnum font-mono
          focus-visible:outline-2 focus-visible:outline-s-accent" />
    </label>
  );

  const r = out?.report;
  return (
    <div className="grid gap-5">
      <div className="flex flex-wrap items-center gap-3">
        <Segmented label="Camera model" value={source} options={TARGETS} onChange={pick} />
        <Button kind="quiet" onClick={() => pick(source)}>Example numbers</Button>
        <Button kind="quiet" onClick={onBack}>Back</Button>
      </div>
      <div className="grid gap-3 grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 rounded-xl border border-s-rule bg-s-surface p-4" aria-label="Model numbers">
        {names.map((n, i) => field(n, values[i] ?? "", (v) => setValues((vs) => vs.map((x, j) => (j === i ? v : x)))))}
        {field("width px", size[0], (v) => setSize((s) => [v, s[1]]))}
        {field("height px", size[1], (v) => setSize((s) => [s[0], v]))}
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-[15px] font-semibold">{MODEL_NAME[source]}</span>
        <span className="text-s-faint" aria-hidden="true">→</span>
        <Segmented label="Convert to" value={target ?? NO_TARGET} options={TYPED_TARGETS} onChange={setTarget} />
        {busy && <span className="size-4 rounded-full border-2 border-s-accent border-r-transparent animate-spin" aria-label="converting" />}
      </div>
      {!target && <p className="text-[16px] font-semibold text-s-accent" role="status">Pick the model to convert to.</p>}
      {error && <Callout tone="bad" title="Not converted yet">{error}</Callout>}
      {out && r && target && (
        <div className="grid gap-5 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] items-start">
          <Panel className="p-2 sm:p-3">
            <ModelOverlay source={source} sp={values.map(Number)} out={out} scale={errorScale(r.p95_px)} />
            <div className="flex flex-wrap gap-4 px-2 pt-2 text-[13px] text-white/70">
              <Key color={SRC}>{MODEL_NAME[source]}</Key>
              <Key color={TGT} dashed>{MODEL_NAME[target]}</Key>
              <ScaleKey scale={errorScale(r.p95_px)} />
            </div>
          </Panel>
          <div className="grid gap-4">
            <Numbers med={r.median_px} p95={r.p95_px} mx={r.max_px} last={{ k: "Field of view", v: r.fov_covered_deg.toFixed(0), unit: "deg" }} />
            <p className="text-[15px]" data-testid="result-line">{resultLine(MODEL_NAME[target], r.median_px, r.p95_px, "points")}</p>
            <Params target={target} params={out.params} done />
            <div className="flex flex-wrap gap-2">
              <Button kind="primary" onClick={() => download(new Blob([JSON.stringify({ model: target, params: out.params, width: r.width,
                height: r.height, source_model: source, source_params: values.map(Number), report: r }, null, 2)], { type: "application/json" }), `${source}_to_${target}.json`)}>
                Download JSON
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/** The image frame with both models' rings of equal angle and each evaluated point coloured by
 *  its error. */
function ModelOverlay({ source, sp, out, scale }: { source: ModelId; sp: number[]; out: ModelConversion; scale: number }) {
  const { width: W, height: H, fov_covered_deg: fov } = out.report;
  const ref = useCanvas(W / H, (ctx, w, h) => {
    const s = Math.min(w / W, h / H), ox = (w - W * s) / 2, oy = (h - H * s) / 2;
    const X = (u: number) => ox + u * s, Y = (v: number) => oy + v * s;
    ctx.strokeStyle = "rgba(255,255,255,0.14)"; ctx.lineWidth = 1;
    ctx.strokeRect(X(0) + 0.5, Y(0) + 0.5, W * s - 1, H * s - 1);
    ctx.save(); ctx.beginPath(); ctx.rect(X(0), Y(0), W * s, H * s); ctx.clip();
    const r = Math.max(1.2, Math.min(2.2, w / 420));
    for (let i = 0; i < out.errors.length; i++) {
      const e = out.errors[i];
      ctx.fillStyle = Number.isFinite(e) ? errColor(e, scale) : "rgba(255,255,255,0.12)";
      ctx.beginPath(); ctx.arc(X(out.pixels[2 * i]), Y(out.pixels[2 * i + 1]), r, 0, 2 * Math.PI); ctx.fill();
    }
    const reach = fov / 2, step = reach > 60 ? 15 : reach > 30 ? 10 : 5;
    const draw = (pts: Float64Array) => {
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < pts.length; i += 2) {
        const u = pts[i], v = pts[i + 1];
        if (!(Number.isFinite(u) && Number.isFinite(v) && Math.abs(u - W / 2) < 3 * W && Math.abs(v - H / 2) < 3 * H)) { pen = false; continue; }
        if (pen) ctx.lineTo(X(u), Y(v)); else ctx.moveTo(X(u), Y(v));
        pen = true;
      }
      ctx.stroke();
    };
    for (let t = step; t <= reach + 1e-9; t += step) {
      ctx.setLineDash([]); ctx.strokeStyle = SRC; ctx.lineWidth = 1.6; ctx.globalAlpha = 0.85;
      draw(ring(MODELS[source], sp, t));
      ctx.setLineDash([6, 5]); ctx.strokeStyle = TGT; ctx.lineWidth = 1.8; ctx.globalAlpha = 1;
      draw(ring(MODELS[out.report.target], out.params, t));
    }
    ctx.restore();
  });
  return <canvas ref={ref} role="img" aria-label="Both models' rings of equal angle over the image, with each point coloured by its error" />;
}

function ScaleKey({ scale }: { scale: number }) {
  return (
    <span className="ml-auto inline-flex items-center gap-2" data-testid="error-scale">
      <span className="h-2 w-16 rounded-full bg-[linear-gradient(90deg,#4ed7c0,#ffc56e,#ff5d6c)]" aria-hidden="true" />
      error 0 to {short(scale)} px
    </span>
  );
}

function liveNumbers(live: Live | null, result: Conversion | null) {
  if (result) return { med: result.report.median_px, p95: result.report.p95_px, mx: result.report.max_px };
  if (live?.errors?.length) {
    const e = live.errors;
    return { med: percentile(e, 50), p95: percentile(e, 95), mx: Math.max(...e) };
  }
  return { med: undefined, p95: undefined, mx: undefined };
}


function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`rounded-xl bg-[var(--s-viewport)] shadow-[inset_0_0_0_1px_rgb(255_255_255/0.06)] min-w-0 ${className}`}>{children}</section>;
}

function Key({ color, dashed, children }: { color: string; dashed?: boolean; children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-2">
      <svg width="26" height="6" aria-hidden="true"><line x1="0" y1="3" x2="26" y2="3" stroke={color} strokeWidth="2.5" strokeDasharray={dashed ? "5 4" : undefined} /></svg>
      {children}
    </span>
  );
}

/** Teal at 0 px through amber to red at `scale` px and more (the run's own 95% level). */
function errColor(e: number, scale: number): string {
  const t = Math.min(Math.max(e / scale, 0), 1);
  const a = [78, 215, 192], b = [255, 197, 110], c = [255, 93, 108];
  const [p, q, f] = t < 0.5 ? [a, b, t * 2] : [b, c, t * 2 - 1];
  return `rgb(${p.map((v, i) => Math.round(v + (q[i] - v) * f)).join(",")})`;
}

/** A canvas that follows its box's width, at the screen's pixel density. */
function useCanvas(aspect: number, draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current?.parentElement;
    if (!el) return;
    const inner = () => {
      const cs = getComputedStyle(el);
      return Math.floor(el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight));
    };
    const ro = new ResizeObserver(() => setW(inner()));
    ro.observe(el); setW(inner());
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !w) return;
    const h = Math.round(w / aspect), dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    draw(ctx, w, h);
  });
  return ref;
}

/** The image with the source lens's rings of equal angle, the converted lens's rings over them,
 *  and every stored corner coloured by its error in the fit. */
function Overlay({ views, target, live, scale }: { views: Views; target: ModelId | null; live: Live | null; scale: number }) {
  const W = views.info.width, H = views.info.height;
  const ref = useCanvas(W / H, (ctx, w, h) => {
    const s = Math.min(w / W, h / H), ox = (w - W * s) / 2, oy = (h - H * s) / 2;
    const X = (u: number) => ox + u * s, Y = (v: number) => oy + v * s;
    ctx.strokeStyle = "rgba(255,255,255,0.14)"; ctx.lineWidth = 1;
    ctx.strokeRect(X(0) + 0.5, Y(0) + 0.5, W * s - 1, H * s - 1);
    const step = views.reach > 60 ? 15 : views.reach > 30 ? 10 : 5;
    const thetas: number[] = [];
    for (let t = step; t <= views.reach + 1e-9; t += step) thetas.push(t);
    const tgt = target ? MODELS[target] : null;
    const fitReach = live?.fov != null ? live.fov / 2 : tgt?.perspective ? 89.9 : 180;
    const drawRing = (pts: Float64Array) => {
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < pts.length; i += 2) {
        const u = pts[i], v = pts[i + 1];
        const ok = Number.isFinite(u) && Number.isFinite(v) && Math.abs(u - W / 2) < 3 * W && Math.abs(v - H / 2) < 3 * H;
        if (!ok) { pen = false; continue; }
        if (pen) ctx.lineTo(X(u), Y(v)); else ctx.moveTo(X(u), Y(v));
        pen = true;
      }
      ctx.stroke();
    };
    ctx.save();
    ctx.beginPath(); ctx.rect(X(0), Y(0), W * s, H * s); ctx.clip();
    // corners
    const err = new Float64Array(views.n).fill(NaN);
    if (live?.errors && live.sel) live.sel.forEach((i, q) => (err[i] = (live.errors as Float64Array)[q]));
    const r = Math.max(1.2, Math.min(2.4, w / 380));
    for (let i = 0; i < views.n; i++) {
      const e = err[i];
      ctx.fillStyle = Number.isFinite(e) ? errColor(e, scale) : live?.errors ? "rgba(255,255,255,0.18)" : "rgba(255,255,255,0.35)";
      ctx.beginPath(); ctx.arc(X(views.U[2 * i]), Y(views.U[2 * i + 1]), r, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = SRC; ctx.globalAlpha = 0.85; ctx.setLineDash([]);
    for (const t of thetas) drawRing(ring(views.src, views.srcParams, t));
    if (tgt && live?.params?.length) {
      ctx.strokeStyle = TGT; ctx.setLineDash([6, 5]); ctx.lineWidth = 1.8;
      for (const t of thetas) {
        ctx.globalAlpha = t <= fitReach + 1e-9 ? 1 : 0.3;
        drawRing(ring(tgt, live.params, t));
      }
    }
    if (live?.fov != null) {
      ctx.setLineDash([2, 4]); ctx.strokeStyle = "#ffffff"; ctx.globalAlpha = 0.8; ctx.lineWidth = 1.2;
      drawRing(ring(views.src, views.srcParams, live.fov / 2, 180));
    }
    ctx.restore();
    // angle labels along the source rings
    ctx.fillStyle = "rgba(255,255,255,0.55)"; ctx.font = "11px ui-sans-serif, system-ui"; ctx.globalAlpha = 1;
    const uv = new Float64Array(2);
    for (const t of thetas) {
      const a = (t * Math.PI) / 180;
      if (views.src.project(views.srcParams, Math.sin(a) * Math.SQRT1_2, -Math.sin(a) * Math.SQRT1_2, Math.cos(a), uv)
        && uv[0] > 0 && uv[0] < W && uv[1] > 0 && uv[1] < H) ctx.fillText(`${t}°`, X(uv[0]) + 3, Y(uv[1]) - 3);
    }
  });
  return <canvas ref={ref} role="img" aria-label="The source lens and the converted lens over the image, with each corner coloured by its error" />;
}

/** Error of each fitted corner against its angle off the optical axis, with the median per 5 deg. */
function ErrorByAngle({ views, live, scale }: { views: Views; live: Live | null; scale: number }) {
  const ref = useCanvas(2.3, (ctx, w, h) => {
    const L = 46, R = 8, T = 10, B = 24;
    const pw = w - L - R, ph = h - T - B;
    const xmax = Math.ceil(views.reach / 10) * 10;
    const e = live?.errors, sel = live?.sel;
    let ymax = 1;
    if (e && e.length) {
      const s = Float64Array.from(e).sort();
      ymax = Math.max(0.05, s[Math.min(s.length - 1, Math.floor(0.995 * (s.length - 1)))] * 1.15);
    }
    const nice = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];
    ymax = nice.find((v) => v >= ymax) ?? ymax;
    const X = (a: number) => L + (a / xmax) * pw, Y = (v: number) => T + ph - (Math.min(v, ymax) / ymax) * ph;
    ctx.strokeStyle = "rgba(255,255,255,0.12)"; ctx.fillStyle = "rgba(255,255,255,0.55)";
    ctx.font = "11px ui-sans-serif, system-ui"; ctx.lineWidth = 1;
    for (let a = 0; a <= xmax; a += xmax > 60 ? 30 : 10) {
      ctx.beginPath(); ctx.moveTo(X(a), T); ctx.lineTo(X(a), T + ph); ctx.stroke();
      ctx.textAlign = "center"; ctx.fillText(`${a}°`, X(a), h - 7);
    }
    for (const f of [0, 0.5, 1]) {
      ctx.beginPath(); ctx.moveTo(L, Y(f * ymax)); ctx.lineTo(L + pw, Y(f * ymax)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(short(f * ymax), L - 5, Y(f * ymax) + 4);
    }
    ctx.save(); ctx.translate(9, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("px", 0, 0); ctx.restore();
    if (live?.fov != null) {
      ctx.strokeStyle = "rgba(255,255,255,0.6)"; ctx.setLineDash([2, 4]);
      ctx.beginPath(); ctx.moveTo(X(live.fov / 2), T); ctx.lineTo(X(live.fov / 2), T + ph); ctx.stroke(); ctx.setLineDash([]);
    }
    if (!e || !sel) return;
    const bins: number[][] = [];
    sel.forEach((i, q) => {
      const a = views.angle[i];
      ctx.fillStyle = errColor(e[q], scale); ctx.globalAlpha = 0.55;
      ctx.fillRect(X(a) - 1, Y(e[q]) - 1, 2, 2);
      (bins[Math.floor(a / 5)] ??= []).push(e[q]);
    });
    ctx.globalAlpha = 1; ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.8; ctx.beginPath();
    let pen = false;
    bins.forEach((b, k) => {
      if (!b || b.length < 3) { pen = false; return; }
      b.sort((x, y) => x - y);
      const m = b[Math.floor(b.length / 2)];
      if (pen) ctx.lineTo(X(k * 5 + 2.5), Y(m)); else ctx.moveTo(X(k * 5 + 2.5), Y(m));
      pen = true;
    });
    ctx.stroke();
  });
  return <canvas ref={ref} role="img" aria-label="Error of each corner against its angle off the optical axis" />;
}

/** RMS error per iteration on a log scale; each solve starts a new segment. */
function Convergence({ trace }: { trace: Trace[] }) {
  const ref = useCanvas(4.2, (ctx, w, h) => {
    const L = 46, R = 8, T = 8, B = 18;
    const pw = w - L - R, ph = h - T - B;
    ctx.fillStyle = "rgba(255,255,255,0.55)"; ctx.font = "11px ui-sans-serif, system-ui";
    ctx.textAlign = "left"; ctx.fillText("RMS px per iteration: seed, then fit", L, h - 4);
    if (trace.length < 1) return;
    const vals = trace.map((t) => Math.max(t.rms, 1e-4));
    const lo = Math.log10(Math.min(...vals)), hi = Math.log10(Math.max(...vals));
    const span = Math.max(hi - lo, 0.3), n = Math.max(trace.length - 1, 1);
    const X = (i: number) => L + (i / n) * pw, Y = (v: number) => T + ph - ((Math.log10(v) - lo) / span) * ph;
    ctx.textAlign = "right";
    ctx.fillText(short(Math.max(...vals)), L - 5, T + 8);
    ctx.fillText(short(Math.min(...vals)), L - 5, T + ph);
    // the lens-only seed in grey, the bundle adjustment in the converted lens's colour
    ctx.lineWidth = 2;
    trace.forEach((t, i) => {
      const brk = i === 0 || t.brk || trace[i - 1].seed !== t.seed;
      if (brk) {
        if (i > 0) ctx.stroke();
        ctx.beginPath(); ctx.strokeStyle = t.seed ? "rgba(255,255,255,0.45)" : TGT; ctx.moveTo(X(i), Y(vals[i]));
      } else ctx.lineTo(X(i), Y(vals[i]));
    });
    ctx.stroke();
    ctx.fillStyle = TGT;
    ctx.beginPath(); ctx.arc(X(trace.length - 1), Y(vals[vals.length - 1]), 3, 0, 2 * Math.PI); ctx.fill();
  });
  return <canvas ref={ref} role="img" aria-label="Error per iteration" />;
}

function fmt(v: number | undefined | null, d = 3) {
  if (v == null || !Number.isFinite(v)) return "—";
  return Math.abs(v) >= 1e4 ? v.toExponential(1) : v.toFixed(d);
}
/** A short axis label. */
const short = (v: number) => (Math.abs(v) >= 1e4 ? v.toExponential(0) : `${+v.toPrecision(2)}`);

function Numbers({ med, p95, mx, last }: { med?: number; p95?: number; mx?: number; last: { k: string; v: string; unit: string } }) {
  const tile = (k: string, v: string, unit = "px") => (
    <div className="rounded-lg border border-s-rule bg-s-surface px-3 py-2.5 grid gap-0.5 min-w-0">
      <div className="text-xs text-s-faint">{k}</div>
      <div className="text-[19px] font-semibold tnum leading-tight">{v}<span className="text-xs font-normal text-s-muted ml-1">{unit}</span></div>
    </div>
  );
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2" aria-live="polite">
      {tile("Median", fmt(med))}
      {tile("95%", fmt(p95))}
      {tile("Max", fmt(mx))}
      {tile(last.k, last.v, last.unit)}
    </div>
  );
}

function Params({ target, params, done }: { target: ModelId; params: number[]; done: boolean }) {
  const names = MODELS[target].paramNames;
  const v = (x: number | undefined) => (x == null ? "—" : Math.abs(x) >= 1e5 ? x.toExponential(3) : Math.abs(x) >= 100 ? x.toFixed(2) : Math.abs(x) >= 1 ? x.toFixed(4) : x.toPrecision(4));
  return (
    <div className="rounded-lg border border-s-rule bg-s-surface p-3">
      <div className="flex items-center gap-2 mb-2">
        <span className="size-2.5 rounded-full" style={{ background: TGT }} aria-hidden="true" />
        <span className="text-[15px] font-semibold">{MODEL_NAME[target]}</span>
        {!done && <span className="ml-auto size-3.5 rounded-full border-2 border-s-accent border-r-transparent animate-spin" aria-label="fitting" />}
      </div>
      <dl className="grid grid-cols-[auto_1fr_auto_1fr] gap-x-4 gap-y-1 text-[15px]">
        {names.map((n, i) => (
          <div key={n} className="contents">
            <dt className="text-s-muted">{n}</dt>
            <dd className="tnum font-medium">{v(params[i])}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

/** The fisheye example twice: its lens.png, and a screenshot of it whose file data is gone, so
 *  only the QR codes printed on it carry the lens. Both open to the same lens. */
function SharePair({ onSample }: { onSample: (file: string) => void }) {
  const s = SAMPLES.find((x) => x.shot)!;
  const files = [
    { file: `${s.id}.png`, label: "lens.png", line: "As DS-MSP saves it: the lens is in the file and in its QR codes." },
    { file: `${s.shot}.png`, label: "Screenshot of it", line: "Resized to 70%, the file data is gone; the QR codes still carry the lens." },
  ];
  return (
    <div className="grid gap-2 rounded-lg border border-s-rule p-3 mb-3" aria-label="One lens, two files">
      <span className="text-[14px] font-semibold">{s.line}</span>
      <div className="grid grid-cols-2 gap-3">
        {files.map((f) => (
          <div key={f.file} className="grid gap-1.5 content-start">
            <img src={sampleUrl(f.file)} alt={`${f.label} of the ${s.title} example`} width={120} height={180}
              className="w-full aspect-[2/3] rounded-md bg-[var(--s-viewport)] object-contain" loading="lazy" />
            <span className="text-[14px] font-semibold">{f.label}</span>
            <span className="text-[13px] leading-snug text-s-muted">{f.line}</span>
            <span className="flex flex-wrap gap-x-3 gap-y-1">
              <a href={sampleUrl(f.file)} download={f.file}
                className="text-[14px] font-semibold text-s-accent hover:underline">Download</a>
              <button type="button" onClick={() => onSample(f.file)}
                className="text-[14px] font-semibold text-s-accent hover:underline cursor-pointer">Open it here</button>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
