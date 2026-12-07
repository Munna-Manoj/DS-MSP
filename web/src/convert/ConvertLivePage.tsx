// Convert a lens to another camera model in the browser, and watch the fit: the page reads a
// lensinfo.dsl or lens.png (or a sample), runs the converter of ./fit.ts one iteration at a time
// and draws each one: the converted model's rings of equal angle closing onto the source's, the
// corners coloured by their error, the error against the angle off axis, the convergence and
// the parameters. Nothing leaves the browser.
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { MODEL_NAME } from "../studio/LensPrint";
import { Segmented } from "../studio/setup/kit";
import { Button, Callout } from "../studio/ui";
import { convertLens, ring, type Conversion, type Progress, type Views, renderViews } from "./fit";
import { readLensFile, withConversion, type LensInfo } from "./lensinfo";
import { MODELS, modelOf, type ModelId } from "./models";

const SAMPLES = [
  { file: "one_camera_kb.dsl", label: "Fisheye", sub: "KB, 2592 x 1800" },
  { file: "synthetic_190deg_kb.dsl", label: "190 deg fisheye", sub: "KB, synthetic" },
  { file: "stereo_left_radtan.dsl", label: "Pinhole", sub: "RadTan, 1824 x 1376" },
];
const TARGETS: { id: ModelId; title: string }[] = [
  { id: "kb", title: "KB" }, { id: "ds", title: "DS" }, { id: "eucm", title: "EUCM" },
  { id: "ucm", title: "UCM" }, { id: "radtan", title: "RadTan" },
];
const SRC = "#4ed7c0"; // source lens
const TGT = "#ffc56e"; // converted lens

interface Trace { iter: number; rms: number; brk: boolean; seed: boolean }
interface Live { params: number[]; errors: Float64Array | null; sel: Int32Array | null; fov: number | null; trace: Trace[]; stage: string }

/** A query in the hash (#/convert?sample=...&to=...), for links straight to a conversion. */
function hashQuery(): URLSearchParams {
  const h = window.location.hash, i = h.indexOf("?");
  return new URLSearchParams(i >= 0 ? h.slice(i + 1) : "");
}

export function ConvertLivePage() {
  const [info, setInfo] = useState<LensInfo | null>(null);
  const [name, setName] = useState("");
  const [target, setTarget] = useState<ModelId>("ds");
  const [live, setLive] = useState<Live | null>(null);
  const [result, setResult] = useState<Conversion | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [runId, setRunId] = useState(0);
  const input = useRef<HTMLInputElement>(null);

  const [views, viewsError] = useMemo<[Views | null, string | null]>(() => {
    if (!info) return [null, null];
    try { return [renderViews(info), null]; } catch (e) { return [null, (e as Error).message]; }
  }, [info]);

  const open = useCallback((bytes: Uint8Array, label: string) => {
    try {
      const li = readLensFile(bytes);
      modelOf(li.model);
      setInfo(li); setName(label); setError(null); setResult(null); setLive(null);
      setTarget((t) => (t === li.model ? (li.model === "ds" ? "kb" : "ds") : t));
      setRunId((r) => r + 1);
    } catch (e) { setError((e as Error).message); }
  }, []);
  const openSample = useCallback((file: string) => {
    fetch(`${import.meta.env.BASE_URL}samples/${file}`)
      .then((r) => { if (!r.ok) throw new Error(`could not load the sample (${r.status})`); return r.arrayBuffer(); })
      .then((b) => open(new Uint8Array(b), file), (e: Error) => setError(e.message));
  }, [open]);
  const openFile = (f: File | undefined) => { if (f) f.arrayBuffer().then((b) => open(new Uint8Array(b), f.name)); };

  // a link may name a sample and a target
  useEffect(() => {
    const q = hashQuery(), s = q.get("sample"), to = q.get("to") as ModelId | null;
    if (to && to in MODELS) setTarget(to);
    const hit = SAMPLES.find((x) => x.file.replace(/\.dsl$/, "") === s);
    if (hit) openSample(hit.file);
  }, [openSample]);

  // run the conversion one iteration per frame
  useEffect(() => {
    if (!info) return;
    let alive = true, timer = 0;
    const g = convertLens(info, target);
    const trace: Trace[] = [];
    let last: Live = { params: [], errors: null, sel: null, fov: null, trace, stage: "seed" };
    setResult(null); setLive(null);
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

  const download = (blob: Blob, file: string) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = file; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const base = name.replace(/\.(dsl|png)$/i, "") || "lens";

  return (
    <main className="mx-auto w-full max-w-7xl px-4 sm:px-6 py-8 grid gap-6">
      <div className="grid gap-1.5">
        <h1 className="font-display text-[clamp(1.9rem,4vw,2.6rem)] leading-tight font-semibold tracking-tight">Convert a lens</h1>
        <p className="text-[16px] text-s-muted">Pick a lens and a model; the fit runs here, in your browser.</p>
      </div>

      {!info ? (
        <div className="grid justify-items-center gap-6">
          <button type="button" onClick={() => input.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); openFile(e.dataTransfer.files?.[0]); }}
            className={`relative grid place-items-center aspect-square w-[min(24rem,80vw)] rounded-full cursor-pointer
              bg-[radial-gradient(circle_at_50%_50%,#16223b_0%,var(--s-viewport)_68%)] text-white
              shadow-[0_0_0_1px_rgb(255_255_255/0.08),0_30px_80px_-40px_rgb(56_189_248/0.55)] transition
              focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-s-accent/50
              ${over ? "ring-4 ring-s-accent/60 scale-[1.01]" : ""} motion-reduce:transition-none`}>
            <svg className="absolute inset-0 size-full text-white/[0.09]" viewBox="0 0 100 100" aria-hidden="true">
              {[14, 26, 37, 47].map((r) => <circle key={r} cx="50" cy="50" r={r} fill="none" stroke="currentColor" strokeWidth="0.35" />)}
            </svg>
            <span className="relative grid gap-1 text-center px-10">
              <span className="font-display text-[clamp(1.2rem,2.4vw,1.5rem)] font-semibold">{over ? "Drop to open" : "Drop a lens here"}</span>
              <span className="text-[14px] text-white/60">lensinfo.dsl or lens.png</span>
            </span>
          </button>
          <input ref={input} type="file" className="sr-only" accept=".dsl,.png"
            onChange={(e) => { openFile(e.target.files?.[0]); e.target.value = ""; }} />
          <div className="flex flex-wrap justify-center gap-2" role="group" aria-label="Sample lenses">
            {SAMPLES.map((s) => (
              <button key={s.file} type="button" onClick={() => openSample(s.file)}
                className="grid text-left rounded-lg border-[1.5px] border-s-field-line/60 bg-s-surface px-4 py-2 cursor-pointer hover:border-s-accent hover:bg-s-accent-soft transition">
                <span className="text-[15px] font-semibold">{s.label}</span>
                <span className="text-xs text-s-muted">{s.sub}</span>
              </button>
            ))}
          </div>
          {error && <div className="w-full max-w-xl"><Callout tone="bad" title="This file did not open">{error}</Callout></div>}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-2 rounded-lg bg-s-sunken border border-s-rule px-3 py-2 text-[15px]">
              <span className="size-2.5 rounded-full" style={{ background: SRC }} aria-hidden="true" />
              <span className="font-semibold">{MODEL_NAME[info.model] ?? info.model}</span>
              <span className="text-s-muted tnum">{info.width} x {info.height} · {info.poses.length} views</span>
            </span>
            <span className="text-s-faint hidden sm:inline" aria-hidden="true">→</span>
            <Segmented label="Convert to" value={target} options={TARGETS} onChange={(t) => setTarget(t)} />
            <Button kind="quiet" onClick={() => { setInfo(null); setResult(null); setLive(null); }}>Open another</Button>
          </div>
          {(error ?? viewsError) && <Callout tone="bad" title="The conversion stopped">{error ?? viewsError}</Callout>}
          {views && (
            <div className="grid gap-5 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] items-start">
              <Panel className="p-2 sm:p-3">
                <Overlay views={views} target={target} live={live} />
                <div className="flex flex-wrap gap-4 px-2 pt-2 text-[13px] text-white/70">
                  <Key color={SRC}>{MODEL_NAME[info.model] ?? info.model}</Key>
                  <Key color={TGT} dashed>{MODEL_NAME[target]}</Key>
                  <span className="ml-auto inline-flex items-center gap-2">
                    <span className="h-2 w-16 rounded-full bg-[linear-gradient(90deg,#4ed7c0,#ffc56e,#ff5d6c)]" aria-hidden="true" />
                    error 0 to 2 px
                  </span>
                </div>
              </Panel>
              <div className="grid gap-4">
                <Numbers live={live} result={result} />
                <Panel className="p-3">
                  <ErrorByAngle views={views} live={live} />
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
            </div>
          )}
        </>
      )}
    </main>
  );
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

/** Teal at 0 px through amber to red at 2 px and more. */
function errColor(e: number): string {
  const t = Math.min(Math.max(e / 2, 0), 1);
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
function Overlay({ views, target, live }: { views: Views; target: ModelId; live: Live | null }) {
  const W = views.info.width, H = views.info.height;
  const ref = useCanvas(W / H, (ctx, w, h) => {
    const s = Math.min(w / W, h / H), ox = (w - W * s) / 2, oy = (h - H * s) / 2;
    const X = (u: number) => ox + u * s, Y = (v: number) => oy + v * s;
    ctx.strokeStyle = "rgba(255,255,255,0.14)"; ctx.lineWidth = 1;
    ctx.strokeRect(X(0) + 0.5, Y(0) + 0.5, W * s - 1, H * s - 1);
    const step = views.reach > 60 ? 15 : views.reach > 30 ? 10 : 5;
    const thetas: number[] = [];
    for (let t = step; t <= views.reach + 1e-9; t += step) thetas.push(t);
    const tgt = MODELS[target];
    const fitReach = live?.fov != null ? live.fov / 2 : tgt.perspective ? 89.9 : 180;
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
      ctx.fillStyle = Number.isFinite(e) ? errColor(e) : live?.errors ? "rgba(255,255,255,0.18)" : "rgba(255,255,255,0.35)";
      ctx.beginPath(); ctx.arc(X(views.U[2 * i]), Y(views.U[2 * i + 1]), r, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = SRC; ctx.globalAlpha = 0.85; ctx.setLineDash([]);
    for (const t of thetas) drawRing(ring(views.src, views.srcParams, t));
    if (live?.params?.length) {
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
function ErrorByAngle({ views, live }: { views: Views; live: Live | null }) {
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
      ctx.fillStyle = errColor(e[q]); ctx.globalAlpha = 0.55;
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

function Numbers({ live, result }: { live: Live | null; result: Conversion | null }) {
  let med: number | undefined, p95: number | undefined, mx: number | undefined;
  if (result) { med = result.report.median_px; p95 = result.report.p95_px; mx = result.report.max_px; }
  else if (live?.errors) {
    const s = Float64Array.from(live.errors).sort();
    const pct = (q: number) => { const p = (q / 100) * (s.length - 1), i = Math.floor(p); return i + 1 < s.length ? s[i] + (p - i) * (s[i + 1] - s[i]) : s[i]; };
    med = pct(50); p95 = pct(95); mx = s[s.length - 1];
  }
  const fov = live?.fov;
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
      {tile("Field of view", fov == null ? "all" : `${fov}`, fov == null ? "" : "deg")}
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
