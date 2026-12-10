import { useEffect, useState, type ReactNode } from "react";
import { Viewer3D } from "../components/Viewer3D";
import { FisheyeRender } from "../components/FisheyeRender";
import { FisheyeOverlay } from "../components/FisheyeImage";
import { ModelSelector } from "../components/ModelSelector";
import { Controls, PickedReadout } from "../components/Controls";
import { CAMERA_BY_ID, type CameraModel, type Params, type Vec3 } from "../lib/cameras";
import { DEFAULT_LENS, DEFAULT_MODEL_ID, LENSES, presetFor, sameAsUcm, type Lens } from "../lib/lenses";
import { BALL_START, fieldOfView, fovLabel, imageSize, ringsInFrame } from "../lib/lensView";
import { stagesFor } from "../lib/stages";
import type { Surface } from "../lib/raymap";

const SURFACES: { id: Surface; label: string; note: string }[] = [
  { id: "sphere", label: "Sphere", note: "Every direction has a place on the sphere" },
  { id: "cylinder", label: "Cylinder", note: "A panorama around the vertical axis" },
  { id: "plane", label: "Plane", note: "The pinhole image plane: rays in front of the camera" },
];

export function LearnPage() {
  const [lens, setLens] = useState<Lens>(DEFAULT_LENS);
  const [model, setModel] = useState<CameraModel>(CAMERA_BY_ID[DEFAULT_MODEL_ID]);
  const [params, setParams] = useState<Params>(() => presetFor(DEFAULT_LENS, DEFAULT_MODEL_ID));
  const [active, setActive] = useState<Vec3>(BALL_START);
  const [surfaces, setSurfaces] = useState<Surface[]>(["sphere"]);
  const [stage, setStage] = useState<number>(-1); // -1 = show everything
  const [playing, setPlaying] = useState(false);

  const stages = stagesFor(model);
  const fov = fovLabel(fieldOfView(model, params));
  const { W, H } = imageSize(params);
  const rings = ringsInFrame(model, params).map((r) => r.kind);

  const onParams = (patch: Params) => setParams((p) => ({ ...p, ...patch }));
  const selectModel = (m: CameraModel) => {
    setModel(m);
    setParams(presetFor(lens, m.id));
  };
  const selectLens = (l: Lens) => {
    setLens(l);
    setParams(presetFor(l, model.id));
  };
  const toggleSurface = (s: Surface) =>
    setSurfaces((cur) => (cur.includes(s) ? cur.filter((x) => x !== s) : [...cur, s]));

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setStage((s) => (s >= stages.length - 1 ? 0 : s + 1)), 1800);
    return () => clearInterval(id);
  }, [playing, stages.length]);

  const stepTo = (i: number) => {
    setPlaying(false);
    setStage(i);
  };

  return (
    <div className="learn-root min-h-full flex flex-col">

      <main className="mx-auto w-full max-w-7xl px-6 py-12 flex-1">
        <section className="max-w-3xl">
          <h1 className="font-display font-bold text-2xl sm:text-3xl tracking-tight">Five camera models</h1>
          <p className="mt-2 text-muted text-base sm:text-lg leading-relaxed">
            Pick a lens and a camera model, then drag the ball in the 3D scene to see the pixel it
            lands on.
          </p>
          {!__HAS_SERVER__ && (
            <p className="mt-2 text-sm text-faint">
              Nothing is calibrated on this page. To calibrate your own camera, install Studio
              with <code className="font-mono text-muted">pip install "ds-msp[ui]"</code> and follow
              the <a className="text-primary underline" href="../studio-tutorial/">Studio guide</a>.
            </p>
          )}
        </section>

        {/* lens + model rails */}
        <section className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-x-6 gap-y-5">
          <div className="lg:col-span-5">
            <h3 className="text-[11px] uppercase tracking-[0.14em] text-faint mb-3">Lens</h3>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {LENSES.map((l) => {
                const on = l.id === lens.id;
                return (
                  <button key={l.id} onClick={() => selectLens(l)} aria-pressed={on}
                    className={`rounded-lg border px-3 py-2.5 text-left transition ${on ? "border-primary bg-primary/10" : "border-line bg-panel hover:border-primary/60"}`}>
                    <div className={`text-[12px] font-medium leading-tight ${on ? "text-primary" : "text-text"}`}>{l.label}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-faint leading-snug">{l.sub}</div>
                  </button>
                );
              })}
            </div>
          </div>
          <div className="lg:col-span-7">
            <h3 className="text-[11px] uppercase tracking-[0.14em] text-faint mb-3">Camera model</h3>
            <ModelSelector selectedId={model.id} onSelect={selectModel} />
          </div>
          <p className="lg:col-span-12 -mt-2 text-[12px] text-faint">
            {model.id === lens.source
              ? `${model.name} parameters: the lens's own calibration.`
              : `${model.name} parameters: this ${CAMERA_BY_ID[lens.source].name} lens converted with ds-msp convert.`}
            {sameAsUcm(lens, model.id) && <> {sameAsUcm(lens, model.id)}</>}
          </p>
        </section>



        {/* step-through strip */}
        <section className="mt-6">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[11px] uppercase tracking-[0.14em] text-faint flex items-center gap-2">
              From a 3D point to a pixel
              {stage >= 0 && (
                <span className="font-mono text-primary normal-case tracking-normal">
                  · step 0{stage + 1}/0{stages.length}: {stages[stage].title}
                </span>
              )}
            </h3>
            <div className="flex items-center gap-2">
              <button onClick={() => setPlaying((p) => !p)}
                title="Show the steps one at a time"
                className={`font-mono text-[11px] rounded-md border px-3 py-1.5 transition ${playing ? "border-primary text-primary" : "border-line text-text hover:border-primary"}`}>
                {playing ? "pause" : "play the steps"}
              </button>
              <button onClick={() => { setPlaying(false); setStage(-1); }}
                className={`font-mono text-[11px] rounded-md border px-3 py-1.5 transition ${stage < 0 ? "border-primary text-primary" : "border-line text-muted hover:border-primary"}`}>
                show all
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-px rounded-lg overflow-hidden border border-line bg-line">
            {stages.map((s, i) => {
              const on = stage === i;
              const done = stage < 0 || stage >= i;
              return (
                <button key={i} onClick={() => stepTo(i)}
                  className={`text-left px-4 py-4 transition ${on ? "bg-primary/10" : "bg-ink-2 hover:bg-panel-2"}`}>
                  <div className={`font-mono text-xs tnum ${done ? "text-primary" : "text-faint"}`}>
                    0{i + 1}
                  </div>
                  <div className="mt-1 font-display font-bold text-sm">{s.title}</div>
                  <div className="mt-1 font-mono text-[11px] text-valid leading-snug">{s.eq}</div>
                  <div className="text-[11px] text-faint mt-1 leading-snug">{s.detail}</div>
                </button>
              );
            })}
          </div>
        </section>

        {/* demo */}
        <section className="mt-8 rounded-xl border border-line bg-ink-2 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-3">
            <h2 className="font-display font-bold">{lens.label} lens as {model.name}</h2>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="font-mono text-[11px] text-muted">{fov}</span>
              <span className="font-mono text-[11px] text-faint">
                verified vs <span className="text-valid">ds_msp</span>
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-line">
            {/* 3D scene: the viewer takes whatever height the row has, the surface bar sits under it */}
            <div className="lg:col-span-5 bg-ink relative flex flex-col">
              <PanelLabel>3D scene · drag the ball, orbit to look around</PanelLabel>
              <div className="relative flex-1 min-h-[340px] sm:min-h-[440px]">
                <div className="absolute inset-0">
                  <Viewer3D model={model} params={params} active={active}
                    onActiveChange={setActive} surfaces={surfaces} stage={stage} />
                </div>
                {stage >= 0 && (
                  <div className="absolute bottom-3 right-3 max-w-[70%] text-right pointer-events-none">
                    <div className="font-mono text-[11px] text-primary">{stages[stage].eq}</div>
                    <div className="text-[10px] text-faint leading-snug">{stages[stage].detail}</div>
                  </div>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-1.5 border-t border-line px-3 py-2.5">
                <span className="text-[11px] text-faint mr-1">Wrap the image on</span>
                {SURFACES.map((s) => {
                  const on = surfaces.includes(s.id);
                  return (
                    <button key={s.id} onClick={() => toggleSurface(s.id)} title={s.note} aria-pressed={on}
                      className={`font-mono text-[11px] rounded-md border px-2.5 py-1 transition ${on ? "border-primary bg-primary/15 text-primary" : "border-line bg-ink text-muted hover:text-text"}`}>
                      {s.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* fisheye image */}
            <div className="lg:col-span-4 bg-ink-2 relative">
              <PanelLabel>Camera image</PanelLabel>
              <div className="p-4 sm:p-5 pt-10 sm:pt-10">
                <div className="relative w-full overflow-hidden rounded-lg border border-line bg-ink"
                  style={{ aspectRatio: `${W} / ${H}` }}>
                  <FisheyeRender model={model} params={params} />
                  <FisheyeOverlay model={model} params={params} active={active} />
                </div>
                <div className="mt-3 flex flex-wrap items-center gap-4 text-[11px] text-muted">
                  {rings.includes("horizon") && <Legend color="#ffc56e" label="180° of view" />}
                  {rings.includes("limit") && <Legend color="#ff5d6c" label="model's limit" />}
                  <Legend color="#6e8bff" label="the ball" />
                </div>
                <h3 className="mt-5 mb-2 text-[11px] uppercase tracking-[0.14em] text-faint">Where the ball lands</h3>
                <PickedReadout model={model} params={params} active={active} />
              </div>
            </div>

            {/* controls */}
            <div className="relative lg:col-span-3 bg-panel">
              <PanelLabel>Lens parameters</PanelLabel>
              <div className="p-5 pt-10">
                <Controls model={model} params={params} onParams={onParams} />
              </div>
            </div>
          </div>
        </section>

        <p className="mt-6 text-sm text-faint max-w-2xl">
          Every model's <code className="font-mono text-muted">project</code> /{" "}
          <code className="font-mono text-muted">unproject</code> is a direct port of{" "}
          <code className="font-mono text-muted">ds_msp/models/*_math.py</code>, cross-checked
          against the library to ~10⁻¹² px and ~10⁻⁸ rad.
        </p>
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto max-w-7xl px-6 py-6 text-sm text-faint flex flex-wrap gap-x-6 gap-y-1">
          <span>DS-MSP — fisheye, stereo and multi-camera rig calibration.</span>
        </div>
      </footer>
    </div>
  );
}

function PanelLabel({ children }: { children: ReactNode }) {
  return (
    <div className="absolute top-0 left-0 z-10 font-mono text-[10px] uppercase tracking-[0.1em] text-faint bg-ink/70 backdrop-blur px-3 py-1.5 rounded-br-md pointer-events-none">
      {children}
    </div>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="inline-block w-2.5 h-2.5 rounded-full" style={{ background: color }} />
      <span className="font-mono tnum">{label}</span>
    </span>
  );
}
