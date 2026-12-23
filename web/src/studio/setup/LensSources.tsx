// Where each camera's starting lens comes from (ADR-0038): worked out in this calibration, a
// camera of an earlier result, or a camera in a calibration file. Studio never changes the
// "keep fixed" choice by itself: it is only offered when every camera has a starting lens.
import { useEffect, useState } from "react";
import { api, type IntrinsicsScan, type LensCatalogRun, type LensSource } from "../api";
import { camName, num, when } from "../format";
import { Breakable, Button, Callout, INPUT } from "../ui";
import { choiceCard, Explain, Part, Toggle } from "./kit";

export type Sources = Record<number, LensSource>;

export function LensSources({ n, names, sizes, sources, onChange, fixed, onFixed, onBrowse, files, problem }: {
  n: number;
  /** Each camera's photo size, to warn about a lens fitted at another size. */
  sizes: (readonly [number | null, number | null])[];
  /** The camera names the rest of the page uses (the photo folders), by camera number. */
  names?: readonly (string | null | undefined)[];
  sources: Sources; onChange: (next: Sources) => void;
  fixed: boolean; onFixed: (v: boolean) => void;
  /** Ask for a calibration file for camera ``cam``. */
  onBrowse: (cam: number) => void;
  /** Calibration files already read, by path. */
  files: Record<string, IntrinsicsScan>;
  problem: string | null;
}) {
  const [catalog, setCatalog] = useState<LensCatalogRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.lensCatalog().then((d) => setCatalog(d.results), (e: Error) => setError(e.message)); }, []);

  const label = (k: number) => names?.[k] || camName(String(k));
  const of = (k: number): LensSource => sources[k] ?? { camera: k, kind: "estimate" };
  const put = (k: number, s: LensSource) => onChange({ ...sources, [k]: s });
  const estimating = Array.from({ length: n }, (_, k) => of(k)).filter((s) => s.kind === "estimate" || !s.path).length;
  const anyGiven = estimating < n;
  const options = (catalog ?? []).flatMap((r) => r.cameras.map((c) => ({ run: r, cam: c, key: `${c.path}#${c.index}` })));

  return (
    <Part>
      <div className="grid gap-1">
        <div className="text-base font-semibold">Starting lens for each camera</div>
        <Explain>Each camera's lens can be worked out here, or start from one calibrated before: a camera of an earlier Studio result, or a camera in a calibration file (MC-Calib, Kalibr or DS-MSP).</Explain>
      </div>
      {error && <Callout tone="warn">Earlier results could not be listed: {error}</Callout>}
      <ul className="grid gap-3">
        {Array.from({ length: n }, (_, k) => {
          const s = of(k);
          const file = s.kind === "file" && s.path ? files[s.path] : undefined;
          const picked = s.via === "result"
            ? options.find((o) => o.cam.path === s.path && o.cam.index === (s.index ?? 0)) : undefined;
          const size = picked?.cam.size ?? (file ? [file.cameras.find((c) => c.index === (s.index ?? 0))?.width ?? null, file.cameras.find((c) => c.index === (s.index ?? 0))?.height ?? null] : null);
          const mine = sizes[k];
          const mismatch = size && mine && mine[0] && size[0] && (size[0] !== mine[0] || size[1] !== mine[1]);
          const mode = s.kind === "estimate" ? "estimate" : s.via === "result" ? "saved" : "file";
          return (
            <li key={k} className="rounded-xl border border-s-rule p-3.5 grid gap-2.5">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
                <b className="font-semibold w-20">{label(k)}</b>
                <div className="flex flex-wrap gap-2" role="radiogroup" aria-label={`Starting lens of ${label(k)}`}>
                  {([["estimate", "Work it out here"], ["saved", "An earlier result"], ["file", "A calibration file"]] as const).map(([id, title]) => (
                    <button key={id} type="button" role="radio" aria-checked={mode === id}
                      onClick={() => put(k, id === "estimate" ? { camera: k, kind: "estimate" }
                        : { camera: k, kind: id === "saved" ? "saved" : "file", path: "", index: 0, via: id === "saved" ? "result" : "file" })}
                      className={`px-3 py-1.5 text-[15px] ${choiceCard(mode === id)}`}>{title}</button>
                  ))}
                </div>
              </div>
              {mode === "saved" && (
                catalog == null ? <Explain>Listing earlier results…</Explain>
                  : options.length === 0 ? <Explain>There are no earlier results in the folders Studio was started with.</Explain>
                  : (
                    <select aria-label={`Earlier result for ${label(k)}`} className={INPUT}
                      value={picked ? picked.key : ""}
                      onChange={(e) => {
                        const o = options.find((x) => x.key === e.target.value);
                        if (o) put(k, { camera: k, kind: o.cam.kind, path: o.cam.path, index: o.cam.index, via: "result" });
                      }}>
                      <option value="">Choose a camera of an earlier result</option>
                      {options.map((o) => (
                        <option key={o.key} value={o.key}>
                          {`${o.run.path || o.run.name} · ${o.cam.name || camName(String(o.cam.camera))} · ${o.cam.model ?? "?"}${o.cam.size ? ` · ${o.cam.size[0]}×${o.cam.size[1]}` : ""}${o.run.median_px != null ? ` · ${num(o.run.median_px)} px` : ""} · ${when(o.run.created_utc)}`}
                        </option>
                      ))}
                    </select>
                  ))}
              {mode === "file" && (
                <div className="flex flex-wrap items-center gap-3">
                  <span className="font-studio-mono text-[13px] text-s-muted break-words flex-1 min-w-48"><Breakable text={s.path || "No file chosen yet"} /></span>
                  {file && file.cameras.length > 1 && (
                    <label className="flex items-center gap-2 text-[15px]">camera in the file
                      <select className={INPUT} value={s.index ?? 0} onChange={(e) => put(k, { ...s, index: Number(e.target.value) })}>
                        {file.cameras.map((c) => <option key={c.index} value={c.index}>{c.index}{c.model ? ` (${c.model})` : ""}</option>)}
                      </select>
                    </label>
                  )}
                  <Button onClick={() => onBrowse(k)}>{s.path ? "Choose another file" : "Choose the file"}</Button>
                </div>
              )}
              {mode !== "estimate" && !fixed && (
                <label className="flex items-center gap-2 text-[15px]">
                  <input type="checkbox" checked={s.hold === true}
                    onChange={(e) => put(k, { ...s, hold: e.target.checked || undefined })} />
                  Keep this lens fixed; the other cameras are still worked out
                </label>
              )}
              {mismatch && <Callout tone="warn">That lens was calibrated at {size![0]} × {size![1]}, but these photos are {mine![0]} × {mine![1]}.</Callout>}
            </li>
          );
        })}
      </ul>
      <div className="grid gap-1.5">
        <Toggle id="fix-given" on={fixed} onChange={(v) => onFixed(v)}>Keep every starting lens fixed</Toggle>
        {fixed && estimating > 0 && <div className="text-[15px] font-medium text-s-bad" role="alert">Keeping lenses fixed needs a starting lens for every camera. Choose one for each camera, or turn this off.</div>}
        {estimating > 0
          ? <Explain>{anyGiven ? `Available when every camera has a starting lens: ${estimating} camera${estimating === 1 ? " is" : "s are"} still worked out here, and a lens can only be kept if it is given. To keep only some lenses, tick them above.` : "Available when every camera has a starting lens."} The starting lenses are improved with these photos, except the ones kept fixed above.</Explain>
          : <Explain>{fixed ? "Only the camera positions are worked out; the lenses stay exactly as given." : "The given lenses are a starting point and are improved with these photos, except the ones kept fixed above."}</Explain>}
        {problem && <div className="text-[15px] font-medium text-s-bad" role="alert">{problem}</div>}
      </div>
    </Part>
  );
}

/** The sources to send: ``undefined`` when every camera is worked out here. */
export function sourcesPayload(sources: Sources, n: number): LensSource[] | undefined {
  const list = Array.from({ length: n }, (_, k) => sources[k] ?? { camera: k, kind: "estimate" as const });
  return list.some((s) => s.kind !== "estimate")
    ? list.map(({ via: _via, ...rest }) => rest) : undefined;
}
