import { useEffect, useRef, useState } from "react";
import { api, type BoardPreview, type Values } from "../api";
import type { Unit } from "../stage/units";
import { Button, Callout, INPUT } from "../ui";

const names = { charuco: "ChArUco", checkerboard: "Checkerboard", aprilgrid: "AprilGrid" };
type Kind = keyof typeof names;
const presets = {
  charuco: { across: 5, down: 7, size: 30 },
  checkerboard: { across: 6, down: 9, size: 20 },
  aprilgrid: { across: 4, down: 6, size: 30 },
};
const mm = (v: number) => Number(v.toFixed(4));
// AprilTag families both printed and detected alike (ds_msp.markers.APRILGRID_FAMILIES).
const FAMILIES = ["t36h11", "t25h9", "t16h5"];

function download(name: string, data: BlobPart, type: string) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export function BoardDesigner({ values, unit, cameras, dictionaries, onApply, close }: {
  values: Values; unit: Unit; cameras: number; dictionaries: string[]; onApply: (fields: Values) => void; close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  const [kind, setKind] = useState<Kind>("charuco");
  const [paper, setPaper] = useState("A4");
  const [custom, setCustom] = useState<[number, number]>([300, 400]);
  const [measured, setMeasured] = useState<{ across: number | ""; down: number | "" }>({ across: "", down: "" });
  const size = unit !== "?" && values.square_size ? mm(Number(values.square_size) * ({m:1000,cm:10,mm:1})[unit]) : 30;
  const [form, setForm] = useState({
    across: Number(values.number_x_square ?? 5), down: Number(values.number_y_square ?? 7),
    size, marker: mm(size * Number(values.length_marker ?? 0.03) / Number(values.length_square ?? 0.04)),
    spacing: 0.3, count: Number(values.number_board ?? 1),
    start: Number((values.boards_index as number[] | undefined)?.[0] ?? 0),
  });
  const [markerEdited,setMarkerEdited] = useState(false);
  const [legacy,setLegacy] = useState(values.charuco_legacy !== false);
  const [dictionary,setDictionary] = useState(String(values.charuco_dictionary || "DICT_6X6_1000"));
  const [family,setFamily] = useState(FAMILIES[0]);
  const [page,setPage] = useState(0);
  const [answer,setAnswer] = useState<{ key:string; preview?:BoardPreview; error?:string }>();
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  const coded = kind === "charuco";
  const april = kind === "aprilgrid";
  const key = JSON.stringify({ kind, paper, ...form, page, legacy,
    ...(kind === "charuco" ? { dictionary } : kind === "aprilgrid" ? { family } : {}),
    ...(paper === "custom" ? { page_mm: custom } : {}),
    ...(measured.across !== "" && measured.down !== "" ? { measured } : {}) });
  const result = answer?.key === key ? answer : null;
  const preview = result?.preview;
  useEffect(() => {
    let stale = false;
    setError("");
    const timer = window.setTimeout(() => {
      api.boardPreview(JSON.parse(key)).then(
        preview => { if (!stale) setAnswer({ key, preview }); },
        (e: Error) => { if (!stale) setAnswer({ key, error: e.message }); },
      );
    }, 180);
    return () => { stale = true; window.clearTimeout(timer); };
  }, [key]);

  function field(name: keyof typeof form, label: string, step = 1) {
    return <label className="grid gap-1 text-sm font-medium">{label}
      <input type="number" className={INPUT} min={name === "start" ? 0 : step} step={step}
        value={Number.isFinite(form[name]) ? form[name] : ""}
        onChange={e => {
          const v = e.currentTarget.valueAsNumber;
          if (name === "marker") setMarkerEdited(true);
          setForm({ ...form, [name]: v, ...(name === "size" && coded && !markerEdited ? {marker:mm(v * 0.75)} : {}) });
          if (name === "count") setPage(0);
        }} />
    </label>;
  }
  const prefix = kind + "-" + (paper === "custom" ? custom.join("x") : paper);
  async function savePDF() {
    setBusy(true);
    setError("");
    try {
      const { measured: _ignored, ...design } = JSON.parse(key);
      const { pdf } = await api.boardPDF(design);
      download(prefix + ".pdf", Uint8Array.from(atob(pdf), c => c.charCodeAt(0)), "application/pdf");
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  const [pw, ph, w, h] = preview?.layout ?? [0,0,0,0];
  return <dialog ref={dialog} onCancel={close} aria-labelledby="design-title"
    className="m-auto w-[min(940px,96vw)] max-h-[95dvh] rounded-2xl bg-s-surface text-s-text shadow-2xl backdrop:bg-black/55 overflow-y-auto">
    <header className="sticky top-0 z-10 bg-s-surface flex items-center justify-between gap-3 border-b border-s-rule px-5 py-3">
      <h2 id="design-title" className="font-bold tracking-tight text-2xl">Design a calibration board</h2>
      <Button kind="quiet" onClick={close}>Close</Button>
    </header>
    <div className="grid md:grid-cols-[1fr_1.1fr]">
      <fieldset disabled={busy} className="grid content-start gap-4 min-w-0 p-5">
        <div className="grid grid-cols-2 gap-3">
          <label className="grid gap-1 text-sm font-medium">Pattern
            <select className={INPUT} value={kind} onChange={e => {
              const k = e.target.value as Kind;
              setKind(k); setPage(0); setMarkerEdited(false); setForm({...form,...presets[k],marker:22.5});
            }}>{Object.entries(names).map(([k,v]) => <option key={k} value={k}>{v}</option>)}</select>
          </label>
          <label className="grid gap-1 text-sm font-medium">Paper
            <select className={INPUT} value={paper} onChange={e => setPaper(e.target.value)}>
              {["A5","A4","A3","A2","A1","A0","Letter"].map(p => <option key={p}>{p}</option>)}
              <option value="fit">Fit to pattern</option>
              <option value="custom">Custom size</option>
            </select>
          </label>
          {paper === "custom" && <>{([0, 1] as const).map(i =>
            <label key={i} className="grid gap-1 text-sm font-medium">{i ? "Page height (mm)" : "Page width (mm)"}
              <input type="number" className={INPUT} min={50} step={1} value={Number.isFinite(custom[i]) ? custom[i] : ""}
                onChange={e => { const v = e.currentTarget.valueAsNumber; setCustom(i ? [custom[0], v] : [v, custom[1]]); }} />
            </label>)}</>}
          {field("across", april ? "Tags across" : "Squares across")}
          {field("down", april ? "Tags down" : "Squares down")}
          {field("size", april ? "Tag side (mm)" : "Square side (mm)", 0.01)}
          {coded && field("marker","Marker side (mm)",0.01)}
          {april && field("spacing","Gap ÷ tag side",0.01)}
          {coded && <label className="grid gap-1 text-sm font-medium col-span-2">Marker dictionary
            <select className={INPUT} value={dictionary} onChange={e => setDictionary(e.target.value)}>
              {dictionaries.map(d => <option key={d} value={d}>{d === "DICT_6X6_1000" ? `${d} (MC-Calib, usual)` : d}</option>)}
            </select>
          </label>}
          {april && <label className="grid gap-1 text-sm font-medium">Tag family
            <select className={INPUT} value={family} onChange={e => setFamily(e.target.value)}>
              {FAMILIES.map(f => <option key={f} value={f}>{f === "t36h11" ? `${f} (Kalibr, usual)` : f}</option>)}
            </select>
          </label>}
        </div>
        {coded && <p className="text-sm text-s-muted">A smaller dictionary (fewer markers) tells markers apart more surely; it must hold every marker of every sheet. The sheet prints its dictionary.</p>}
        {coded && <>
          {form.marker > 0.8*form.size && <p className="text-sm text-s-warn">The white border is narrower than one marker cell. A smaller marker gives the detector more separation.</p>}
          <div className="border-t border-s-rule pt-3 grid gap-2">
            <h3 className="font-semibold">Physical boards</h3>
            <p className="text-sm text-s-muted">{cameras > 1 ? `All ${cameras} cameras can share` : "Any number of cameras can use"} one target. Add sheets only for separate panels mounted rigidly together.</p>
            <div className="grid grid-cols-2 gap-3">{field("count","Sheets")}{field("start","First board index")}</div>
            <label className="flex gap-2 items-center text-sm"><input type="checkbox" checked={legacy} onChange={e=>setLegacy(e.target.checked)} />Legacy ChArUco layout</label>
            <p className="text-sm text-s-muted">Keep this on for the default Studio layout. It changes marker placement for an even number of rows.</p>
          </div>
          <p className="text-sm text-s-muted">Each sheet gets distinct marker IDs. Applying this design replaces the current board settings with equal-size panels.</p>
        </>}
        {!coded && <p className="text-sm text-s-muted">Save the YAML for single-camera calibration in the terminal. Studio uses ChArUco for its camera and rig workflow.</p>}
        <div className="border-t border-s-rule pt-3 grid gap-2">
          <h3 className="font-semibold">Measure the print</h3>
          <p className="text-sm text-s-muted">Printers and copy shops often scale a page by a few tenths of a percent,
            and not always the same in both directions. Measure the pattern's outer edges with a steel rule.</p>
          <div className="grid grid-cols-2 gap-3">{(["across", "down"] as const).map(k =>
            <label key={k} className="grid gap-1 text-sm font-medium">{k === "across" ? "Measured width (mm)" : "Measured height (mm)"}
              <input type="number" className={INPUT} min={1} step={0.1} placeholder={preview ? String(mm(k === "across" ? preview.layout[2] : preview.layout[3])) : ""}
                value={measured[k]} onChange={e => {
                  const v = e.currentTarget.valueAsNumber;
                  setMeasured({ ...measured, [k]: Number.isFinite(v) ? v : "" });
                }} />
            </label>)}
          </div>
          {preview?.check && <Callout tone={!preview.check.usable ? "bad" : Math.abs((preview.check.scale_across + preview.check.scale_down) / 2 - 1) > 0.0005 ? "warn" : "ok"}>
            {preview.check.message}</Callout>}
        </div>
      </fieldset>
      <div className="bg-s-sunken grid gap-3 p-5 content-start min-w-0">
        {result?.error ? <p role="alert" className="text-s-bad font-medium">{result.error}</p> :
          !preview ? <p role="status">Checking print dimensions…</p> : <>
          <div className="flex flex-wrap gap-2 items-center justify-between">
            <strong>{paper === "fit" ? "Fitted page" : paper === "custom" ? "Custom page" : paper} · {mm(pw)} × {mm(ph)} mm</strong>
            {preview.ids && <select aria-label="Preview sheet" disabled={busy} className="rounded-md border border-s-rule bg-s-field p-2 text-sm" value={page} onChange={e=>setPage(Number(e.target.value))}>
              {preview.ids.map(([a,b],i)=><option key={i} value={i}>Board {form.start+i} · IDs {a}–{b}</option>)}
            </select>}
          </div>
          <figure className="grid justify-items-center gap-3">
            <img alt={names[kind] + " sheet " + (page+1)} className="max-w-full w-auto max-h-[min(38dvh,340px)] shadow-lg"
              src={"data:image/svg+xml;charset=utf-8,"+encodeURIComponent(preview.svg)} />
            <figcaption className="text-center text-sm grid gap-1">
              <b className="text-base tabular-nums">Measure {mm(w)} × {mm(h)} mm across the ink</b>
              <span>Margins · {mm((pw-w)/2)} mm sides · {mm((ph-h)/2)} mm top and bottom</span>
              <span>The sheet prints its settings above the pattern and a millimetre scale along two edges.</span>
              {april && <span>Include the small black perimeter squares.</span>}
              <span>Print at 100%. Turn off fit to page.</span>
            </figcaption>
          </figure>
          <div className="flex flex-wrap gap-2 justify-center">
            <Button busy={busy} onClick={savePDF}>PDF{coded && form.count > 1 ? ` · ${form.count} sheets` : ""}</Button>
            <Button onClick={()=>download(prefix+"-"+(page+1)+".svg",preview.svg,"image/svg+xml")}>Sheet SVG</Button>
            {(preview.rig ?? preview.settings) && <Button onClick={()=>download(prefix+".yml",(preview.rig ?? preview.settings)!,"text/yaml")}>{coded ? "Studio settings" : "Board YAML"}</Button>}
          </div>
          {preview.check?.usable && Math.abs((preview.check.scale_across + preview.check.scale_down) / 2 - 1) > 0.0005 &&
            <p className="text-sm text-center">The settings use the printed square size, {mm(preview.check.size_mm)} mm. The PDF keeps the design.</p>}
          {coded && <p className="text-sm text-center text-s-muted">To continue later, load the Studio settings file under New calibration.</p>}
          {error && <p role="alert" className="text-s-bad">{error}</p>}
          {preview.fields && <Button kind="primary" disabled={busy} onClick={()=>onApply(preview.fields!)}>Use for calibration</Button>}
        </>}
      </div>
    </div>
  </dialog>;
}
