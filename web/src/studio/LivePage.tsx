// Live capture of one camera's photos for its intrinsics (ADR-0039). The camera is read on the
// computer running Studio; the board is found in every frame with the calibration's own detector;
// the guidance comes from a provisional lens and the observability audit; Calibrate starts the
// normal one-camera rig job on the saved folder, so the result page is the same as for any photos.
import { useEffect, useMemo, useRef, useState } from "react";
import { href } from "../router";
import {
  api, ApiError, type ConfigSchema, type LiveCapability, type LiveDevice, type LiveExisting, type LiveGuidance,
  type LiveError, type LiveMode, type LiveProbe, type LiveStatus, type Values,
} from "./api";
import { FolderPicker } from "./FolderPicker";
import { num } from "./format";
import { DetectorChoice } from "./setup/DetectorChoice";
import { choiceCard, Explain, Mono, NumberBox, Part, Step, Toggle } from "./setup/kit";
import { Breakable, Button, Callout, ErrorBox, INPUT, Loading } from "./ui";

const MODELS = [
  { id: "kb", text: "Fisheye (Kannala-Brandt)" }, { id: "eucm", text: "EUCM" },
  { id: "ds", text: "Double Sphere" }, { id: "ucm", text: "UCM" }, { id: "radtan", text: "Standard (radial-tangential)" },
];
const ORDERS = [
  { id: "auto", text: "Detect from the frames" }, { id: "YUYV", text: "YUYV" }, { id: "UYVY", text: "UYVY" },
];

function defaultName(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `live_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`;
}

/** The folder name the server makes of a typed name (spaces become "_"). */
const asFolder = (name: string) => name.trim().replace(/\s+/g, "_");
const joinPath = (dir: string, name: string) => `${dir.replace(/[\\/]+$/, "")}/${asFolder(name)}`;

/** A folder field with a Browse button that opens the server-side folder picker. */
function SaveIn({ id, label, value, onChange, help }: {
  id: string; label: string; value: string; onChange: (v: string) => void; help?: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div className="grid gap-1.5">
      <label htmlFor={id} className="text-base font-semibold">{label}</label>
      <div className="flex gap-2">
        <input id={id} className={`${INPUT} min-w-0 flex-1 font-studio-mono !text-[14px]`} value={value} onChange={(e) => onChange(e.target.value)} spellCheck={false} />
        <Button onClick={() => setOpen(true)}>Browse…</Button>
      </div>
      {help && <span className="text-[14px] text-s-muted">{help}</span>}
      {open && <FolderPicker mode="folder" title={label} start={value ? `abs:${value}` : null}
        onClose={() => setOpen(false)} onPick={(path) => { setOpen(false); onChange(path); }} />}
    </div>
  );
}

/** Sizes a camera by number can be asked for (OpenCV cannot list a camera's sizes). */
const SIZES: [number, number][] = [[640, 480], [1280, 720], [1280, 960], [1920, 1080], [2592, 1944], [3840, 2160]];
/** The folder choice, shown as one more camera. */
const FOLDER: LiveDevice = { id: "folder", kind: "replay", name: "A folder of images", path: null, modes: [],
  current: null, capture: true, busy: [], profile: null };
const PLATFORM: Record<string, string> = { darwin: "macOS", win32: "Windows", cygwin: "Windows" };
const BACKEND: Record<string, string> = { AVFOUNDATION: "AVFoundation", MSMF: "Media Foundation", V4L2: "V4L2" };

const modeKey = (m: LiveMode) => `${m.fourcc} ${m.width}x${m.height}${m.fps ? ` ${m.fps}` : ""}`;
const modeText = (m: LiveMode) => `${m.fourcc} ${m.width} × ${m.height}${m.fps ? ` at ${num(m.fps, 1)} fps` : ""}`;

export function LivePage() {
  const [cap, setCap] = useState<LiveCapability | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<LiveStatus | null>(null);
  // A reloaded page finds its session again: a running one is shown at once, a stopped one
  // (not yet calibrated, say) is offered.
  useEffect(() => {
    const cur = cap?.current;
    if (!cur || !cur.running || status) return;
    api.liveStatus(cur.id).then(setStatus, () => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cap]);
  const [dismissed, setDismissed] = useState(false);
  const last = cap?.current && !cap.current.running && !dismissed ? cap.current : null;
  const reopen = (id: string) => api.liveStatus(id).then(setStatus, (e: Error) => setError(e.message));
  if (error && !cap) return <Page><ErrorBox title="Live capture is not available" detail={error} /></Page>;
  return (
    <Page wide={!!status}>
      <header className={status ? "flex flex-wrap items-baseline gap-x-4 gap-y-1" : "grid gap-2"}>
        <a href={href({ page: "new" })} className="text-[15px] font-medium text-s-accent hover:underline justify-self-start">← New calibration</a>
        <h1 className={`${status ? "text-2xl" : "text-3xl sm:text-4xl"} font-bold tracking-tight`}>Live camera</h1>
        <p className={`text-lg text-s-muted max-w-[70ch] ${status ? "hidden" : ""}`}>Photos of the board for one camera's lens, taken now. Studio finds the board in every frame,
          keeps every view that differs from the ones kept, and suggests where to hold the board next. Calibrate runs the usual calibration on the saved photos.</p>
      </header>
      <Loader onCap={setCap} onError={setError} />
      {cap && !cap.available && (
        <Callout tone="info" title="No live camera here">
          This Studio cannot capture: live capture needs a Studio that can save results.
        </Callout>
      )}
      {cap?.available && !status && last && (
        <Callout tone="info" title={`Session ${last.name} is ${last.state}`}>
          <div className="flex flex-wrap gap-3 items-center">
            <span>It was started earlier in this Studio. Open it to see its photos or calibrate them.</span>
            <Button onClick={() => void reopen(last.id)}>Open {last.name}</Button>
            <Button kind="quiet" onClick={() => setDismissed(true)}>Start a new session instead</Button>
          </div>
        </Callout>
      )}
      {cap?.available && !status && !cap.current?.running && <Setup cap={cap} onStarted={setStatus} />}
      {cap?.available && !status && cap.current?.running && <p className="text-s-muted">Reconnecting to session {cap.current.name}…</p>}
      {status && <Session first={status} onClosed={() => { setDismissed(true); setStatus(null); }} />}
    </Page>
  );
}

function Loader({ onCap, onError }: { onCap: (c: LiveCapability) => void; onError: (m: string) => void }) {
  useEffect(() => { api.liveCapability().then(onCap, (e: Error) => onError(e.message)); }, [onCap, onError]);
  return null;
}

// -- choosing the camera and the board ---------------------------------------------------
function Setup({ cap, onStarted }: { cap: LiveCapability; onStarted: (s: LiveStatus) => void }) {
  const [devices, setDevices] = useState<LiveDevice[] | null>(null);
  const [schema, setSchema] = useState<ConfigSchema | null>(null);
  const [device, setDevice] = useState<string | null>(null);
  const [mode, setMode] = useState<string>("");
  const [order, setOrder] = useState("auto");
  const [color, setColor] = useState(false);
  const [model, setModel] = useState("kb");
  const [name, setName] = useState(defaultName);
  const [label, setLabel] = useState("");
  const [saveIn, setSaveIn] = useState(cap.default_save_in ?? "");
  const [folder, setFolder] = useState("");
  const [size, setSize] = useState("");
  const [scanning, setScanning] = useState(false);
  const [scanned, setScanned] = useState(!!cap.scanned);
  const [existing, setExisting] = useState<LiveExisting | null>(null);
  const [resume, setResume] = useState(false);
  const [moved, setMoved] = useState(false);
  const [values, setValues] = useState<Values>({});
  const [probes, setProbes] = useState<Record<string, LiveProbe | "busy">>({});
  const [starting, setStarting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const load = () => api.liveDevices().then((d) => {
    setDevices(d);
    setDevice((old) => old ?? d.find((x) => x.capture !== false && !x.busy.length)?.id ?? null);
  }, (e: Error) => setProblem(e.message));
  useEffect(() => { void load(); api.schema().then(setSchema, () => undefined); }, []);

  const set = (k: string, v: unknown) => setValues((old) => { const n = { ...old }; if (v === "" || v == null) delete n[k]; else n[k] = v; return n; });
  function scan() {
    setScanning(true);
    setProblem(null);
    api.liveScan().then((d) => {
      setScanning(false); setScanned(true); setDevices(d);
      setDevice((old) => old ?? d.find((x) => x.kind === "index")?.id ?? null);
    }, (e: Error) => { setScanning(false); setProblem(e.message); });
  }
  const chosen = device === "folder" ? FOLDER : devices?.find((d) => d.id === device) ?? null;
  const chosenId = device === "folder" ? (folder.trim() ? `folder:${folder.trim()}` : null) : chosen?.id ?? null;
  const found = (devices ?? []).filter((d) => d.kind === "index").length;
  const props = schema?.properties;
  const shown = [...(devices ?? []).filter((d) => d.capture !== false), FOLDER];
  const hidden = (devices ?? []).length - shown.length;

  function probe(d: LiveDevice) {
    setProbes((o) => ({ ...o, [d.id]: "busy" }));
    api.liveProbe(d.id).then((p) => setProbes((o) => ({ ...o, [d.id]: p })),
      (e: Error) => setProbes((o) => ({ ...o, [d.id]: { ok: false, frames: 0, fps: null, mode: null, order: null, error: e.message } })));
  }

  // Whether the session folder exists already, and what it holds.
  useEffect(() => {
    setExisting(null);
    setResume(false);
    setMoved(false);
    if (!name.trim()) return;
    let on = true;
    const t = window.setTimeout(() => {
      api.liveExisting(name.trim(), saveIn.trim() || null).then((x) => on && setExisting(x), () => undefined);
    }, 250);
    return () => { on = false; window.clearTimeout(t); };
  }, [name, saveIn]);

  const prior = existing?.session ?? null;
  const elsewhere = !!(prior && chosenId && (prior.device !== chosenId || (prior.by_path ?? null) !== (chosen?.by_path ?? null)));
  const otherLabel = !!(prior && prior.camera_label && label.trim() && prior.camera_label !== label.trim().replace(/\s+/g, " "));
  const blocked = !!existing?.exists && (!resume || !prior || otherLabel || (elsewhere && !moved));
  const target = existing?.folder ?? (saveIn.trim() && name.trim() ? joinPath(saveIn.trim(), name) : null);

  function start() {
    if (!chosen) return;
    setStarting(true);
    setProblem(null);
    const m = chosen.modes.find((x) => modeKey(x) === mode);
    const extra = chosen.kind === "index" ? { size: size ? size.split("x").map(Number) : null }
      : device === "folder" ? { folder: folder.trim() } : {};
    api.liveStart({ ...extra, device: chosen.id, name, camera_label: label, save_in: saveIn.trim() || null,
      resume: !!existing?.exists && resume, confirm_moved: moved,
      values, model, pixel_order: order, color, mode: m ?? null, auto: true }).then(
      (s) => { setStarting(false); onStarted(s); },
      (e: Error) => { setStarting(false); setProblem(e.message); },
    );
  }

  const sized = values.square_size != null;
  return (
    <div className="grid gap-6">
      <Step n={1} of={3} title="Camera" lead="On the computer running Studio." state={chosen ? "done" : "todo"}>
        {!devices && <Loading what="cameras" />}
        {cap.v4l2_platform === false && (
          <Explain>Cameras by device path (<Mono>/dev/videoN</Mono>, V4L2) are listed on Linux only; this Studio runs on {PLATFORM[cap.platform ?? ""] ?? cap.platform}. Find cameras by number instead.</Explain>
        )}
        {cap.v4l2_platform && !cap.v4l2 && <Explain>This computer's OpenCV has no V4L2 support, so cameras are not listed by device path. Find cameras by number instead.</Explain>}
        <div className="grid gap-3" role="radiogroup" aria-label="Camera">
          {shown.map((d) => {
            const busy = d.busy.length > 0 || !!d.in_session;
            const p = probes[d.id] ?? d.probe ?? null;
            return (
              <div key={d.id} className={`p-4 grid gap-1.5 ${choiceCard(device === d.id)} ${busy ? "opacity-60 cursor-not-allowed" : ""}`}
                role="radio" aria-checked={device === d.id} aria-disabled={busy} tabIndex={busy ? -1 : 0}
                onClick={() => { if (!busy) { setDevice(d.id); setMode(""); } }}
                onKeyDown={(e) => { if (!busy && (e.key === " " || e.key === "Enter")) { e.preventDefault(); setDevice(d.id); } }}>
                <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                  <span className="text-base font-semibold">{d.name}</span>
                  {d.path && <Mono>{d.path}</Mono>}
                  {d.kind === "replay" && d.id !== "folder" && <span className="text-[14px] text-s-muted">a folder of {d.images} images played as a camera</span>}
                  {d.id === "folder" && <span className="text-[14px] text-s-muted">played as a camera, each image held for a moment</span>}
                  {d.kind === "index" && d.current && <span className="text-[14px] text-s-muted">{d.current.width} × {d.current.height} when found{d.backend ? `, through ${BACKEND[d.backend] ?? d.backend}` : ""}</span>}
                  {busy && <span className="text-[14px] font-medium text-s-warn">in use{d.busy.length ? ` by process ${d.busy.join(", ")}` : " by this session"}</span>}
                </div>
                {d.current && d.kind === "v4l2" && <div className="text-[14px] text-s-muted">Now set to {modeText(d.current)}</div>}
                {d.profile?.pixel_order && <div className="text-[14px] text-s-muted">Local profile: pixel order {d.profile.pixel_order}{d.profile.note ? ` (${d.profile.note})` : ""}</div>}
                {d.kind === "v4l2" && !busy && (
                  <div className="flex flex-wrap items-center gap-3 text-[14px]">
                    <Button kind="quiet" className="!min-h-8 !px-0" busy={p === "busy"} onClick={(e) => { e.stopPropagation(); probe(d); }}>Test for frames</Button>
                    {p && p !== "busy" && (p.ok
                      ? <span className="text-s-ok">{p.frames} frames{p.fps ? `, ${num(p.fps, 1)} fps` : ""}{p.mode ? `, ${modeText(p.mode)}` : ""}{p.order?.order ? `, pixel order ${p.order.order} (${p.order.how}${p.order.confidence ? `, margin ${num(p.order.confidence, 1)}` : ""})` : ""}{p.suspect?.suspect ? " — the image looks like the wrong pixel order" : ""}</span>
                      : <span className="text-s-bad">No frames{p.error ? `: ${p.error}` : ""}</span>)}
                  </div>
                )}
              </div>
            );
          })}
        </div>
        {cap.index && (
          <div className="flex flex-wrap items-center gap-3">
            <Button busy={scanning} onClick={scan}>{scanned ? "Find cameras by number again" : "Find cameras by number"}</Button>
            <span className="text-[14px] text-s-muted max-w-[60ch]">
              {scanned && !scanning && found === 0 ? "No camera numbered 0 to 5 sent a frame. Check it is connected and that the program running Studio may use the camera. "
                : ""}Opens cameras 0 to 5 one at a time for a moment. The system may ask for camera permission.
            </span>
          </div>
        )}
        {device === "folder" && (
          <SaveIn id="live-folder" label="Folder of images" value={folder} onChange={setFolder}
            help="A folder under the folders Studio was started with. Its images are played in name order." />
        )}
        {chosen?.kind === "index" && (
          <div className="grid gap-4 sm:grid-cols-3">
            <label className="grid gap-1.5 text-base font-semibold">Size
              <select className={INPUT} value={size} onChange={(e) => setSize(e.target.value)}>
                <option value="">As the camera gives it{chosen.current ? ` (${chosen.current.width} × ${chosen.current.height})` : ""}</option>
                {SIZES.map(([w, h]) => <option key={`${w}x${h}`} value={`${w}x${h}`}>{w} × {h}</option>)}
              </select>
              <span className="text-[14px] font-normal text-s-muted">A size the camera does not send stops with a message; the camera's largest size calibrates best.</span>
            </label>
            <div className="grid gap-1.5 content-start">
              <span className="text-base font-semibold">Saved photos</span>
              <Toggle id="live-color-index" on={color} onChange={setColor}>In colour</Toggle>
            </div>
          </div>
        )}
        {hidden > 0 && <Explain>{hidden} other video node{hidden === 1 ? " does" : "s do"} not capture video (metadata or output) and {hidden === 1 ? "is" : "are"} not listed.</Explain>}
        {chosen?.kind === "v4l2" && (
          <div className="grid gap-4 sm:grid-cols-3">
            <label className="grid gap-1.5 text-base font-semibold">Mode
              <select className={INPUT} value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="">As it is now{chosen.current ? ` (${modeText(chosen.current)})` : ""}</option>
                {chosen.modes.map((m) => <option key={modeKey(m)} value={modeKey(m)}>{modeText(m)}</option>)}
              </select>
            </label>
            <label className="grid gap-1.5 text-base font-semibold">Pixel order (YUYV / UYVY frames)
              <select className={INPUT} value={order} onChange={(e) => setOrder(e.target.value)}>
                {ORDERS.map((o) => <option key={o.id} value={o.id}>{o.text}</option>)}
              </select>
              <span className="text-[14px] font-normal text-s-muted">Some capture drivers report one byte order and send the other. Detection reads it from the picture; choose one only if it is wrong.</span>
            </label>
            <div className="grid gap-1.5 content-start">
              <span className="text-base font-semibold">Saved photos</span>
              <Toggle id="live-color" on={color} onChange={setColor}>In colour</Toggle>
              <span className="text-[14px] text-s-muted">Off: the brightness the board is found in, as 8-bit grey.</span>
            </div>
          </div>
        )}
        {cap.v4l2 && <div className="text-[14px] text-s-muted">
          {cap.profiles?.error ? <span className="text-s-bad">Capture profiles: {cap.profiles.error}</span>
            : `Capture profiles: ${cap.profiles?.count ?? 0} in ${cap.profiles?.file ?? "capture_profiles.json"}`}
          {" "}<Button kind="quiet" className="!min-h-8 !px-2" onClick={() => void load()}>Look again for cameras</Button>
        </div>}
      </Step>

      <Step n={2} of={3} title="Board" lead="The printed ChArUco board, as for any calibration." state={sized ? "done" : "todo"}>
        <div className="flex flex-wrap gap-x-8 gap-y-4">
          <label className="grid gap-1.5 text-base font-semibold">Squares across
            <NumberBox id="live-nx" value={values.number_x_square} fallback={Number(props?.number_x_square.default ?? 5)} decimal={false} width="w-28" onChange={(v) => set("number_x_square", v)} />
          </label>
          <label className="grid gap-1.5 text-base font-semibold">Squares down
            <NumberBox id="live-ny" value={values.number_y_square} fallback={Number(props?.number_y_square.default ?? 5)} decimal={false} width="w-28" onChange={(v) => set("number_y_square", v)} />
          </label>
          <label className="grid gap-1.5 text-base font-semibold">Size of one square
            <NumberBox id="live-size" value={values.square_size} fallback={null} onChange={(v) => set("square_size", v)} />
          </label>
          <label className="grid gap-1.5 text-base font-semibold">Marker width / square width
            <NumberBox id="live-ratio" value={values.length_marker != null && values.length_square != null ? Number(values.length_marker) / Number(values.length_square) : undefined}
              fallback={Number(props?.length_marker.default ?? 0.03) / Number(props?.length_square.default ?? 0.04)} width="w-28"
              onChange={(v) => { if (v === "") { set("length_square", ""); set("length_marker", ""); } else { set("length_square", 1); set("length_marker", v); } }} />
          </label>
        </div>
        {props?.charuco_detector && <DetectorChoice value={String(values.charuco_detector ?? props.charuco_detector.default ?? "refined")} onChange={(v) => set("charuco_detector", v)} cameras={1} problem={null} />}
        {props?.charuco_legacy && (
          <Toggle id="live-legacy" on={values.charuco_legacy != null ? values.charuco_legacy === true : props.charuco_legacy.default === true}
            onChange={(v) => set("charuco_legacy", v)}>Board made with OpenCV before 4.7</Toggle>
        )}
      </Step>

      <Step n={3} of={3} title="Camera label, folder and start" lead="The label says which camera this is: the device path does not, as another camera can get it after a restart or replug." state={name && label.trim() ? "done" : "todo"}>
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="grid gap-1.5 text-base font-semibold">Camera label
            <input className={INPUT} value={label} onChange={(e) => setLabel(e.target.value)} placeholder="The name written on the camera" maxLength={80} />
            <span className="text-[14px] font-normal text-s-muted">Saved with every photo session and with the calibration result.</span>
          </label>
          <label className="grid gap-1.5 text-base font-semibold">Session name
            <input className={INPUT} value={name} onChange={(e) => setName(e.target.value)} list="live-sessions" />
            <datalist id="live-sessions">{cap.sessions.filter((s) => s.save_in === saveIn).map((s) => <option key={s.folder} value={s.name}>{s.frames} photos{s.camera_label ? `, ${s.camera_label}` : ""}</option>)}</datalist>
          </label>
          <div className="sm:col-span-2">
            <SaveIn id="live-save-in" label="Save in" value={saveIn} onChange={setSaveIn}
              help="An existing folder. Each session gets its own folder inside it, named as above." />
          </div>
          <label className="grid gap-1.5 text-base font-semibold">Lens type
            <select className={INPUT} value={model} onChange={(e) => setModel(e.target.value)}>
              {MODELS.map((m) => <option key={m.id} value={m.id}>{m.text}</option>)}
            </select>
            <span className="text-[14px] font-normal text-s-muted">The guidance fits a quick fisheye lens either way.</span>
          </label>
        </div>
        {target && <div className="text-[15px]">Photos will be written to <Mono>{target}/frames</Mono></div>}
        {existing?.exists && existing.problem && <Callout tone="bad" title="This folder is taken">{existing.problem} Pick another name or folder.</Callout>}
        {existing?.exists && prior && (
          <Callout tone={resume ? "info" : "warn"} title={`A capture named ${prior.name} already exists here`}>
            <div className="grid gap-2">
              <span>{prior.frames} photos{prior.image_size ? `, ${prior.image_size[0]} × ${prior.image_size[1]}` : ""}, camera {prior.camera_label ? <b>{prior.camera_label}</b> : "without a label"}
                {prior.device ? <> from <Mono>{prior.device}</Mono></> : null}{prior.by_path ? <> on port <Mono>{prior.by_path}</Mono></> : null}.
                {" "}Pick another name to start a new capture, or continue this one with the same camera.</span>
              <Toggle id="live-resume" on={resume} onChange={setResume}>Continue this session</Toggle>
              {resume && otherLabel && <span className="text-s-bad">It was taken with the camera labelled {prior.camera_label}; only that camera can continue it.</span>}
              {resume && elsewhere && (
                <Toggle id="live-moved" on={moved} onChange={setMoved}>
                  It is the same camera on another device or port (now <Mono>{chosen?.id}</Mono>{chosen?.by_path ? <> on <Mono>{chosen.by_path}</Mono></> : null})
                </Toggle>
              )}
            </div>
          </Callout>
        )}
        {problem && <Callout tone="bad" title="Not started">{problem}</Callout>}
        {!sized && <div className="text-[15px] font-medium text-s-accent">Enter the size of one square.</div>}
        <Button kind="primary" className="min-h-14 !text-lg justify-self-start" disabled={!chosen || (device === "folder" && !folder.trim()) || !sized || !name.trim() || !label.trim() || !saveIn.trim() || blocked} busy={starting} onClick={start}>{existing?.exists && resume ? "Continue the session" : "Start the camera"}</Button>
      </Step>
    </div>
  );
}

// -- the running session -----------------------------------------------------------------
function Session({ first, onClosed }: { first: LiveStatus; onClosed: () => void }) {
  const [st, setSt] = useState<LiveStatus>(first);
  const [busy, setBusy] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [calName, setCalName] = useState(`${first.name}_calib`);
  const [calModel, setCalModel] = useState(first.model);
  const [calIn, setCalIn] = useState(first.save_in);
  const live = st.state === "running" || st.state === "starting";
  const seq = useRef(0);
  seq.current = st.stats.preview_seq;

  useEffect(() => {
    if (!live) return;
    let on = true;
    const t = window.setInterval(() => {
      api.liveStatus(st.id).then((s) => on && setSt(s), () => undefined);
    }, 500);
    return () => { on = false; window.clearInterval(t); };
  }, [st.id, live]);

  const act = (what: string, p: Promise<LiveStatus>) => {
    setBusy(what);
    setNote(null);
    p.then((s) => { setSt(s); setBusy(null); }, (e: Error) => { setBusy(null); setNote(e.message); });
  };

  function calibrate() {
    setBusy("calibrate");
    setNote(null);
    // the photos the button counts: a view auto-kept after this click is not calibrated
    api.liveCalibrate(st.id, calName, calModel, calIn.trim() || null, st.frames.map((f) => f.name)).then(
      (job) => { window.location.hash = href({ page: "job", id: job.id }); },
      (e: Error) => { setBusy(null); setNote(e instanceof ApiError && e.problems.length ? `${e.message} ${e.problems.map((p) => `${p.key} ${p.message}`).join("; ")}` : e.message); },
    );
  }

  const g = st.guidance;
  const cur = st.current;
  const order = st.pixel_order;
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_24rem] items-start">
      <div className="grid gap-4 min-w-0">
        {/* The live view and where corners were seen, side by side on wide screens. */}
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_26rem] items-start">
        <div className="relative rounded-xl overflow-hidden border border-s-rule bg-black w-fit max-w-full justify-self-center">
          {live && st.stats.frames > 0
            ? <img src={api.liveStreamUrl(st.id)} alt="Live view with the corners found" className="block max-w-full max-h-[70vh] w-auto h-auto" />
            : !live && st.stats.preview_seq > 0
            ? <img src={api.livePreviewUrl(st.id, st.stats.preview_seq)} alt="Last live view" className="block max-w-full max-h-[70vh] w-auto h-auto" />
            : <div className="aspect-[4/3] w-[min(100%,48rem)] grid place-items-center text-white/70">Waiting for the first frame…</div>}
          {g && st.size && <TargetBox g={g} />}
          <div className="absolute left-2 top-2 flex flex-wrap gap-2 text-[13px] font-medium">
            <Chip tone={cur && cur.corners >= st.min_capture ? "ok" : "warn"}>{cur ? `${cur.corners} corners` : "no frame"}</Chip>
            {cur && cur.corners > 0 && <Chip tone={cur.steady ? "ok" : "warn"}>{cur.steady ? "still" : "moving"}</Chip>}
            {cur?.why_not && <Chip tone="plain">Not kept: {cur.why_not}</Chip>}
            {cur?.adds?.length ? <Chip tone="ok">Would keep: {cur.adds.join(", ")}</Chip> : null}
          </div>
        </div>
        <div className="grid gap-4 min-w-0">
          {g && <Callout tone={g.ready ? "ok" : "info"} title={g.ready ? "Enough views by every measure here" : "Suggested next view"}>
            {g.next.text} <span className="text-s-muted">Any view that adds something is kept; the suggestion is just the fastest way to finish.</span>
          </Callout>}
          {g && <Coverage g={g} />}
        </div>
        </div>
        <Part>
          <div className="flex flex-wrap items-baseline gap-3">
            <div className="text-base font-semibold mr-auto">Saved photos ({st.frames.length}{st.keep_rule ? ` of ${st.keep_rule.max_frames} kept by itself` : ""})</div>
            <span className="text-[14px] text-s-muted">in <Mono>{st.folder}/frames</Mono></span>
          </div>
          <Explain>Kept by itself: any view with {st.keep_rule?.min_corners ?? 10} or more corners that differs from every kept one in position, size, tilt or in-plane angle, or reaches new parts of the image, up to {st.keep_rule?.max_frames ?? 60} views (more by hand). The suggestion is just the fastest way to finish.</Explain>
          {st.keep_rule && <div className="text-[14px] text-s-muted">Variety so far: {st.keep_rule.progress.checks.map((c) => <span key={c.label} className={`mr-3 ${c.complete ? "text-s-ok" : ""}`}>{c.complete ? "✓" : "·"} {c.label.toLowerCase()}</span>)}</div>}
          <ul className="flex gap-3 overflow-x-auto pb-2" aria-label="Saved photos">
            {[...st.frames].reverse().map((f) => (
              <li key={f.name} className="shrink-0 grid gap-1 w-36">
                <img src={api.liveFrameUrl(st.id, f.name)} alt={f.name} className="rounded-md border border-s-rule w-36 h-auto" loading="lazy" />
                <div className="flex items-center gap-1 text-[13px]">
                  <span className="font-studio-mono">{f.name}</span>
                  <span className="text-s-muted">{f.corners}{f.auto ? "" : " · by hand"}</span>
                  <button type="button" aria-label={`Delete ${f.name}`} className="ml-auto size-7 rounded-full text-s-bad hover:bg-s-bad-soft cursor-pointer"
                    onClick={() => act(`delete:${f.name}`, api.liveDelete(st.id, f.name))}>×</button>
                </div>
                {f.reasons && f.reasons.length > 0 && <div className="text-[12px] text-s-ok" title={f.reasons.join("; ")}>{f.reasons.join("; ")}</div>}
                {f.geometry && <div className="text-[12px] text-s-muted">tilt {num(f.geometry.tilt_deg, 0)}°{f.geometry.nearer ? `, ${f.geometry.nearer} nearer` : ""}</div>}
              </li>
            ))}
          </ul>
        </Part>
      </div>

      <aside className="grid gap-4 lg:sticky lg:top-4 min-w-0">
        <Part>
          <div className="flex items-center gap-3">
            <span className={`size-3 rounded-full ${live ? "bg-s-ok animate-pulse" : "bg-s-faint"}`} aria-hidden="true" />
            <span className="text-base font-semibold">{live ? "Camera running" : "Camera stopped"}</span>
          </div>
          {st.error && <Callout tone={live ? "warn" : "info"}>{st.error}</Callout>}
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[14px]">
            <span className="text-s-muted">Frame rate</span><span className="tnum">{st.stats.fps ? `${num(st.stats.fps, 1)} fps` : "—"}</span>
            <span className="text-s-muted">Dropped</span><span className="tnum">{st.stats.dropped}</span>
            <span className="text-s-muted">Preview delay</span><span className="tnum">{st.stats.latency_ms != null ? `${num(st.stats.latency_ms, 0)} ms` : "—"}</span>
            <span className="text-s-muted">Image</span><span className="tnum">{st.size ? `${st.size[0]} × ${st.size[1]}` : "—"}</span>
            <span className="text-s-muted">Camera</span><span className="break-words">{st.camera.label ?? "—"}</span>
            {st.camera.by_path && <><span className="text-s-muted">Port</span><span className="break-words font-studio-mono text-[13px]"><Breakable text={st.camera.by_path} /></span></>}
            <span className="text-s-muted">Detector</span><span>{st.detector}</span>
            {order?.order && <><span className="text-s-muted">Pixel order</span><span>{order.order} <span className="text-s-muted">({order.pending ? "checking…" : order.how}{order.confidence ? `, margin ${num(order.confidence, 1)}` : ""})</span></span></>}
          </div>
          {Array.isArray(st.source.left_out) && st.source.left_out.length > 0 && (
            <Explain>{(st.source.left_out as string[]).join(" ")}</Explain>
          )}
          {st.pixel_check?.suspect && <Callout tone="warn" title="The picture looks like the wrong pixel order">Its columns alternate the way colour bytes read as brightness do. Stop, and start again with the other pixel order.</Callout>}
          {order && live && <Button kind="quiet" className="justify-self-start !px-0" busy={busy === "recheck"} onClick={() => act("recheck", api.liveRecheck(st.id))}>Detect the pixel order again</Button>}
          {live && (
            <div className="flex flex-wrap items-center gap-3">
              <Toggle id="live-auto" on={st.auto} onChange={(v) => act("auto", api.liveAuto(st.id, v))}>Keep every new view by itself</Toggle>
              <Button kind="primary" busy={busy === "capture"} onClick={() => act("capture", api.liveCapture(st.id).then((r) => r.status))}>Save this view</Button>
              <Button kind="danger" busy={busy === "stop"} onClick={() => act("stop", api.liveStop(st.id))}>Stop the camera</Button>
            </div>
          )}
          {!live && <Button onClick={onClosed} className="justify-self-start">Start another session</Button>}
          {note && <Callout tone="bad">{note}</Callout>}
        </Part>
        <LiveErrorPanel le={st.live_error ?? null} saved={st.frames.length} fitting={st.fitting} bg={st.background ?? null} />
        {g && <Checks g={g} lens={st.lens} />}
        <Part>
          <div className="text-base font-semibold">Calibrate</div>
          <Explain>Stops the camera and runs the usual one-camera calibration on the saved photos, with the same board and detector. The result opens like any other.</Explain>
          <label className="grid gap-1.5 text-[15px] font-semibold">Result name
            <input className={INPUT} value={calName} onChange={(e) => setCalName(e.target.value)} />
          </label>
          <SaveIn id="live-cal-in" label="Save the result in" value={calIn} onChange={setCalIn} />
          {calIn.trim() && calName.trim() && <div className="text-[14px]">Result folder: <Mono>{joinPath(calIn.trim(), calName)}</Mono> (a new folder; an existing one is never replaced)</div>}
          <label className="grid gap-1.5 text-[15px] font-semibold">Lens type
            <select className={INPUT} value={calModel} onChange={(e) => setCalModel(e.target.value)}>
              {MODELS.map((m) => <option key={m.id} value={m.id}>{m.text}</option>)}
            </select>
          </label>
          <Button kind={g?.ready ? "primary" : "secondary"} disabled={st.frames.length < 3 || !calName.trim() || !calIn.trim()} busy={busy === "calibrate"} onClick={calibrate}>
            Calibrate {st.frames.length} photos
          </Button>
          {!g?.ready && st.frames.length >= 3 && <Explain>The checks above are not all met yet; the result will say what is weak.</Explain>}
        </Part>
      </aside>
    </div>
  );
}

const FALLBACK_LE = { ok_px: 1, bad_px: 3 } as LiveError;

/** Colour of an error in px, with the thresholds the preview uses. */
function errTone(v: number | null | undefined, le: LiveError): string {
  if (v == null) return "";
  return v < le.ok_px ? "text-s-ok" : v <= le.bad_px ? "text-s-warn" : "text-s-bad";
}

function Px({ v, le }: { v: number | null | undefined; le: LiveError }) {
  return <span className={`tnum font-semibold ${errTone(v, le)}`}>{num(v)}</span>;
}

/** How well the provisional lens explains the newest frame and the frames that were not saved. */
function LiveErrorPanel({ le, saved, fitting, bg }: { le: LiveError | null; saved: number; fitting: boolean; bg: LiveStatus["background"] | null }) {
  const f = le?.this_frame ?? null;
  const w = le?.held_out;
  const last = bg?.last ?? null;
  return (
    <Part>
      <div className="flex items-baseline gap-2">
        <div className="text-base font-semibold mr-auto">Lens check on new frames</div>
        {le?.fit != null && <span className="text-[13px] text-s-muted">{le.rough ? `rough lens from ${le.fit_views} view${le.fit_views === 1 ? "" : "s"}` : `calibration #${le.fit} on ${le.fit_views} views`}</span>}
      </div>
      <div className="text-[14px] grid gap-0.5">
        {last
          ? <span>Lens from calibration #{last.run} on {last.views} views, <Px v={last.median_px} le={le ?? FALLBACK_LE} /> / <Px v={last.p95_px} le={le ?? FALLBACK_LE} /> px median / p95, finished {new Date(last.finished_utc).toLocaleTimeString()} (took {num(last.seconds, 1)} s)</span>
          : <span className="text-s-muted">{saved > 0 ? "Rough lens until the first background calibration" : "A rough lens and the board pose come with the first kept view"}; the calibration runs from {bg?.min_views ?? 4} views, again every {bg?.every ?? 3} new ones.</span>}
        {bg?.running && <span className="text-s-accent">Calibration #{bg.running.run} on {bg.running.views} views running ({num(bg.running.seconds, 0)} s)…</span>}
        {bg?.error && <span className="text-s-bad">{bg.error}</span>}
      </div>
      {!le || le.fit == null ? (
        <Explain>{fitting ? "Fitting a rough lens…" : "Each new frame is checked against the lens once there is one."}</Explain>
      ) : (
        <>
          <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-[14px] items-baseline">
            <span className="text-s-muted">This frame</span>
            {f ? (
              <span className="grid gap-0.5">
                <span><Px v={f.median_px} le={le} /> / <Px v={f.p95_px} le={le} /> px <span className="text-s-muted">median / p95, {f.n} corners</span></span>
                <span className="text-[13px] text-s-muted">
                  centre {f.centre && f.centre.n ? <><Px v={f.centre.median_px} le={le} /> / <Px v={f.centre.p95_px} le={le} /></> : "—"}
                  {" · "}edge {f.edge && f.edge.n ? <><Px v={f.edge.median_px} le={le} /> / <Px v={f.edge.p95_px} le={le} /> ({f.edge.n})</> : "none"}
                </span>
                {f.in_sample && <span className="text-[13px] text-s-muted">saved: part of the next fit, not counted below</span>}
                {!f.in_sample && f.repeat && <span className="text-[13px] text-s-muted">repeats a saved view, not counted below</span>}
              </span>
            ) : <span className="text-s-muted">needs 6 corners and a pose</span>}
            <span className="text-s-muted">Unseen frames, last {num(w?.window_s ?? 3, 0)} s</span>
            <span>{w && w.frames ? <><Px v={w.median_px} le={le} /> / <Px v={w.p95_px} le={le} /> px <span className="text-s-muted">{w.frames} frames</span></> : <span className="text-s-muted">none yet</span>}</span>
            <span className="text-s-muted">Distance</span>
            <span className="tnum">{f ? `${num(f.pose.distance_m, 2)} m` : "—"}</span>
            <span className="text-s-muted">Tilt</span>
            <span className="tnum">{f ? `${num(f.pose.tilt_deg, 0)}°${f.pose.nearer ? `, ${f.pose.nearer} edge nearer` : ""}` : "—"}</span>
          </div>
          <FitTrend le={le} />
        </>
      )}
      <Explain className="!text-[14px]">Low error means the lens and pose agree with the board; on a near face-on board a small focal error hides in the distance, so tilted views are the real test.</Explain>
    </Part>
  );
}

/** Held-out median and p95 per lens-fit version: a sparkline and the last few fits. */
function FitTrend({ le }: { le: LiveError }) {
  const rows = le.history.filter((h) => h.samples > 0 && h.held_out_median_px != null);
  if (!rows.length) return <Explain className="!text-[14px]">The trend per lens fit starts once unsaved frames are checked.</Explain>;
  const top = Math.max(le.ok_px, ...rows.map((h) => h.held_out_p95_px ?? 0)) * 1.1;
  const x = (i: number) => (rows.length === 1 ? 50 : 4 + (92 * i) / (rows.length - 1));
  const y = (v: number) => 34 - (30 * v) / top;
  const line = (k: "held_out_median_px" | "held_out_p95_px") => rows.map((h, i) => `${x(i)},${y(h[k] ?? 0)}`).join(" ");
  return (
    <div className="grid gap-2">
      <div className="text-[14px] font-semibold">Unseen-frame error per lens fit</div>
      <svg viewBox="0 0 100 38" className="w-full h-20 rounded-md border border-s-rule bg-s-sunken" role="img"
        aria-label="Held-out median and 95th percentile error per lens fit">
        <line x1="0" x2="100" y1={y(le.ok_px)} y2={y(le.ok_px)} className="text-s-ok" stroke="currentColor" strokeOpacity="0.5" strokeDasharray="2 2" strokeWidth="0.4" />
        <polyline points={line("held_out_p95_px")} fill="none" className="text-s-muted" stroke="currentColor" strokeWidth="0.8" strokeDasharray="2 1.5" />
        <polyline points={line("held_out_median_px")} fill="none" className="text-s-accent" stroke="currentColor" strokeWidth="1.2" />
        {rows.map((h, i) => <circle key={h.fit} cx={x(i)} cy={y(h.held_out_median_px ?? 0)} r="1.3" className="text-s-accent" fill="currentColor" />)}
      </svg>
      <div className="text-[12px] text-s-muted">solid: median, dashed: p95, dotted: {num(le.ok_px, 0)} px</div>
      <table className="w-full text-[13px] tnum">
        <thead><tr className="text-s-muted text-left"><th className="font-normal">fit</th><th className="font-normal">views</th><th className="font-normal">median</th><th className="font-normal">p95</th><th className="font-normal">frames</th></tr></thead>
        <tbody>
          {rows.slice(-6).map((h) => (
            <tr key={h.fit}><td>#{h.fit}{h.rough ? " rough" : ""}</td><td>{h.views}</td><td><Px v={h.held_out_median_px} le={le} /></td><td><Px v={h.held_out_p95_px} le={le} /></td><td>{h.samples}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Chip({ tone, children }: { tone: "ok" | "warn" | "plain"; children: React.ReactNode }) {
  const c = { ok: "bg-s-ok text-white", warn: "bg-s-warn text-white", plain: "bg-black/60 text-white" }[tone];
  return <span className={`rounded-full px-2.5 py-1 shadow ${c}`}>{children}</span>;
}

const REGION_BOX: Record<string, [number, number]> = {
  "top left": [0, 0], top: [1, 0], "top right": [2, 0], left: [0, 1], middle: [1, 1], right: [2, 1],
  "bottom left": [0, 2], bottom: [1, 2], "bottom right": [2, 2],
};

/** The image region the hint points at, drawn over the live view. */
function TargetBox({ g }: { g: LiveGuidance }) {
  const r = g.next.target.region;
  if (!r || !(r in REGION_BOX)) return null;
  const [cx, cy] = REGION_BOX[r];
  return <div className="absolute border-[3px] border-dashed border-s-accent rounded-lg pointer-events-none"
    style={{ left: `${(cx * 100) / 3}%`, top: `${(cy * 100) / 3}%`, width: `${100 / 3}%`, height: `${100 / 3}%` }} aria-hidden="true" />;
}

function Coverage({ g }: { g: LiveGuidance }) {
  const { rows, cols, counts, visible, min_corners } = g.grid;
  const max = Math.max(1, ...counts.flat());
  const cells = useMemo(() => counts.flatMap((row, r) => row.map((n, c) => ({ r, c, n, vis: visible ? visible[r][c] : true }))), [counts, visible]);
  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-1">
      <Part>
        <div className="text-base font-semibold">Where corners were seen <span className="font-normal text-s-muted">({Math.round(g.grid.covered_frac * 100)}% of the image)</span></div>
        <svg viewBox={`0 0 ${cols} ${rows}`} className="w-full rounded-md border border-s-rule" role="img" aria-label="Image coverage grid">
          {cells.map((x) => (
            <rect key={`${x.r}-${x.c}`} x={x.c + 0.04} y={x.r + 0.04} width={0.92} height={0.92} rx={0.08}
              className={!x.vis ? "fill-s-sunken" : x.n >= min_corners ? "fill-s-accent" : "fill-s-warn-soft"}
              fillOpacity={!x.vis ? 1 : x.n >= min_corners ? 0.25 + 0.75 * (x.n / max) : 1} />
          ))}
        </svg>
        <Explain>Darker: more corners. Pale: none yet. Grey: outside the image (found from the frames, then from the lens). A suggestion not reached in 10 s gives way to the next one.</Explain>
      </Part>
      <Part>
        <div className="text-base font-semibold">Angle from the lens centre</div>
        {g.angle ? (
          <>
            <div className="grid gap-1.5" aria-label="Corners per angle band">
              {g.angle.occupancy.map((v, k) => (
                <div key={k} className="grid grid-cols-[5.5rem_minmax(0,1fr)_3rem] items-center gap-2 text-[13px]">
                  <span className="text-s-muted">{k === g.angle!.occupancy.length - 1 ? "outer band" : `band ${k + 1}`}</span>
                  <span className="h-3 rounded bg-s-sunken overflow-hidden"><span className="block h-full bg-s-accent" style={{ width: `${Math.min(100, v * 250)}%` }} /></span>
                  <span className="tnum">{Math.round(v * 100)}%</span>
                </div>
              ))}
            </div>
            <Explain>Corners reach {g.angle.max_deg != null ? `${num(g.angle.max_deg, 0)}°` : "—"} of about {g.angle.reference_deg != null ? `${num(g.angle.reference_deg, 0)}°` : "—"}; {num(g.angle.periphery_frac * 100, 1)}% lie beyond 0.8 of it.</Explain>
          </>
        ) : <Explain>Measured once a first lens is fitted (after four views).</Explain>}
        <div className="text-[14px]">Edge nearer the camera: {Object.entries(g.poses.nearer).map(([k, n]) => <span key={k} className={`mr-3 ${n ? "text-s-ok" : "text-s-muted"}`}>{k} {n}</span>)}</div>
        {g.poses.distance_ratio != null && <div className="text-[14px] text-s-muted">Distances {num(g.poses.distance_min, 3)} to {num(g.poses.distance_max, 3)} (× {num(g.poses.distance_ratio, 1)})</div>}
      </Part>
    </div>
  );
}

function Checks({ g, lens }: { g: LiveGuidance; lens: LiveStatus["lens"] }) {
  return (
    <Part>
      <div className="text-base font-semibold">Is the capture enough?</div>
      <ul className="grid gap-1.5">
        {g.checks.map((c) => (
          <li key={c.id} className="flex items-start gap-2 text-[14px]">
            <span className={`mt-0.5 size-4 shrink-0 rounded-full grid place-items-center text-[10px] font-bold text-white ${c.ok ? "bg-s-ok" : "bg-s-faint"}`} aria-hidden="true">{c.ok ? "✓" : ""}</span>
            <span className="mr-auto">{c.label}</span>
            {c.value && <span className="tnum text-s-muted">{c.value}</span>}
          </li>
        ))}
      </ul>
      {g.audit && g.audit.findings.length > 0 && <Callout tone="warn" title="The audit names a weak direction">{g.audit.findings[0].message}</Callout>}
      {lens && <Explain>{lens.source === "calibration"
        ? `Lens from background calibration #${lens.fit} on ${lens.views} views (the same calibration Calibrate runs): typical error ${num(lens.median_px)} px, focal ${num(lens.params.fx, 1)} px.`
        : `Rough ${lens.model} lens from ${lens.views} view${lens.views === 1 ? "" : "s"}, focal ${num(lens.params.fx, 1)} px: it places the board until the background calibration is done.`}</Explain>}
    </Part>
  );
}

function Page({ children, wide = false }: { children: React.ReactNode; wide?: boolean }) {
  return <main className={`mx-auto w-full ${wide ? "max-w-[120rem] py-4 gap-4" : "max-w-7xl py-8 gap-7"} px-4 sm:px-6 grid text-base`}>{children}</main>;
}
