// Open a lens fingerprint from a file: a lensinfo.dsl, a lens.png, or a screenshot of a picture
// written to share (with QR codes). The drop target is drawn as a fisheye's image circle; once the
// file is read, the circle gives way to the lens's own print.
import { useCallback, useEffect, useRef, useState } from "react";

import { api, type LensPrint } from "./api";
import { LensPrintView } from "./LensPrint";
import { Button, Callout } from "./ui";

export function ConvertPage() {
  const [print, setPrint] = useState<LensPrint | null>(null);
  const [name, setName] = useState("");
  // The opened file's own name, for the terminal command; none for a pasted picture without one.
  const [fileName, setFileName] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const open = useCallback((file: Blob, label: string, own: string | null) => {
    setBusy(true); setError(null);
    api.openLens(file).then((p) => { setPrint(p); setName(label); setFileName(own); },
      (e: Error) => setError(e.message)).finally(() => setBusy(false));
  }, []);

  // A pasted file or screenshot opens like a dropped one.
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const item = [...(e.clipboardData?.items ?? [])].find((i) => i.kind === "file");
      const file = item?.getAsFile();
      if (file) { e.preventDefault(); open(file, file.name || "pasted picture", file.name || null); }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [open]);

  const pick = (files: FileList | null) => { const f = files?.[0]; if (f) open(f, f.name, f.name); };

  return (
    <main className="mx-auto w-full max-w-7xl px-4 sm:px-6 py-8 grid gap-8">
      <div className="grid gap-2 max-w-[62ch]">
        <h1 className="font-display text-[clamp(1.9rem,4vw,2.75rem)] leading-tight font-semibold tracking-tight">
          Convert a calibrated lens
        </h1>
        <p className="text-[16px] leading-relaxed text-s-muted">
          Every calibration writes a 1 KB lensinfo file and a picture of it. Open either one, or a screenshot of a picture
          written to share, to see the lens and convert it to another camera model. No photos are needed.
        </p>
      </div>

      {print ? (
        <div className="grid gap-4">
          <LensPrintView print={print} title={name} fileName={fileName}
            onOpen={(p) => { setPrint(p); setName(`Converted to ${p.model}`); setFileName(null); window.scrollTo({ top: 0 }); }} />
          <div><Button onClick={() => { setPrint(null); setError(null); }}>Open another lens</Button></div>
        </div>
      ) : (
        <div className="grid justify-items-center gap-5">
          <button type="button" onClick={() => input.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
            aria-describedby="drop-help"
            className={`relative grid place-items-center aspect-square w-[min(28rem,86vw)] rounded-full cursor-pointer
              bg-[radial-gradient(circle_at_50%_50%,#16223b_0%,var(--s-viewport)_68%)] text-white
              shadow-[0_0_0_1px_rgb(255_255_255/0.08),0_30px_80px_-40px_rgb(56_189_248/0.55)] transition
              focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-s-accent/50
              ${over ? "ring-4 ring-s-accent/60 scale-[1.01]" : ""} motion-reduce:transition-none`}>
            {/* rings of equal angle, as on the print */}
            <svg className="absolute inset-0 size-full text-white/[0.09]" viewBox="0 0 100 100" aria-hidden="true">
              {[14, 26, 37, 47].map((r) => <circle key={r} cx="50" cy="50" r={r} fill="none" stroke="currentColor" strokeWidth="0.35" />)}
              {[0, 30, 60, 90, 120, 150].map((a) => (
                <line key={a} x1={50 - 47 * Math.cos((a * Math.PI) / 180)} y1={50 - 47 * Math.sin((a * Math.PI) / 180)}
                  x2={50 + 47 * Math.cos((a * Math.PI) / 180)} y2={50 + 47 * Math.sin((a * Math.PI) / 180)}
                  stroke="currentColor" strokeWidth="0.25" />
              ))}
            </svg>
            <span className="relative grid gap-1.5 text-center px-10">
              <span className="font-display text-[clamp(1.25rem,2.6vw,1.6rem)] font-semibold">
                {busy ? "Reading the lens…" : over ? "Drop to open" : "Drop a lens here"}
              </span>
              <span className="text-[15px] text-white/65">or click to choose a file</span>
            </span>
          </button>
          <input ref={input} type="file" className="sr-only" accept=".dsl,.png,.jpg,.jpeg,.webp,image/*"
            onChange={(e) => { pick(e.target.files); e.target.value = ""; }} />
          <p id="drop-help" className="text-[15px] text-s-muted text-center max-w-[56ch]">
            A lensinfo.dsl, a lens.png, or a screenshot of a picture written to share. You can also paste a screenshot.
          </p>
          {error && <div className="w-full max-w-xl"><Callout tone="bad" title="This file did not open">{error}</Callout></div>}
        </div>
      )}
    </main>
  );
}
