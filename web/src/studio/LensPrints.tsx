// The lens fingerprints a result holds: each camera's lensinfo export and lens.png, one camera at
// a time. Cameras are picked from a row of chips, as in the LDC viewer.
import { useEffect, useState } from "react";

import { api, type LensPrint, type LensPrintRow } from "./api";
import { camName } from "./format";
import { LensPrintView } from "./LensPrint";
import { Card, Note } from "./ui";

export function RunLensPrints({ id }: { id: string }) {
  const [rows, setRows] = useState<LensPrintRow[] | null>(null);
  const [cam, setCam] = useState("");
  useEffect(() => {
    setRows(null);
    api.runLensPrints(id).then((d) => setRows(d.cameras), () => setRows([]));
  }, [id]);
  if (!rows || rows.length === 0) return null;
  const shown = rows.find((r) => r.camera === cam) ?? rows[0];
  const label = (r: LensPrintRow) => (r.camera === "camera" ? "This camera" : camName(r.camera));
  return (
    <Card title="Lens fingerprint" aside="the 1 KB file this calibration wrote for each camera">
      <div className="grid gap-5 min-w-0">
        {rows.length > 1 && (
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Camera to show">
            {rows.map((r) => (
              <button key={r.camera} type="button" aria-pressed={r === shown} onClick={() => setCam(r.camera)}
                className={`rounded-full border px-3 min-h-9 text-[14px] font-medium cursor-pointer transition focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-s-accent/30 ${
                  r === shown ? "border-s-accent bg-s-accent text-white" : "border-s-rule bg-s-surface hover:border-s-accent/60 hover:bg-s-accent-soft/50"}`}>
                {label(r)}
              </button>
            ))}
          </div>
        )}
        {shown.problem || !shown.key
          ? <Note>The file for {label(shown).toLowerCase()} {shown.problem ?? "could not be read"}.</Note>
          : <LensPrintView print={shown as LensPrint} title={rows.length > 1 ? label(shown) : undefined}
              pictureSrc={shown.png ? api.runLensFileUrl(id, shown.png) : null}
              dslHref={api.runLensFileUrl(id, shown.dsl)} fileName={shown.dsl.split("/").pop()} />}
      </div>
    </Card>
  );
}
