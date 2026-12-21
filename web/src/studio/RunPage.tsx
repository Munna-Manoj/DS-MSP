import { useEffect, useMemo, useState } from "react";
import { href } from "../router";
import { api, type ExportSummary, type RunDoc } from "./api";
import { ExportsPanel } from "./ExportsPanel";
import { RunLensPrints } from "./LensPrints";
import { CameraDetail } from "./CameraDetail";
import { int, kindOf, showCameraNames, typicalError, when } from "./format";
import { LinksTable } from "./LinksTable";
import { PrecisionCard } from "./PrecisionCard";
import { cameraStatus, camIds, STATE_TONE, type CamStatus } from "./status";
import { Actions } from "./Actions";
import { Evidence } from "./Evidence";
import { BoardFlatness, BowFinding } from "./BoardFlatness";
import { TechDetails } from "./TechDetails";
import { Undistorted } from "./Undistorted";
import { Stage } from "./stage/Stage";
import { Breakable, Badge, Card, ErrorBox, Loading, Note } from "./ui";
import { recordedUnit, showRecordedUnit } from "./stage/units";

export function RunPage({ id, cam }: { id: string; cam?: string }) {
  const [doc, setDoc] = useState<RunDoc | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDoc(null);
    setError(null);
    api.run(id).then(setDoc, (e: Error) => setError(e.message));
  }, [id]);

  // lengths in the unit the result records; a result without one keeps this browser's choice
  useEffect(() => {
    if (doc) showRecordedUnit(recordedUnit(doc));
  }, [doc]);

  // camera labels read the user's names while this result is open, and the numbers elsewhere
  showCameraNames(doc?.report.camera_names);
  useEffect(() => () => showCameraNames(null), []);

  const statuses = useMemo(() => (doc ? camIds(doc).map((c) => cameraStatus(doc, c)) : []), [doc]);

  if (error)
    return (
      <main className="mx-auto w-full max-w-7xl px-4 sm:px-6 py-8">
        <ErrorBox title="Could not open this result" detail={error} />
      </main>
    );
  if (!doc)
    return (
      <main className="mx-auto w-full max-w-7xl px-4 sm:px-6 py-8">
        <Loading what="result" />
      </main>
    );

  const nCam = statuses.length;
  const firstAttention = statuses.find((s) => s.state !== "accept")?.id;
  const selected = cam ?? firstAttention ?? statuses[0]?.id ?? "0";
  return (
    <main className="mx-auto w-full max-w-7xl px-4 sm:px-6 py-6 grid gap-5">
      <TitleRow doc={doc} runId={id} />
      <Banner doc={doc} statuses={statuses} />
      <Actions doc={doc} runId={id} />
      <BowFinding doc={doc} />
      <PrecisionCard doc={doc} runId={id} />
      <Stage doc={doc} runId={id} cam={selected} statuses={statuses} />
      <CameraDetail doc={doc} cam={selected} status={statuses.find((s) => s.id === selected)} />
      <Undistorted runId={id} cam={selected} />
      <RunExports id={id} />
      <RunLensPrints id={id} />
      <details className="rounded-lg border border-s-rule bg-s-surface group">
        <summary className="cursor-pointer px-4 py-3.5 flex flex-wrap items-baseline gap-3">
          <h2 className="text-[15px] font-semibold">All the numbers</h2>
          <span className="text-xs text-s-muted">Error charts, {nCam > 1 ? "camera pairs, " : ""}board flatness, solver stages and files</span>
        </summary>
        <div className="px-4 pb-4 grid gap-5">
          <Evidence runId={id} cam={selected} available={!!doc.has_diagnostics} />
          <BoardFlatness doc={doc} />
          {nCam > 1 && <LinksTable doc={doc} />}
          <SetAside doc={doc} />
          <TechDetails doc={doc} />
        </div>
      </details>
    </main>
  );
}

function TitleRow({ doc, runId }: { doc: RunDoc; runId: string }) {
  const cap = doc.report.capture;
  const models = [...new Set(Object.values(doc.report.models ?? {}))];
  return (
    <div className="flex flex-wrap items-end gap-x-6 gap-y-2">
      <div className="grid gap-1 min-w-0">
        <a href={href({ page: "runs" })} className="text-xs text-s-accent hover:underline">← All results</a>
        <h1 className="text-2xl font-semibold break-words flex flex-wrap items-center gap-3">
          <span className="min-w-0"><Breakable text={doc.summary.path || doc.name} /></span>
          <Badge tone="info">{kindOf(cap?.n_cameras ?? doc.report.intrinsics?.length).short}</Badge>
        </h1>
      </div>
      <dl className="flex flex-wrap gap-x-6 gap-y-1 text-sm text-s-muted ml-auto">
        <div><dt className="inline text-s-faint">Created </dt><dd className="inline">{when(doc.summary.created_utc)}</dd></div>
        {/* capture.n_frames counts the moments with a board pose: those where a camera found the board */}
        <div title="Moments in which at least one camera found the board; each is used in the calibration">
          <dt className="inline text-s-faint">{(cap?.n_cameras ?? 1) > 1 ? "Moments used " : "Photos used "}</dt><dd className="inline tnum">{int(cap?.n_frames)}</dd>
        </div>
        <div><dt className="inline text-s-faint">Lens </dt><dd className="inline">{models.join(", ") || "—"}</dd></div>
      </dl>
      <div className="flex flex-wrap gap-2">
        {doc.manifest && (
          <a href={href({ page: "repeat", id: runId })}
            className="inline-flex items-center rounded-md px-3.5 min-h-10 text-sm font-medium border border-s-rule bg-s-surface hover:bg-s-sunken">
            Repeat exactly
          </a>
        )}
        {(doc.has_config || doc.manifest) && (
          <a href={href({ page: "new", from: runId })}
            className="inline-flex items-center rounded-md px-3.5 min-h-10 text-sm font-medium border border-s-rule bg-s-surface hover:bg-s-sunken">
            Change settings and run again
          </a>
        )}
        <a href={href({ page: "export", from: runId })}
          className="inline-flex items-center rounded-md px-3.5 min-h-10 text-sm font-medium border border-s-rule bg-s-surface hover:bg-s-sunken">
          Export LDC or LUT files
        </a>
      </div>
    </div>
  );
}

function Banner({ doc, statuses }: { doc: RunDoc; statuses: CamStatus[] }) {
  const v = doc.verdict;
  const level = v?.level ?? (statuses.some((s) => s.state === "reject") ? "reject"
    : statuses.some((s) => s.state === "improve") ? "improve" : statuses.some((s) => s.state === "check") ? "check" : "accept");
  const tone = STATE_TONE[level];
  const ready = statuses.filter((s) => s.state === "accept").length;
  const fit = doc.report.fit;
  const box = { ok: "border-s-ok/30 bg-s-ok-soft", info: "border-s-accent/30 bg-s-accent-soft",
    warn: "border-s-warn/40 bg-s-warn-soft", bad: "border-s-bad/40 bg-s-bad-soft" }[tone];
  const ink = { ok: "text-s-ok", info: "text-s-accent", warn: "text-s-warn", bad: "text-s-bad" }[tone];
  return (
    <section className={`rounded-lg border p-4 grid gap-2 ${box}`} aria-live="polite">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h2 className={`text-lg font-semibold ${ink}`}>{v?.headline ?? "Calibration result"}</h2>
        <span className="text-sm text-s-muted">
          {statuses.length === 1 ? (ready ? "Camera ready" : "Camera needs attention") : `${ready} of ${statuses.length} cameras ready`} · {typicalError(doc.report.overall_errors_px)}
        </span>
      </div>
      {(v?.rig_reasons ?? []).map((r) => (
        <p key={r.reason} className="text-sm">{r.reason}.</p>
      ))}
      <p className="text-sm text-s-muted">
        <span className="font-medium text-s-text">Not validated with a second capture.</span>{" "}
        These numbers come from the photos the calibration used; uncertainties are from photo noise
        only, so the real error is at least as large. {fit?.basis ? `Fit judged on: ${fit.basis}.` : ""}
      </p>
    </section>
  );
}

function SetAside({ doc }: { doc: RunDoc }) {
  const rej = doc.acceptance?.rejected_observations ?? [];
  const nObs = doc.report.capture?.n_observations;
  return (
    <Card title="Photos set aside" aside={nObs ? `${rej.length} of ${int(nObs)} board views` : undefined}>
      {rej.length === 0 ? (
        <Note>None. Every board view was used.</Note>
      ) : (
        <div className="grid gap-2">
          <Note>The solver left these out because they disagreed with the rest.</Note>
          <ul className="grid gap-1 text-sm font-studio-mono">
            {rej.slice(0, 50).map((r, i) => (
              <li key={i} className="break-words">{Object.entries(r).map(([k, v]) => `${k} ${String(v)}`).join(" · ")}</li>
            ))}
          </ul>
          {rej.length > 50 && <Note>And {rej.length - 50} more, listed in calibration_acceptance.json.</Note>}
        </div>
      )}
    </Card>
  );
}

/** The LDC meshes and Isaac LUTs this run wrote, if its settings asked for them. */
function RunExports({ id }: { id: string }) {
  const [summary, setSummary] = useState<ExportSummary | null>(null);
  useEffect(() => {
    setSummary(null);
    api.runExports(id).then((d) => setSummary(d.exports), () => setSummary(null));
  }, [id]);
  return summary ? <ExportsPanel summary={summary} id={id} photos /> : null;
}
