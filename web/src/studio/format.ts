// Number formatting for the viewer: fixed decimals for display, scientific only when tiny.

export function num(v: number | null | undefined, digits = 2): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (v !== 0 && Math.abs(v) < Math.pow(10, -digits)) return v.toExponential(1);
  return v.toFixed(digits);
}

export function px(v: number | null | undefined, digits = 2): string {
  return v == null ? "—" : `${num(v, digits)} px`;
}

/** The error a result leads with, worded the same on the job page and the result page: the
 *  median reprojection error and its 95th percentile over every corner of every camera
 *  (``overall_errors_px`` of the report). */
export function typicalError(e: { median?: number | null; p95?: number | null } | null | undefined): string {
  return `typical error ${px(e?.median)}, 95% under ${px(e?.p95)}`;
}

/** A path or file name cut after each "/" and "-", so that it wraps only there: "/tmp/a-b" ->
 *  ["/", "tmp/", "a-", "b"]. Joined again, the pieces are the text. */
export function pathPieces(text: string): string[] {
  return text.match(/[^/-]*[/-]+|[^/-]+$/g) ?? [text];
}

/** The lens-measuring button: running until every camera's lens is done, then "Measure again"
 *  once at least one was measured. */
export function measureLabel(measuring: boolean, nMeasured: number): string {
  return measuring ? "Measuring the lenses…" : nMeasured ? "Measure again" : "Measure my lenses";
}

/** Physical accuracy as the run found it: measured against reference poses (GroundTruth.yml)
 *  and within or outside the limits, or not measured. ``accuracy_status`` alone is NOT_ACCEPTED
 *  whenever nothing was measured, so it is read with ``accuracy_evaluation_status``. */
export function accuracyLine(acc: {
  accuracy_status?: string | null; accuracy_evaluation_status?: string | null;
  limit_checks?: { status?: string; all_pass?: boolean | null } | null;
} | null | undefined): string | null {
  if (!acc?.accuracy_status) return null;
  if (acc.accuracy_status === "PASS") return "passed (within the limits, against reference poses)";
  if (acc.accuracy_evaluation_status === "NOT_EVALUATED") return "not measured (no reference poses given)";
  if (acc.accuracy_evaluation_status === "EVALUATED")
    return acc.limit_checks?.all_pass === false ? "not accepted (outside the limits, against reference poses)"
      : "measured against reference poses (no limits given)";
  return acc.accuracy_status.toLowerCase().replace(/_/g, " ");
}

/** What the capture player counts, with the result header's noun: one camera's photos, or for a
 *  rig the moments in which the shown camera saw the board (fewer than the header's "Moments
 *  used", which counts the moments any camera saw it). */
export function playerWords(rigCam: string | null): { noun: string; where: string } {
  return rigCam == null ? { noun: "Photo", where: "" } : { noun: "Moment", where: ` where ${camName(rigCam)} sees the board` };
}

/** The 3D view's caption for the boards, with the player's noun: the selected moment of a
 *  rig, or the selected photo of one camera. */
export function boardCaption(rig: boolean, board: boolean): string {
  const noun = playerWords(rig ? "0" : null).noun.toLowerCase();
  return board
    ? `The boards are where the target was in the selected ${noun}, each outlined in its colour.`
    : `No board position is recorded for this ${noun}.`;
}

/** "1 camera", "3 cameras"; "? cameras" when the number is not known. */
export function count(n: number | null | undefined, word: string): string {
  return n == null ? `? ${word}s` : `${n.toLocaleString("en-US")} ${n === 1 ? word : `${word}s`}`;
}

/** One word for a POSIX shell: as it is when it holds only safe characters, else in single quotes. */
export function shellWord(s: string): string {
  return /^[A-Za-z0-9_.,/+=:@%-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`;
}

/** The terminal command for the conversion the Convert panel runs, on the file the lens was read
 *  from (lensinfo.dsl when it did not come from a named file). */
export function convertCommand(target: string, maxFov: number | null | undefined, file = "lensinfo.dsl"): string {
  return `ds-msp convert --lensinfo ${shellWord(file)} --to ${target}${maxFov != null ? ` --max-fov ${maxFov}` : ""} --output ${target}.json`;
}

/** One check of a result for the technical details: its outcome, with what its setting
 *  (``off`` | ``warn`` | ``refuse``) does on a failure. ``failed`` lists the cameras that failed;
 *  null or undefined when the result holds no outcome for the check. */
export function checkLine(mode: string | null | undefined, failed: string[] | null | undefined): string | null {
  if (mode == null) return null;
  if (mode === "off") return "off";
  if (failed == null) return `not recorded (set to ${mode})`;
  const refuse = mode === "refuse";
  if (failed.length === 0) return `passed (a failure would ${refuse ? "refuse the result" : mode})`;
  return `failed for ${failed.map(camName).join(", ")} (${refuse ? "result refused" : mode === "warn" ? "warned" : mode})`;
}

export function int(v: number | null | undefined): string {
  return v == null ? "—" : v.toLocaleString("en-US");
}

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} kB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function when(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

// The user's camera names of the result on screen (report.camera_names, FR-RIG-043); set by
// the result page while it is open, so every camera label on it reads as the user named it.
let NAMES: Record<string, string> = {};

export function showCameraNames(names: Record<string, string> | null | undefined): void {
  NAMES = names ?? {};
}

export function camName(id: string | number): string {
  return NAMES[String(id)] ?? `cam${String(id).padStart(2, "0")}`;
}

/** What a calibration of ``n`` cameras is called (ADR-0038: one job for every count). */
export function kindOf(n: number | null | undefined): { label: string; short: string } {
  if (n === 1) return { label: "Intrinsics (one camera)", short: "Intrinsics" };
  if (n === 2) return { label: "Stereo (two cameras)", short: "Stereo" };
  return { label: n ? `Camera rig (${n} cameras)` : "Camera rig", short: "Camera rig" };
}
