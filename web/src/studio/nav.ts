// Which top-bar tab a page sits under. A job page sits under the tab that starts that kind of
// job: an export under Export, a calibration under New calibration. Its kind is known only once
// the page has read the job, so the job page reports it here and the top bar reads it.
export type Tab = "runs" | "new" | "export" | "convert" | "learn";

export function tabOf(page: string, jobKind?: string | null): Tab | null {
  switch (page) {
    case "runs":
    case "run":
    case "repeat":
      return "runs";
    case "new":
    case "live":
      return "new";
    case "job":
      return jobKind == null ? null : jobKind === "export" ? "export" : "new";
    case "export":
      return "export";
    case "convert":
      return "convert";
    case "learn":
      return "learn";
    default:
      return null;
  }
}

let shown: { id: string; kind: string } | null = null;
const listeners = new Set<() => void>();

/** Called by the job page once it has read job ``id``. */
export function showJobKind(id: string, kind: string): void {
  if (shown?.id === id && shown.kind === kind) return;
  shown = { id, kind };
  listeners.forEach((f) => f());
}

/** The kind of job ``id`` as its page reported it, or null before it has. */
export function shownJobKind(id: string): string | null {
  return shown?.id === id ? shown.kind : null;
}

export function subscribeJobKind(f: () => void): () => void {
  listeners.add(f);
  return () => { listeners.delete(f); };
}
