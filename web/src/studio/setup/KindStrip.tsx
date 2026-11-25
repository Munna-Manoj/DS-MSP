// The kinds of calibration Studio runs. They are one job: the number of camera folders decides
// which one it is, so the strip shows the kinds and marks the one the photos make.
import { Explain } from "./kit";

const KINDS = [
  { id: 1, title: "Intrinsics", text: "One camera: its lens. A folder of photos, or one subfolder." },
  { id: 2, title: "Stereo", text: "Two cameras: both lenses and where one is from the other." },
  { id: 3, title: "Camera rig", text: "Three or more cameras: every lens and every position." },
];

export function KindStrip({ n }: { n: number }) {
  const at = n >= 3 ? 3 : n;
  return (
    <div className="grid gap-2">
      <div className="grid gap-3 grid-cols-2 lg:grid-cols-4" role="list" aria-label="Kinds of calibration">
        {KINDS.map((k) => {
          const on = at === k.id;
          return (
            <div key={k.id} role="listitem" aria-current={on ? "true" : undefined}
              className={`rounded-xl border-2 p-3.5 grid gap-1 ${on ? "border-s-accent bg-s-accent-soft" : "border-s-rule bg-s-surface"}`}>
              <span className="text-base font-semibold flex items-center gap-2">
                {k.title}
                {on && <span className="rounded-full bg-s-accent text-white text-[12px] font-semibold px-2 py-0.5">these photos</span>}
              </span>
              <span className="text-[14px] text-s-muted leading-snug">{k.text}</span>
            </div>
          );
        })}
        <div role="listitem" aria-disabled="true" className="rounded-xl border-2 border-dashed border-s-rule p-3.5 grid gap-1 opacity-60">
          <span className="text-base font-semibold flex items-center gap-2">Robot rig
            <span className="rounded-full border border-s-rule text-s-muted text-[12px] font-medium px-2 py-0.5">experimental</span>
          </span>
          <span className="text-[14px] text-s-muted leading-snug">Cameras on a robot arm. Not yet available here.</span>
        </div>
      </div>
      {n === 0 && <Explain>Studio counts the camera folders in your photos and runs the matching calibration. Every kind is checked and shown the same way.</Explain>}
    </div>
  );
}
