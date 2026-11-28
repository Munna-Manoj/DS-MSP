// Which ChArUco corner detector the calibration uses (ADR-0038: one setting for every kind).
import { Callout } from "../ui";
import { choiceCard, Explain } from "./kit";

const MAIN = [
  { id: "refined", title: "Refined", text: "Finds the markers again and sharpens them: more corners, same accuracy. Recommended." },
  { id: "standard", title: "Standard", text: "OpenCV's plain detector, as in earlier versions." },
];

export function DetectorChoice({ value, onChange, cameras, problem }: {
  value: string; onChange: (v: string) => void; cameras: number; problem: string | null;
}) {
  const edge = value === "edge";
  return (
    <div className="grid gap-2">
      <div className="grid gap-3 sm:grid-cols-2" role="radiogroup" aria-label="Corner detector">
        {MAIN.map((o) => (
          <button key={o.id} type="button" role="radio" aria-checked={value === o.id} onClick={() => onChange(o.id)}
            className={`text-left p-3.5 grid gap-1 ${choiceCard(value === o.id)}`}>
            <span className="text-base font-semibold">{o.title}</span>
            <span className="text-[15px] text-s-muted leading-relaxed">{o.text}</span>
          </button>
        ))}
      </div>
      <details open={edge}>
        <summary className="cursor-pointer text-[15px] font-semibold text-s-accent">Advanced</summary>
        <label className="mt-2 flex items-start gap-3 cursor-pointer">
          <input type="radio" name="charuco_detector" checked={edge} onChange={() => onChange("edge")} className="mt-1 size-5 accent-s-accent" />
          <span className="grid gap-0.5">
            <span className="text-base font-semibold">Edge corners (single wide lens)</span>
            <Explain>Finds corners next to the image border; may add wrong corners on multi-camera rigs.</Explain>
          </span>
        </label>
      </details>
      {edge && cameras >= 2 && (
        <Callout tone="warn" title="Edge corners with several cameras">
          This calibration has {cameras} cameras. Edge corners can add wrong corners on a rig; Refined is the safer choice.
        </Callout>
      )}
      {problem && <div className="text-[15px] font-medium text-s-bad" role="alert">{problem}</div>}
    </div>
  );
}
