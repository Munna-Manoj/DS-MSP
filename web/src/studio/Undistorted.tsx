// One photo of a result next to the same photo seen through the fitted lens as a plain pinhole
// camera. Straight edges in the room come out straight when the lens values are right.
import { useEffect, useState } from "react";
import { api, type FrameStat } from "./api";
import { camName } from "./format";
import { Card, Note } from "./ui";

export function Undistorted({ runId, cam }: { runId: string; cam: string }) {
  const [open, setOpen] = useState(false);
  const [frames, setFrames] = useState<FrameStat[]>([]);
  const [k, setK] = useState(0);
  const [balance, setBalance] = useState(0.5);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!open) return;
    let live = true;
    api.frames(runId, cam).then((d) => { if (live) { setFrames(d.frames); setK(0); } }, () => live && setFrames([]));
    return () => { live = false; };
  }, [open, runId, cam]);
  useEffect(() => setFailed(false), [runId, cam, k, balance]);

  const frame = frames[k]?.frame;
  return (
    <Card title="Straightened view" aside={`${camName(cam)}, as a pinhole camera`}>
      <details onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
        <summary className="cursor-pointer text-sm font-semibold text-s-accent">Show a photo with the lens distortion removed</summary>
        <div className="grid gap-3 mt-3">
          <Note>Straight edges in the room should come out straight. Curved edges near the border mean the lens values are off there.</Note>
          {frames.length === 0 ? <Note>No photos of this camera are recorded in the result.</Note> : (
            <>
              <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
                <label className="flex items-center gap-2">Photo
                  <input type="range" min={0} max={frames.length - 1} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-48 accent-s-accent" />
                  <span className="tnum text-s-muted">{k + 1} of {frames.length}</span>
                </label>
                <label className="flex items-center gap-2">Keep the whole view
                  <input type="range" min={0} max={1} step={0.05} value={balance} onChange={(e) => setBalance(Number(e.target.value))} className="w-40 accent-s-accent" />
                  <span className="text-s-muted">crop the black border</span>
                </label>
              </div>
              {frame != null && (
                <div className="grid gap-3 md:grid-cols-2">
                  <figure className="grid gap-1">
                    <img src={api.photoUrl(runId, cam, frame, 960)} alt={`Photo ${frame} as taken`} className="w-full rounded border border-s-rule bg-black" loading="lazy" />
                    <figcaption className="text-xs text-s-muted">As taken</figcaption>
                  </figure>
                  <figure className="grid gap-1">
                    {failed ? <Note>This photo could not be straightened: it may no longer be in its folder.</Note> : (
                      <img src={api.undistortedUrl(runId, cam, frame, balance)} alt={`Photo ${frame} straightened`}
                        onError={() => setFailed(true)} className="w-full rounded border border-s-rule bg-black" loading="lazy" />
                    )}
                    <figcaption className="text-xs text-s-muted">Straightened with the fitted lens</figcaption>
                  </figure>
                </div>
              )}
            </>
          )}
        </div>
      </details>
    </Card>
  );
}
