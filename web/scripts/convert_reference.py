"""Convert each sample lens of the web converter with the Python converter, for the TypeScript
port to match (web/scripts/verify-convert.mjs, tests/studio/test_web_convert.py).

    python web/scripts/convert_reference.py [OUT.json] [--at TS.json]

Writes, per sample and target model, what ``ds_msp.adapt.convert_from_lensinfo`` returns: the
parameters, the field of view, the fit's median, 95th percentile, RMS and largest corner error
(px) and its cost (half the sum of squared weighted residuals). The largest error and the cost
are not in the report, so they are recomputed at the returned fit. With ``--at TS.json`` (the
output of ``verify-convert.mjs --json``) it also writes ``cost_at_ts``: the Python objective
evaluated at the TypeScript fit, so a TypeScript fit that ends lower can be shown to be lower on
the Python converter's own objective. Default output: web/src/convert/reference.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

import ds_msp.adapt.lensinfo as L
from ds_msp.io.lensinfo import read_lensinfo

WEB = Path(__file__).resolve().parents[1]
SAMPLES = WEB / "public" / "samples"
TARGETS = ("kb", "ds", "eucm", "ucm", "radtan")

_calls: list = []
_fits: list = []
_least_squares = L.least_squares
_fit = L._fit


def _recording_least_squares(fun, x0, *args, **kw):
    s = _least_squares(fun, x0, *args, **kw)
    _calls.append((fun, s))
    return s


def _recording_fit(D, target_cls, keep, max_fov_deg, max_nfev):
    """``_fit``, keeping its objective and the solve it returns, plus the largest error and
    the cost at that solve."""
    _calls.clear()
    model, st = _fit(D, target_cls, keep, max_fov_deg, max_nfev)
    fun, s = _calls[0] if len(_calls) == 1 else min(_calls[1:], key=lambda c: c[1].cost)
    used = [k for k in np.unique(D.view[keep]) if np.sum(keep & (D.view == k)) >= 4]
    sel = keep & np.isin(D.view, used)
    npi = len(model.params)
    r = fun(np.r_[model.params, s.x[npi:]])
    e = np.linalg.norm(r.reshape(-1, 2) / D.w[sel][:, None], axis=1)
    assert abs(float(np.median(e)) - st["median_px"]) < 1e-9
    st["max_px"] = float(e.max())
    st["cost"] = float(0.5 * r @ r)
    _fits.append((max_fov_deg, fun))
    return model, st


def reference(path: Path, at: Optional[dict] = None) -> dict:
    info = read_lensinfo(path)
    out = {"source": info.model, "width": info.width, "height": info.height,
           "views": len(info.poses), "targets": {}}
    for t in TARGETS:
        _fits.clear()
        model, r = L.convert_from_lensinfo(info, t)
        row = {
            "params": [float(v) for v in model.params],
            **{k: r[k] for k in ("fit_rms_px", "median_px", "p95_px", "max_px", "cost",
                                 "max_fov_deg", "fov_mode", "n_views", "n_corners",
                                 "fit_reach_deg", "converged", "nfev", "hit_max_nfev")},
            "fov_sweep": r.get("fov_sweep"),
        }
        ts = (at or {}).get(path.name, {}).get(t)
        if ts is not None:
            # the objective of the fit over the field of view the TypeScript fit chose
            fun = next((f for fov, f in reversed(_fits) if fov == ts["max_fov_deg"]), None)
            if fun is not None and ts["n_corners"] == r["n_corners"]:
                rr = fun(np.r_[ts["params"], np.ravel(ts["poses"])])
                row["cost_at_ts"] = float(0.5 * rr @ rr)
        out["targets"][t] = row
    return out


def build(at: Optional[dict] = None) -> dict:
    L.least_squares, L._fit = _recording_least_squares, _recording_fit
    try:
        return {p.name: reference(p, at) for p in sorted(SAMPLES.glob("*.dsl"))}
    finally:
        L.least_squares, L._fit = _least_squares, _fit


def main() -> None:
    args = sys.argv[1:]
    at = None
    if "--at" in args:
        i = args.index("--at")
        at = json.loads(Path(args[i + 1]).read_text())
        del args[i:i + 2]
    dest = Path(args[0]) if args else WEB / "src" / "convert" / "reference.json"
    ref = build(at)
    dest.write_text(json.dumps(ref, indent=1) + "\n")
    print(f"wrote {dest}: " + ", ".join(f"{k} ({v['source']})" for k, v in ref.items()))


if __name__ == "__main__":
    main()
