// Run the browser lens converter (src/convert) on every sample lens and compare it with the
// Python converter's results (scripts/convert_reference.py).
//
//   node scripts/verify-convert.mjs [reference.json] [--json ts.json]
//
// A conversion matches when it is fitted over the same field of view and its median and largest
// corner errors are within 0.05 px of Python's. A fit that differs by more is accepted only when
// it ends at a lower cost of the same objective: lower than Python's own cost and, when the
// reference holds it, equal to the Python objective evaluated at this fit (`cost_at_ts`). Such
// rows are marked "lower". Exits 1 when any row fails.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { runConversion } from "../src/convert/fit.ts";
import { decode } from "../src/convert/lensinfo.ts";

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const jsonAt = args.indexOf("--json");
const jsonOut = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const refPath = args[0] ?? join(here, "..", "src", "convert", "reference.json");
const ref = JSON.parse(readFileSync(refPath, "utf8"));
const TOL_PX = 0.05;

const rows = [];
const solutions = {};
let failed = 0;
for (const [sample, s] of Object.entries(ref)) {
  const info = decode(new Uint8Array(readFileSync(join(here, "..", "public", "samples", sample))));
  solutions[sample] = {};
  for (const [target, py] of Object.entries(s.targets)) {
    const c = runConversion(info, target);
    const r = c.report;
    solutions[sample][target] = { params: c.params, poses: c.poses, max_fov_deg: r.max_fov_deg, n_corners: r.n_corners,
      cost: r.cost, median_px: r.median_px, max_px: r.max_px, fit_rms_px: r.fit_rms_px };
    const sameFov = (r.max_fov_deg ?? null) === (py.max_fov_deg ?? null);
    const dMed = Math.abs(r.median_px - py.median_px), dMax = Math.abs(r.max_px - py.max_px);
    let verdict;
    if (sameFov && dMed <= TOL_PX && dMax <= TOL_PX) verdict = "match";
    else if (sameFov && r.cost < py.cost &&
      (py.cost_at_ts == null || Math.abs(py.cost_at_ts - r.cost) <= 1e-6 * Math.max(1, r.cost))) verdict = "lower";
    else { verdict = "FAIL"; failed++; }
    rows.push([sample.replace(/\.dsl$/, ""), `${s.source}->${target}`, py.median_px, py.max_px, r.median_px, r.max_px,
      py.max_fov_deg, r.max_fov_deg, py.cost, r.cost, verdict]);
  }
}
const f = (v) => (v == null ? "all" : typeof v === "number" ? v.toFixed(3) : String(v));
const fov = (v) => (v == null ? "all" : `${v}`);
console.log("| sample | conversion | Python median / max px | TS median / max px | FOV Python / TS (deg) | cost Python / TS | verdict |");
console.log("|---|---|---|---|---|---|---|");
for (const r of rows)
  console.log(`| ${r[0]} | ${r[1]} | ${f(r[2])} / ${f(r[3])} | ${f(r[4])} / ${f(r[5])} | ${fov(r[6])} / ${fov(r[7])} | ` +
    `${Number(r[8]).toPrecision(6)} / ${Number(r[9]).toPrecision(6)} | ${r[10]} |`);
if (jsonOut) writeFileSync(jsonOut, JSON.stringify(solutions));
console.log(failed ? `\n${failed} conversion(s) differ from Python` : "\nall conversions match Python");
process.exit(failed ? 1 : 0);
