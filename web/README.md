# DS-MSP — interactive studio (`web/`)

A small Vite + React + TypeScript + three.js app that teaches wide-FOV camera
projection live: pick any of the six models the library ships, drag a 3D point,
and step its projection onto a sphere / cylinder / plane.

**Live demo:** https://munna-manoj.github.io/DS-MSP/studio/

## Not part of the Python package

This folder is **learning tooling, not the library**. It is excluded from the
PyPI distribution (`MANIFEST.in` prunes `web/`; the wheel only contains
`ds_msp*`), so `pip install ds-msp` never downloads any of it. Cloning the repo
pulls only the small source here — `node_modules/` and `dist/` are git-ignored.

## How it stays correct

Every model's `project` / `unproject` in [`src/lib/cameras.ts`](src/lib/cameras.ts)
is a faithful port of `ds_msp/models/*_math.py`. The whole visualisation is then
driven by a *ray grid* — each pixel unprojected to its true world bearing — so
the raw image, the wrapped surfaces, and the 3D world are all guaranteed to agree.

The ports are cross-checked against the Python library:

```bash
# from the repo root
python3 web/scripts/dump_reference.py          # dump ds_msp reference values
cd web
node_modules/.bin/esbuild scripts/verify.mjs --bundle --format=esm \
  --platform=node --outfile=/tmp/verify.bundle.mjs
node /tmp/verify.bundle.mjs                     # → VERIFY PASS (~1e-12 px, ~1e-8 rad)
```

## Convert a lens in the browser (`#/convert`)

The Convert page converts a calibrated lens to KB, DS, EUCM, UCM or RadTan from its
`lensinfo.dsl` or `lens.png` without a server. [`src/convert/fit.ts`](src/convert/fit.ts)
ports `ds_msp.adapt.convert_from_lensinfo`: the same rendered corners, weights, objective,
bounds, lens-only seed and pinhole field-of-view rule, solved by Levenberg-Marquardt.
[`src/convert/models.ts`](src/convert/models.ts) reproduces the Python model numerics the fit
depends on, and [`src/convert/lensinfo.ts`](src/convert/lensinfo.ts) reads and writes the
payload. The sample lenses are in `public/samples/`.

Every sample and target is checked against the Python converter: the same field of view and
median and largest corner errors within 0.05 px, or a lower cost of the same objective.

```bash
# from the repo root: Python reference, then the browser converter in Node
python web/scripts/convert_reference.py
cd web && npm run verify:convert
```

`tests/studio/test_web_convert.py` runs both and also checks the payload reader and writer
byte for byte against `ds_msp.io.lensinfo`.

## Develop

```bash
cd web
npm install
npm run dev      # http://localhost:5173/
npm run build    # type-check + production bundle into web/dist (base /DS-MSP/)
npm run preview  # serve the production bundle locally
```

## Credits

Environment panorama `public/env.jpg` — "Venice Sunset" by Greg Zaal / Poly Haven,
released under **CC0** (public domain). https://polyhaven.com/a/venice_sunset
