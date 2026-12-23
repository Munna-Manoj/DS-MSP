#!/usr/bin/env bash
# Rebuild the README hero from a fresh calibration run.
# Needs: ds-msp, pillow, playwright (with Chrome installed), and `npm ci` done in web/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..; w=$(mktemp -d)
cp "$here"/{hero.html,render.py} "$w"; cp "$root/web/public/env.jpg" "$root/web/node_modules/three/build/three.module.js" "$w"
f=$root/web/node_modules/@fontsource
cp "$f/bricolage-grotesque/files/bricolage-grotesque-latin-700-normal.woff2" "$f/figtree/files/figtree-latin-500-normal.woff2" "$w"
cd "$w"
python "$here/simulate.py" data
python "$here/scene_data.py" data
for theme in dark light; do
  python render.py "$theme" "frames_$theme" 20
  python "$here/encode.py" "frames_$theme" "$root/docs/assets/readme/hero-$theme.webp"
done
