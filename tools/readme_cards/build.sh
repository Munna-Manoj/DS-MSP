#!/usr/bin/env bash
# Rebuild the README feature cards and the evidence strip from a fresh calibration run.
# usage: tools/readme_cards/build.sh PATH/TO/Real_Images/Stereo_Fisheye
#   The photos are MC-Calib's real data, linked from https://github.com/rameau-fr/MC-Calib.
# Needs: ds-msp, pillow, playwright (with Chrome installed), and `npm ci` done in web/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..; w=$(mktemp -d)
f=$root/web/node_modules/@fontsource
cp "$f/bricolage-grotesque/files/bricolage-grotesque-latin-700-normal.woff2" \
   "$f/figtree/files/figtree-latin-500-normal.woff2" "$f/figtree/files/figtree-latin-700-normal.woff2" \
   "$f/jetbrains-mono/files/jetbrains-mono-latin-500-normal.woff2" "$w"
# exit 2 (PROCEED WITH CAUTION) is expected: a few of MC-Calib's board poses do not fit their corners
ds-msp-calibrate-rig --config "$here/stereo_fisheye.yml" --quiet \
  --set "root_path=$(cd "$1" && pwd)" --set "save_path=$w/run" > "$w/run.log" || [ $? -eq 2 ]
python "$here/make_cards.py" "$w/cards" "$w/run" "$w"
python - "$w/cards" "$root/docs/assets/readme" <<'PY'
import sys
from pathlib import Path
from PIL import Image
for png in sorted(Path(sys.argv[1]).glob("*.png")):
    Image.open(png).save(Path(sys.argv[2]) / (png.stem + ".webp"), quality=88, method=6)
    print(png.stem)
PY
