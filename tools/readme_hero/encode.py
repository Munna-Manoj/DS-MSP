"""Encode rendered frames as a looping WebP. usage: encode.py FRAMES_DIR OUT.webp"""

import sys
from pathlib import Path
from PIL import Image

fs = sorted(Path(sys.argv[1]).glob("*.png"))
n = len(fs) * 15 // 20
fade = 8
im = [
    Image.open(fs[min(round(i * 20 / 15), len(fs) - 1)])
    .convert("RGB")
    .resize((1120, 542), Image.LANCZOS)
    for i in range(n)
]
for j in range(fade):  # dissolve into the first frame so the loop has no cut
    im[n - fade + j] = Image.blend(im[n - fade + j], im[0], (j + 1) / (fade + 1))
im[0].save(
    sys.argv[2], save_all=True, append_images=im[1:], duration=67, loop=0, quality=38, method=4
)
