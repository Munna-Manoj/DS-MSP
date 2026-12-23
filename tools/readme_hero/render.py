"""Render hero.html frame by frame. usage: render.py THEME OUT_DIR [fps | t1,t2,...]"""

import sys
import threading
import functools
import http.server
from pathlib import Path
from playwright.sync_api import sync_playwright

here = Path(__file__).parent
theme, out, spec = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)


class Hd(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Hd, directory=str(here)))
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(
        channel="chrome",
        args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
    )
    pg = b.new_page(viewport=dict(width=1280, height=620))
    pg.on("console", lambda m: print(m.text[:600]))
    pg.on("pageerror", lambda e: print("ERR", e))
    pg.goto(
        f"http://127.0.0.1:{srv.server_port}/hero.html?theme={theme}"
        + ("&bare=1" if "--bare" in sys.argv else "")
    )
    pg.wait_for_function("window.ready", timeout=60000)
    dur = pg.evaluate("DUR")
    ts = (
        [float(x) for x in spec.split(",")]
        if "," in spec
        else [i / float(spec) for i in range(int(dur * float(spec)))]
    )
    for i, t in enumerate(ts):
        pg.evaluate("t=>frame(t)", t)
        pg.screenshot(path=str(out / f"{i:04d}.png"))
    b.close()
