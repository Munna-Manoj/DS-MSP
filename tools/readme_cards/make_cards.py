"""Render the README feature cards and the evidence strip as images.

Every number on a card is read from a run or computed here with ds_msp; the rest comes from the
docs, as noted where it is set. Fonts and colours follow the README hero. Run through build.sh.

usage: make_cards.py OUT_DIR STEREO_FISHEYE_RUN
  STEREO_FISHEYE_RUN: the result folder of ds-msp-calibrate-rig on MC-Calib's public
  Real_Images/Stereo_Fisheye photos with stereo_fisheye.yml (build.sh makes it).
"""

import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = Path(sys.argv[1]).resolve()
CALIB = Path(sys.argv[2]).resolve()
FONTS = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else HERE
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, DIM = "#eef1f6", "#9aa4b8", "#5b6b8c"
BG = "#0b0e14"
TEAL, INDIGO, CORAL, AMBER, VIOLET, SKY, GREEN = (
    "#4ed7c0",
    "#6e8bff",
    "#ff5d6c",
    "#f5b14c",
    "#b48cff",
    "#4cc3ff",
    "#3ddc97",
)
PINK = "#ff8fc8"
MODEL_COLOUR = {"kb": TEAL, "eucm": INDIGO, "ucm": AMBER, "radtan": CORAL, "ds": VIOLET}
MODEL_NAME = {
    "kb": "Kannala-Brandt",
    "eucm": "EUCM",
    "ucm": "UCM",
    "radtan": "RadTan",
    "ds": "Double Sphere",
}

# -- inputs from the docs ----------------------------------------------------------------------
# The assistant session in docs/how-to/use_with_coding_assistants.md (MC-Calib Seq02, folders
# renamed bar_1..bar_6): the pose uncertainty it reported per camera.
PROCEED = {
    "camera": ["bar_1", "bar_2", "bar_3", "bar_4", "bar_5", "bar_6"],
    "pos_mm": [None, 0.19, 0.86, 0.96, 1.08, 1.18],
    "weakest": "bar_6",
}
# docs/studio-tutorial/04-rig.md: folders Cam_002 and Cam_004 swapped in a second capture.
SWAP = {
    "cameras": ["Cam_002", "Cam_003", "Cam_004", "Cam_005"],
    "bad": {"Cam_002": 30.011, "Cam_004": 30.016},
}
# Camera models of one rendered 25-camera rig run (calibrated_cameras_data.yml, camera_model).
RIG_MODELS = [
    "eucm",
    "kb",
    "radtan",
    "eucm",
    "radtan",
    "eucm",
    "ucm",
    "radtan",
    "eucm",
    "radtan",
    "eucm",
    "kb",
    "radtan",
    "eucm",
    "radtan",
    "eucm",
    "ucm",
    "radtan",
    "eucm",
    "radtan",
    "eucm",
    "kb",
    "radtan",
    "eucm",
    "radtan",
]
LENS_SAMPLE = (
    ROOT / "web" / "public" / "samples" / "synthetic_190deg_kb.png"
)  # the Studio convert page's sample
# The README's "Why trust the result?" table, where each number links to its evidence.
STATS = [
    ("0.15° · 1.6 mm", TEAL, "agreement with MC-Calib's camera poses", "7 real rigs"),
    ("97%", INDIGO, "of split-half differences inside 2σ (95% expected)", "8 real datasets"),
    ("+0.52%", AMBER, "worst gap, converting a lens vs recalibrating", "174 runs, 4 real cameras"),
    ("0.051 px", VIOLET, "median TI LDC mesh error", "184 cameras"),
]


def python_result():
    """Run the README's Python example and return the pixel from DS-MSP and from cv2.fisheye."""
    from ds_msp import convert
    from ds_msp.models import DoubleSphereModel, KannalaBrandtModel

    ds = DoubleSphereModel.sample()
    P = np.array([[1.0, 0.2, 0.5]])
    kb, _ = convert(ds, KannalaBrandtModel, width=1920, height=1080)
    ours = kb.project(P)[0][0]
    cvp, _ = cv2.fisheye.projectPoints(
        P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), kb.K, kb.distortion
    )
    return ours, cvp.ravel()


FONT_CSS = f"""
@font-face{{font-family:B;src:url(file://{FONTS}/bricolage-grotesque-latin-700-normal.woff2)}}
@font-face{{font-family:F;font-weight:500;src:url(file://{FONTS}/figtree-latin-500-normal.woff2)}}
@font-face{{font-family:F;font-weight:700;src:url(file://{FONTS}/figtree-latin-700-normal.woff2)}}
@font-face{{font-family:M;src:url(file://{FONTS}/jetbrains-mono-latin-500-normal.woff2)}}
*{{box-sizing:border-box;margin:0}}
body{{background:transparent;font-family:F;color:{INK}}}
.card{{width:1000px;height:640px;border-radius:28px;padding:44px 48px;position:relative;overflow:hidden;
  background:radial-gradient(120% 90% at 100% 0%,var(--a2) 0%,transparent 55%),{BG};
  border:1.5px solid rgba(255,255,255,.08);display:flex;flex-direction:column}}
.eyebrow{{font:700 20px F;letter-spacing:.14em;text-transform:uppercase;color:var(--a)}}
h1{{font:700 50px/1.05 B;margin-top:10px;letter-spacing:-.01em}}
.sub{{font:500 24px/1.35 F;color:{MUTED};margin-top:12px;max-width:860px}}
.vis{{flex:1;margin-top:22px;display:flex;align-items:center;justify-content:center;min-height:0}}
.chip{{display:inline-flex;align-items:center;gap:10px;border-radius:999px;padding:8px 16px;font:700 20px F;
  background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.1)}}
.dot{{width:12px;height:12px;border-radius:50%;display:inline-block}}
.mono{{font-family:M}}
.card.wide{{width:2040px;flex-direction:row;gap:40px;align-items:center}}
.stat{{display:flex;align-items:baseline;gap:14px;margin-top:10px;font:500 22px F;color:{MUTED}}}
.stat b{{font:700 34px B;color:var(--a);min-width:150px}}
"""


def calib_assets(frame=None):
    """Draw one photo of the calibration with the corners DS-MSP found and the lens it measured."""
    from PIL import Image, ImageDraw
    from ds_msp.io.camera_file import load_calibration

    fs = cv2.FileStorage(str(CALIB / "detected_keypoints_data.yml"), cv2.FILE_STORAGE_READ)
    c0 = fs.getNode("camera_0")
    paths = [
        c0.getNode("frame_paths").at(i).string() for i in range(c0.getNode("frame_paths").size())
    ]
    pts = c0.getNode("pts_2d")
    obs = [
        np.array([pts.at(i).at(j).real() for j in range(pts.at(i).size())]).reshape(-1, 2)
        for i in range(pts.size())
    ]
    fs.release()
    cal = load_calibration(CALIB / "calibrated_cameras_data.yml", camera=0)
    model, (W, H) = cal.model, cal.resolution
    if frame is None:  # the photo with most corners far from the centre
        frame = max(
            range(len(obs)),
            key=lambda i: len(obs[i]) * np.median(np.hypot(*(obs[i] - [W / 2, H / 2]).T)),
        )
    im = Image.open(paths[frame]).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    for deg in range(15, 100, 15):  # rings of equal angle off the axis, as measured
        phi = np.linspace(0, 2 * np.pi, 361)
        th = np.deg2rad(deg)
        uv, ok = model.project(
            np.c_[np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.full_like(phi, np.cos(th))]
        )
        q = [tuple(x) for x, o in zip(uv, ok) if o]
        d.line(q, fill=(110, 139, 255, 230), width=9)
    for x, y in obs[frame]:
        d.ellipse(
            (x - 24, y - 24, x + 24, y + 24),
            fill=(78, 215, 192, 255),
            outline=(11, 14, 20, 255),
            width=6,
        )
    out = OUT / "_calib_photo.png"
    im.save(out)
    ray, _ = model.unproject(np.array([[0.0, H / 2], [W / 2, 0.0]]))
    fov = [2 * np.degrees(np.arccos(r[2] / np.linalg.norm(r))) for r in ray]
    ev = (CALIB / "evaluation.txt").read_text()
    med = float(re.search(r"fit to the images:\s+median ([\d.]+) px", ev).group(1))
    lens = sorted((CALIB / "lensinfo").glob("*.png"))[0]  # the first camera's
    return dict(
        photo=str(out),
        lens=str(lens),
        frame=paths[frame].rsplit("/", 1)[-1],
        corners=len(obs[frame]),
        photos=len(obs),
        fov_h=round(fov[0]),
        fov_v=round(fov[1]),
        median=med,
        cameras=2,
        model=model.__class__.__name__,
    )


def calib_card(a):
    def img(src, h, cap):
        return (
            f'<div style="display:flex;flex-direction:column;align-items:center;gap:12px">'
            f'<img src="file://{src}" style="height:{h}px;border-radius:16px;border:1px solid rgba(255,255,255,.12);'
            f'box-shadow:0 20px 50px rgba(0,0,0,.55)"><div style="font:500 19px F;color:{MUTED}">{cap}</div></div>'
        )

    stats = "".join(
        f'<div class="stat"><b>{v}</b>{t}</div>'
        for v, t in (
            (f"{a['median']:.2f} px", "median fit, both cameras"),
            (f"{a['fov_h']}°", "field of view"),
            (f"{a['photos']}", "photos per camera"),
        )
    )
    models = "".join(
        f'<span class="chip" style="background:{MODEL_COLOUR[m]}1f;border-color:{MODEL_COLOUR[m]}88">'
        f'<span class="dot" style="background:{MODEL_COLOUR[m]}"></span>{MODEL_NAME[m]}'
        f"{'<span style=' + chr(34) + 'font-weight:500;color:' + MUTED + chr(34) + '>' + note + '</span>' if note else ''}</span>"
        for m, note in (
            ("kb", "OpenCV fisheye"),
            ("ds", ""),
            ("eucm", ""),
            ("ucm", ""),
            ("radtan", "OpenCV pinhole"),
        )
    )
    text = (
        f'<div style="width:760px;flex:none"><div class="eyebrow">Camera calibration · 5 lens models</div>'
        f"<h1>Calibrate any lens<br>from board photos</h1>"
        f'<div style="display:flex;flex-wrap:wrap;gap:9px;margin-top:20px">{models}</div>'
        f'{stats}<div class="sub" style="font-size:19px;margin-top:16px">MC-Calib\'s public stereo fisheye photos</div></div>'
    )
    return (
        f'<div class="card wide" style="--a:{TEAL};--a2:{TEAL}33">{text}'
        + img(a["photo"], 450, f"{a['corners']} corners found · rings every 15° off the axis")
        + img(a["lens"], 450, "The lens picture it writes")
        + "</div>"
    )


def convert_runs():
    """ds-msp convert on the sample lens picture, once per target model: the report of each."""
    reps = {}
    with tempfile.TemporaryDirectory() as tmp:
        for m in ("ds", "eucm", "ucm", "radtan"):
            out = Path(tmp) / f"{m}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ds_msp.cli",
                    "convert",
                    "--lensinfo",
                    str(LENS_SAMPLE),
                    "--to",
                    m,
                    "--output",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
            reps[m] = json.loads(out.read_text())["report"]
    return reps


def convert_vis(reps):
    rows = []
    for m, r in reps.items():
        note = f" · central {r['max_fov_deg']:.0f}°" if r.get("max_fov_deg") else ""
        rows.append(
            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:18px;padding:11px 18px;'
            f'border-radius:14px;background:{MODEL_COLOUR[m]}1c;border:1.5px solid {MODEL_COLOUR[m]}88;margin:7px 0">'
            f'<span style="font:700 24px F;color:{MODEL_COLOUR[m]}">{MODEL_NAME[m]}</span>'
            f'<span style="font:700 22px F;white-space:nowrap">{r["fit_rms_px"]:.{3 if r["fit_rms_px"] < 0.1 else 2}f} px RMS{note}</span></div>'
        )
    return (
        f'<div style="display:flex;align-items:center;gap:22px;width:100%">'
        f'<div style="display:flex;flex-direction:column;align-items:center;gap:8px">'
        f'<img src="file://{LENS_SAMPLE}" style="height:300px;border-radius:16px;border:1px solid rgba(255,255,255,.12)">'
        f'<div class="mono" style="font-size:17px;color:{MUTED}">lens.png · Kannala-Brandt</div></div>'
        f'<svg width="60" height="40" style="flex-shrink:0"><path d="M4 20 H50 M38 8 L52 20 L38 32" stroke="{PINK}" '
        f'stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        f'<div style="flex:1">{"".join(rows)}</div></div>'
    )


def card(accent, eyebrow, title, sub, vis, glow=None):
    a2 = (glow or accent) + "33"
    return (
        f'<div class="card" style="--a:{accent};--a2:{a2}"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><div class="sub">{sub}</div><div class="vis">{vis}</div></div>'
    )


def verdict_vis():
    def moved(c):
        return f"moved {SWAP['bad'][c]:.1f}°" if c in SWAP["bad"] else "agrees"

    rows = "".join(
        f'<div style="display:flex;justify-content:space-between;font-size:21px;margin:6px 0">'
        f'<span><span class="dot" style="background:{GREEN};margin-right:10px"></span>'
        f'<span class="mono">{c}</span></span><span style="color:{MUTED}">'
        f"{'reference' if p is None else f'± {p:.2f} mm'}"
        f"{' · weakest' if c == PROCEED['weakest'] else ''}</span></div>"
        for c, p in zip(PROCEED["camera"], PROCEED["pos_mm"])
    )
    bad = "".join(
        f'<div style="display:flex;justify-content:space-between;font-size:21px;margin:6px 0">'
        f'<span><span class="dot" style="background:{CORAL if c in SWAP["bad"] else GREEN};margin-right:10px">'
        f'</span><span class="mono">{c}</span></span><span style="color:{CORAL if c in SWAP["bad"] else MUTED}">'
        f"{moved(c)}</span></div>"
        for c in SWAP["cameras"]
    )
    panel = (
        "background:rgba(255,255,255,.04);border:1.5px solid {c}66;border-radius:20px;"
        "padding:20px 24px;width:400px"
    )
    return (
        f'<div style="display:flex;gap:28px">'
        f'<div style="{panel.format(c=GREEN)}"><div style="font:700 34px B;color:{GREEN}">PROCEED</div>'
        f'<div style="color:{MUTED};font-size:18px;margin:4px 0 8px">exit code 0 · pose uncertainty</div>{rows}</div>'
        f'<div style="{panel.format(c=CORAL)}"><div style="font:700 34px B;color:{CORAL}">DO NOT USE</div>'
        f'<div style="color:{MUTED};font-size:18px;margin:4px 0 8px">exit code 3 · two folders swapped</div>'
        f"{bad}</div></div>"
    )


def rig_grid(ms):
    """The rig's cameras as a grid: each tile is one camera of the run, coloured by its lens model."""
    n = len(ms)
    tiles = "".join(
        f'<div style="background:{MODEL_COLOUR[m]}1f;border:1.5px solid {MODEL_COLOUR[m]}99;border-radius:12px;'
        f'padding:9px 12px;display:flex;align-items:center;gap:10px">'
        f'<svg width="30" height="20" viewBox="0 0 30 20"><rect x="1" y="4" width="20" height="14" rx="3" fill="{MODEL_COLOUR[m]}"/>'
        f'<path d="M21 9 L29 4 V18 L21 13Z" fill="{MODEL_COLOUR[m]}"/></svg>'
        f'<div class="mono" style="font-size:18px;color:{INK}">Cam_{i + 1:03d}</div></div>'
        for i, m in enumerate(ms)
    )
    grid = f'<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:8px;width:100%">{tiles}</div>'
    models = sorted(set(ms), key=lambda m: list(MODEL_COLOUR).index(m))
    return grid, n, models


def rig_vis(svg, n, models):
    legend = "".join(
        f'<span class="chip"><span class="dot" style="background:{MODEL_COLOUR[m]}"></span>'
        f"{MODEL_NAME[m]}</span>"
        for m in models
    )
    return (
        f'<div style="width:100%">{svg}'
        f'<div style="display:flex;gap:10px;margin-top:14px;flex-wrap:wrap">{legend}</div></div>'
    )


def crop(src, box, name):
    from PIL import Image

    out = OUT / name
    Image.open(src).crop(box).save(out)
    return str(out)


def image_vis(src, height, bubble=None):
    top = ""
    if bubble:
        top = (
            f'<div style="align-self:flex-end;background:{AMBER};color:#1b1405;font:700 20px F;'
            f'padding:12px 18px;border-radius:18px 18px 4px 18px;max-width:640px;margin-bottom:12px">{bubble}</div>'
        )
    return (
        f'<div style="display:flex;flex-direction:column;align-items:center;width:100%">{top}'
        f'<img src="file://{src}" style="height:{height}px;border-radius:16px;'
        f'box-shadow:0 20px 50px rgba(0,0,0,.55);border:1px solid rgba(255,255,255,.1)"></div>'
    )


def code_vis(ours, cvp):
    K, N, C, F = SKY, AMBER, DIM, VIOLET
    code = [
        f'<span style="color:{K}">from</span> ds_msp <span style="color:{K}">import</span> convert',
        f'<span style="color:{K}">from</span> ds_msp.models <span style="color:{K}">import</span> DoubleSphereModel, KannalaBrandtModel',
        "",
        f'ds = DoubleSphereModel.<span style="color:{F}">sample</span>()',
        f'pixels, valid = ds.<span style="color:{F}">project</span>(P)        <span style="color:{C}"># 3D point to pixel</span>',
        f'rays, valid = ds.<span style="color:{F}">unproject</span>(pixels)    <span style="color:{C}"># pixel to ray</span>',
        f'_, J_point, J_params, _ = ds.<span style="color:{F}">project_jacobian</span>(P)',
        f'kb, report = <span style="color:{F}">convert</span>(ds, KannalaBrandtModel, width=<span style="color:{N}">1920</span>, height=<span style="color:{N}">1080</span>)',
        f'cv2.fisheye.<span style="color:{F}">projectPoints</span>(P, rvec, tvec, kb.K, kb.distortion)',
    ]
    res = (
        f'<div style="margin-top:14px;display:flex;gap:12px;flex-wrap:wrap">'
        f'<span class="chip" style="color:{TEAL}">DS-MSP ({ours[0]:.3f}, {ours[1]:.3f})</span>'
        f'<span class="chip" style="color:{SKY}">cv2.fisheye ({cvp[0]:.3f}, {cvp[1]:.3f})</span>'
        f'<span class="chip" style="color:{GREEN}">same pixel</span></div>'
    )
    return (
        f'<div style="width:100%"><pre class="mono" style="background:#05070b;border-radius:16px;'
        f"border:1px solid rgba(255,255,255,.08);padding:20px 24px;font-size:18.5px;line-height:1.5;"
        f'color:{INK};white-space:pre">' + "\n".join(code) + f"</pre>{res}</div>"
    )


def stats_html():
    tiles = "".join(
        f'<div style="flex:1;background:radial-gradient(120% 100% at 0% 0%,{c}2e 0%,transparent 60%),{BG};'
        f'border:1.5px solid {c}55;border-radius:24px;padding:30px 30px 28px">'
        f'<div style="font:700 52px/1 B;color:{c};white-space:nowrap">{html.escape(v)}</div>'
        f'<div style="font:700 22px/1.3 F;margin-top:16px">{html.escape(t)}</div>'
        f'<div style="font:500 19px F;color:{MUTED};margin-top:8px">{html.escape(sm)}</div></div>'
        for v, c, t, sm in STATS
    )
    return f'<div style="width:1800px;display:flex;gap:22px">{tiles}</div>'


def render(pages):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        pg = b.new_page(device_scale_factor=1)
        for name, body, sel in pages:
            f = OUT / f"{name}.html"
            f.write_text(
                f"<!doctype html><meta charset=utf-8><style>{FONT_CSS}</style><body>{body}</body>"
            )
            pg.set_viewport_size({"width": 1900, "height": 900})
            pg.goto(f"file://{f}")
            pg.evaluate("document.fonts.ready")
            pg.wait_for_timeout(300)
            pg.locator(sel).first.screenshot(path=str(OUT / f"{name}.png"), omit_background=True)
            f.unlink()
        b.close()


def main():
    svg, n, models = rig_grid(RIG_MODELS)
    ours, cvp = python_result()
    assert np.allclose(ours, cvp, atol=1e-3), (ours, cvp)
    ca = calib_assets()
    pages = [
        ("feature-calibrate", calib_card(ca), ".card"),
        (
            "feature-convert",
            card(
                PINK,
                "Lens conversion",
                "Change lens model, no photos",
                "Drop the lens picture a calibration writes and pick a model.",
                convert_vis(convert_runs()),
            ),
            ".card",
        ),
        (
            "feature-rig",
            card(
                INDIGO,
                "Any lens · any rig",
                f"{n} cameras, {len(models)} lens models, one run",
                "One camera, a stereo pair or a large rig, each camera with its own lens model.",
                rig_vis(svg, n, models),
            ),
            ".card",
        ),
        (
            "feature-verdict",
            card(
                GREEN,
                "Human first",
                "A verdict, in your camera names",
                "Every rig run says whether to use it, and which camera to fix.",
                verdict_vis(),
            ),
            ".card",
        ),
        (
            "feature-assistant",
            card(
                AMBER,
                "Agentic",
                "Ask your coding assistant",
                "Claude Code, Codex or Gemini CLI run DS-MSP and explain the verdict.",
                image_vis(
                    crop(
                        ROOT / "docs/assets/how-to/assistant/03-answer.webp",
                        (0, 0, 960, 510),
                        "_assistant.png",
                    ),
                    345,
                    "Calibrate the cameras in captures/rig_0412. Which camera is weakest?",
                ),
            ),
            ".card",
        ),
        (
            "feature-hardware",
            card(
                VIOLET,
                "Interoperable",
                "Take it to hardware",
                "TI LDC meshes, Isaac Sim lens tables, Kalibr and OpenCV, with the error measured.",
                image_vis(str(HERE / "hardware.webp"), 360),
            ),
            ".card",
        ),
        (
            "feature-python",
            card(
                SKY,
                "Beyond calibration",
                "Your own 2D and 3D code",
                "Project, unproject, derivatives, PnP and triangulation, interchangeable with OpenCV.",
                code_vis(ours, cvp),
            ),
            ".card",
        ),
        ("evidence", stats_html(), "body > div"),
    ]
    render(pages)
    for f in OUT.glob("_*.png"):
        f.unlink()
    (OUT / "cards.json").write_text(
        json.dumps(
            {
                "calibrate": ca,
                "rig": {"cameras": n, "models": models},
                "pixel": {"ds_msp": ours.tolist(), "cv2": cvp.tolist()},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
