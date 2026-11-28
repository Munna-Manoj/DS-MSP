"""``ds-msp convert``: re-derive a calibrated camera as another model from its ``lensinfo``.

    ds-msp convert --lensinfo out/lensinfo.dsl --to eucm
    ds-msp convert --lensinfo out/lens.png --to ds --output ds.json
    ds-msp convert --lensinfo screenshot.png --to kb --output camchain_kb.yaml
    ds-msp convert --lensinfo out/lensinfo.dsl --png lens_share.png --qr

``lensinfo.dsl`` / ``lens.png`` are written by ``ds-msp-calibrate`` (see :mod:`ds_msp.io.lensinfo`).
A screenshot decodes only from a picture written with ``--qr``. The 1 KB file gives a result
within ~1% RMSE of calibrating the target model directly on the original images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def build_parser(prog: str = "ds-msp convert") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description=(
        "Convert a calibrated camera to another camera model from its lensinfo export "
        "(lensinfo.dsl, lens.png, or a screenshot of a lens.png written with QR codes)."))
    ap.add_argument("--lensinfo", type=Path, required=True,
                    help="lensinfo.dsl, lens.png, or a screenshot of a QR lens.png")
    ap.add_argument("--to", dest="target",
                    help="target model name (ds, eucm, ucm, kb, radtan, ...)")
    ap.add_argument("--output", type=Path,
                    help="write the result: .json (model, params, size, report) or "
                         ".yaml/.yml (Kalibr camchain)")
    ap.add_argument("--max-nfev", type=int, default=100, dest="max_nfev",
                    help="bundle-adjustment evaluation cap (default 100)")
    ap.add_argument("--png", type=Path,
                    help="also write the lens.png picture of this lensinfo to this path")
    ap.add_argument("--qr", action="store_true",
                    help="with --png: add QR codes so a screenshot of the picture still decodes")
    return ap


def _write_result(path: Path, model, info, report) -> None:
    params = [float(v) for v in model.params]
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps({"model": model.name, "params": params,
                                    "width": info.width, "height": info.height,
                                    "source_model": info.model, "report": report}, indent=2))
    else:
        from .io.kalibr import save_kalibr
        save_kalibr(model, str(path), info.width, info.height)


def run(argv: Sequence[str] | None = None, prog: str = "ds-msp convert") -> int:
    ap = build_parser(prog)
    args = ap.parse_args(argv)
    if args.target is None and args.png is None:
        ap.error("give --to MODEL, --png PATH, or both")
    if args.qr and args.png is None:
        ap.error("--qr needs --png PATH")
    from .io.lensinfo import encode, read_lensinfo

    info = read_lensinfo(args.lensinfo)
    if args.png is not None:
        from .io.lens_png import encode_png
        encode_png(encode(info), args.png, qr=args.qr)
        print(f"wrote {args.png}" + (" (with QR codes)" if args.qr else ""))
    if args.target is None:
        return 0
    from .adapt.lensinfo import convert_from_lensinfo

    model, report = convert_from_lensinfo(info, args.target, max_nfev=args.max_nfev)
    print(f"{info.model} -> {model.name}  ({info.width}x{info.height}, {report['n_views']} views, "
          f"{report['n_corners']} corners, {report['seconds']:.2f} s)")
    print("params: " + ", ".join(f"{float(v):.6g}" for v in model.params))
    if args.output:
        _write_result(args.output, model, info, report)
        print(f"wrote {args.output}")
    return 0


def main() -> None:
    raise SystemExit(run())
