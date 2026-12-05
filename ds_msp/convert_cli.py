"""``ds-msp convert``: re-derive a calibrated camera as another model from its ``lensinfo``.

    ds-msp convert --lensinfo out/lensinfo.dsl --to eucm
    ds-msp convert --lensinfo out/lens.png --to ds --output ds.json
    ds-msp convert --lensinfo screenshot.png --to kb --output camchain_kb.yaml
    ds-msp convert --lensinfo out/lensinfo.dsl --png lens_share.png --qr
    ds-msp convert --lensinfo out/lensinfo.dsl --to ds --dsl ds.dsl --png ds.png

``lensinfo.dsl`` / ``lens.png`` are written by ``ds-msp-calibrate`` (see :mod:`ds_msp.io.lensinfo`).
A screenshot decodes only from a picture written with ``--qr``.

A pinhole target (``radtan``) has no image for rays at or beyond 90 deg off the optical axis, so
from a wide fisheye it is fitted over a central field of view only: by default the widest one
it fits within ``--fov-tol`` px, or the one given with ``--max-fov``. What was left out is
printed. A fitted parameter that ends at the edge of the model's valid range, and a fit that
stopped at its ``--max-nfev`` evaluation cap, are printed as notes. A fit that is not plausible (RMS over a quarter of the image diagonal) is not written
and the command exits with status 1. Bad input (a picture without QR codes, a missing file, an
unknown model) is reported as one ``error:`` line and the command exits with status 2.

With ``--to``, ``--dsl``/``--png`` write the converted lens as a lensinfo file and picture. That
file keeps the original calibration unchanged next to the converted lens, so converting it again
starts from the original: a chain of conversions gives what one conversion of the original gives.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    ap.add_argument("--max-fov", type=float, dest="max_fov_deg", metavar="DEG",
                    help="fit only the corners within this full field of view (degrees); by "
                         "default a pinhole target gets the widest one it fits within --fov-tol")
    ap.add_argument("--fov-tol", type=float, default=1.0, dest="fov_tol_px", metavar="PX",
                    help="fit RMS the automatic field of view of a pinhole target must reach "
                         "(default 1.0 px)")
    ap.add_argument("--max-nfev", type=int, default=100, dest="max_nfev",
                    help="bundle-adjustment evaluation cap (default 100)")
    ap.add_argument("--png", type=Path,
                    help="write a lens.png picture: of the converted lens with --to, else of the "
                         "input lensinfo")
    ap.add_argument("--dsl", type=Path,
                    help="with --to: write the converted lens as a lensinfo file (the original "
                         "calibration is kept in it, so it converts again from the original)")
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
    if args.dsl is not None and args.target is None:
        ap.error("--dsl needs --to MODEL")
    try:
        return _convert(args)
    except (ValueError, FileNotFoundError) as exc:
        # Bad input (an unreadable picture, a missing file or folder, an unknown model) is for
        # the user to fix: say what it is in one line. Anything else is a bug and keeps its trace.
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _convert(args: argparse.Namespace) -> int:
    if args.target is not None:
        from .models.registry import canonical_name

        try:
            canonical_name(args.target)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from None
    from .io.lensinfo import encode, read_lensinfo

    from .io.lens_png import encode_png

    info = read_lensinfo(args.lensinfo)
    if args.target is None:
        encode_png(encode(info), args.png, qr=args.qr)
        print(f"wrote {args.png}" + (" (with QR codes)" if args.qr else ""))
        return 0
    from .adapt.lensinfo import convert_from_lensinfo, converted_lensinfo

    if info.converted is not None:
        print(f"note: this file holds {info.converted.model}, converted from a {info.model} "
              f"calibration; converting from the original {info.model} calibration")

    model, report = convert_from_lensinfo(info, args.target, max_nfev=args.max_nfev,
                                          max_fov_deg=args.max_fov_deg,
                                          fov_tol_px=args.fov_tol_px)
    print(f"{info.model} -> {model.name}  ({info.width}x{info.height}, {report['n_views']} views, "
          f"{report['n_corners']} corners, {report['seconds']:.2f} s)")
    print(f"fit: {report['fit_rms_px']:.3f} px RMS, median {report['median_px']:.3f}, "
          f"95% under {report['p95_px']:.3f} px; up to {report['fit_reach_deg']:.1f} deg off axis")
    for row in report.get("fov_sweep", []):
        fov = "all" if row["max_fov_deg"] is None else f"{row['max_fov_deg']:g} deg"
        print(f"  field of view {fov:>8}: {row['fit_rms_px']:.4g} px RMS over {row['n_corners']} corners")
    for note in report.get("notes", []):
        print("note: " + note)
    if report["warning"]:
        print(("error: " if not report["converged"] else "note: ") + report["warning"])
    if not report["converged"]:
        return 1
    print("params: " + ", ".join(f"{float(v):.6g}" for v in model.params))
    if args.dsl is not None or args.png is not None:
        blob = converted_lensinfo(info, model, report)
        if args.dsl is not None:
            args.dsl.write_bytes(blob)
            print(f"wrote {args.dsl} ({len(blob)} B)")
        if args.png is not None:
            encode_png(blob, args.png, qr=args.qr)
            print(f"wrote {args.png}" + (" (with QR codes)" if args.qr else ""))
    if args.output:
        _write_result(args.output, model, info, report)
        print(f"wrote {args.output}")
    return 0


def main() -> None:
    raise SystemExit(run())
