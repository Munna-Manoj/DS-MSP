"""Config-driven single-camera intrinsics calibration.

The ``ds_msp.calib`` analogue of ``ds_msp.rig.cli`` — gives ``pip install ds-msp`` a real
``ds-msp-calibrate`` console command with no repo clone needed. Board type (checkerboard /
ChArUco / AprilGrid), board geometry, and camera model are just configuration; detection is a
swappable front end (:mod:`ds_msp.calib.board`) feeding the one shared, model-agnostic
bundle-adjustment backend (:func:`ds_msp.calib.single_camera.calibrate_camera`).

Examples
--------
  # one-off CLI flags, no config file
  ds-msp-calibrate ./images --board checkerboard --rows 5 --cols 6 --square-size 0.025 --model ds

  # config-driven, MC-Calib-style
  ds-msp-calibrate --init-config calib_config.yml   # write a starter config
  ds-msp-calibrate --config calib_config.yml
  ds-msp-calibrate --config calib_config.yml --set board.rows=7 --set save_path=/abs/out
"""

from __future__ import annotations

import argparse
import importlib.resources
import os
import shutil
import sys

from . import report as rpt
from .config import BoardConfig, CalibConfig, IsaacLutConfig, LdcConfig, build_board, load_config
from .single_camera import calibrate_camera

def _find_images(images_path, pattern):
    """``(photos, notes)``: the photos of ``images_path`` that match ``pattern``, chosen as Studio
    and the rig run choose them (:func:`ds_msp.detect.photo_set.split_folder`), and one sentence
    on the files left out, if any."""
    from ..detect.photo_set import left_out_note, split_folder

    photos, left_out = split_folder(images_path, pattern)
    return photos, left_out_note(os.path.basename(os.path.normpath(images_path)), left_out)


def _image_size(files):
    """The size of the first of ``files`` that decodes (a photo damaged inside passes the check
    of :func:`_find_images` and does not)."""
    import cv2
    for path in files:
        img = cv2.imread(path)
        if img is not None:
            h, w = img.shape[:2]
            return w, h
    raise SystemExit(f"none of the {len(files)} images can be decoded")


def _write_record(cfg: CalibConfig, result, files, w: int, h: int) -> str:
    """Write ``intrinsics.json`` (FR-CALIB-011) beside the camchain: the lens, the board and
    detector settings, the reprojection statistics and the SHA-256 of every input image.
    There is no held-out check in this run, so the record is ``provisional``."""
    from dataclasses import asdict

    from .config import charuco_detector
    from ..io.intrinsics_record import (FILE_NAME, IntrinsicsRecord, source_commit,
                                        write_intrinsics_record)

    board = asdict(cfg.board)
    detector = {"charuco_detector": charuco_detector(cfg.board),
                "legacy": bool(cfg.board.legacy)} if cfg.board.type == "charuco" else {}
    stats = {"mean_px": result["mean_px"], "median_px": result["median_px"],
             "p95_px": result["p95_px"], "rms_px": result["rms_px"],
             "n_frames": result["n_images_detected"], "n_corners": result["n_obs"]}
    record = IntrinsicsRecord.from_model(result["model"], w, h, stats=stats, board=board,
                                         detector=detector, images=files,
                                         source_commit=source_commit())
    return str(write_intrinsics_record(record, os.path.join(cfg.save_path, FILE_NAME)))


def _write_lensinfo(cfg: CalibConfig, result, w: int, h: int) -> None:
    """Write ``lensinfo.dsl`` (and ``lens.png``): the 1 KB export from which
    ``ds-msp convert --lensinfo`` re-derives this camera as another model, within about 1% of
    calibrating that model directly on the tested cameras (see :mod:`ds_msp.io.lensinfo`).
    The calibration's robust corner noise is recorded with it."""
    from ..io.lensinfo import build_lensinfo, residual_scale, write_lensinfo

    X, V, P = result["X_world_list"], result["visibility_list"], result["poses"]
    U = result.get("keypoints_list")
    scale = residual_scale(result["model"], X, U, V, P) if U is not None else 0.0
    try:
        blob = build_lensinfo(result["model"], X, V, P, w, h, robust_scale=scale)
    except ValueError as exc:                    # e.g. a non-planar or non-lattice target
        print(f"note: lensinfo not written ({exc})")
        return
    path = write_lensinfo(os.path.join(cfg.save_path, "lensinfo.dsl"), blob)
    print(f"  Lens fingerprint ({len(blob)} B)\n    {path}")
    if cfg.lensinfo_png:
        from ..io.lens_png import encode_png

        png = os.path.join(cfg.save_path, "lens.png")
        encode_png(blob, png, qr=cfg.lensinfo_png_qr)
        print(f"  Lens picture\n    {png}")


#: Settings that change neither the result nor what is written into it.
_KEY_DROP = ("images_path", "save_path", "verbose", "output_dir")
AGAIN_HINT = "To calibrate them again, run with --again and a new save_path."


def _run(cfg: CalibConfig, *, pass_px: float, warn_px: float, again: bool = False) -> int:
    """Shared tail for both entry points: find images, detect + calibrate (live progress,
    one enclosing Stage banner), report, save. Returns the process exit code (0 PASS/WARN,
    1 FAIL) so a CI/cron caller can tell success from failure without parsing text.

    Before any work ``save_path`` must hold no result (a result is never replaced), and when
    these photos were already calibrated with these settings and this release
    (:mod:`ds_msp.io.results_ledger`), the earlier result is shown, nothing runs, and its exit
    code is returned; ``again`` runs anyway. A saved result is recorded in the ledger."""
    from ..io import results_ledger as ledger
    if not cfg.images_path:
        raise SystemExit("no images directory given (config's images_path, or the CLI's "
                         "positional argument)")
    try:
        ledger.check_free(cfg.save_path, "camera")
    except ledger.ResultExists as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    files, notes = _find_images(cfg.images_path, cfg.pattern)
    for note in notes:
        print(f"[ds-msp] {note}", file=sys.stderr)
    if not files:
        raise SystemExit(f"no images found under {cfg.images_path} matching {cfg.pattern!r}")
    key = None
    if ledger.ledger_dir() is not None:
        key = _key(cfg, files, pass_px, warn_px)
        earlier = None if again else ledger.lookup(key)
        if earlier is not None:
            print("DS-MSP | Camera calibration")
            print(ledger.already_text(earlier, AGAIN_HINT))
            return int(earlier["exit_code"])
    w, h = _image_size(files)
    board = build_board(cfg)

    print("DS-MSP | Camera calibration")
    print(f"  Board:  {cfg.board.type}\n  Model:  {cfg.camera_model}")
    print(f"  Images: {len(files)} at {w} x {h} px")
    progress_cb = rpt.make_detect_progress(verbose=cfg.verbose)
    with rpt.Stage("calibrating", verbose=cfg.verbose):
        result = calibrate_camera(board, files, cfg.camera_model, w, h, progress_cb=progress_cb,
                                  robust=cfg.robust, robust_scale=cfg.robust_scale, gnc=cfg.gnc,
                                  multi_start=cfg.multi_start, n_restarts=cfg.n_restarts,
                                  seed=cfg.seed, max_nfev=cfg.max_nfev, verbose=0)

    overall = rpt.ErrorStats.from_result(result)
    level, message = rpt.verdict(overall, pass_px=pass_px, warn_px=warn_px)
    print()
    rpt.print_report(cfg.board.type, cfg.camera_model, result["n_images_detected"],
                     result["n_images_total"], overall, level, message)

    if cfg.save_path:
        os.makedirs(cfg.save_path, exist_ok=True)
        if cfg.output_format == "kalibr":
            from ..io.kalibr import save_kalibr
            out_path = os.path.join(cfg.save_path, "camchain.yaml")
            save_kalibr(result["model"], out_path, w, h)
            print(f"\nSaved files\n  Calibration\n    {out_path}")
            record_path = _write_record(cfg, result, files, w, h)
            print(f"  Intrinsics record\n    {record_path}")
            if cfg.lensinfo:
                _write_lensinfo(cfg, result, w, h)
        else:
            raise SystemExit(f"unknown output_format {cfg.output_format!r} (only 'kalibr' "
                             f"is supported today)")

    if cfg.isaac_lut.enabled:
        from ..isaac_sim import export_lut

        if cfg.isaac_lut.output_dir:
            lut_dir = cfg.isaac_lut.output_dir
            if not os.path.isabs(lut_dir):
                lut_dir = os.path.join(cfg.save_path or os.getcwd(), lut_dir)
        elif cfg.save_path:
            lut_dir = os.path.join(cfg.save_path, "isaac_lut")
        else:
            raise SystemExit(
                "Isaac LUT export needs save_path/--save-dir or --lut-output-dir"
            )
        texture_width = cfg.isaac_lut.texture_width or w
        texture_height = cfg.isaac_lut.texture_height or h
        bundle = export_lut(
            result["model"], w, h, lut_dir,
            texture_width=texture_width,
            texture_height=texture_height,
            overwrite=cfg.isaac_lut.overwrite,
        )
        print(f"wrote Isaac LUT manifest {bundle.manifest}")

    if cfg.ldc.enabled:
        from ..ldc import export_ldc

        if cfg.ldc.output_dir:
            ldc_dir = cfg.ldc.output_dir
            if not os.path.isabs(ldc_dir):
                ldc_dir = os.path.join(cfg.save_path or os.getcwd(), ldc_dir)
        elif cfg.save_path:
            ldc_dir = os.path.join(cfg.save_path, "ldc")
        else:
            raise SystemExit("LDC export needs save_path/--save-dir or --ldc-output-dir")
        out_size = (cfg.ldc.output_width or w, cfg.ldc.output_height or h)
        done = export_ldc(
            result["model"], (w, h), ldc_dir, "cam0", output_size=out_size,
            downsample_factor=cfg.ldc.downsample_factor, balance=cfg.ldc.balance,
            overwrite=cfg.ldc.overwrite,
            source={"file": "camchain.yaml" if cfg.save_path else None,
                    "format": "kalibr", "camera": "cam0"},
        )
        acc = done.accuracy
        worst = "n/a" if acc["max_px"] is None else f"{acc['max_px']:.3f}"
        print(f"wrote LDC mesh {done.files.record} (worst mesh error {worst} px)")
        for note in done.notes:
            print(f"  note: {note}")
    code = 0 if level in ("PASS", "WARN") else 1
    if key is not None and cfg.save_path and os.path.isdir(cfg.save_path):
        ledger.record(key, cfg.save_path, "camera", code, level)
    return code


def main() -> None:
    """Entry point for the ``ds-msp-calibrate`` console script.

    Parses CLI arguments (see the module docstring for usage), then dispatches to one of
    three modes: write a starter config (``--init-config``), run from a config file
    (``--config``, with optional ``--set key=value`` overrides), or run from plain CLI
    flags (board type/geometry + camera model + images directory). Calls
    :func:`sys.exit`/raises :class:`SystemExit` with the process exit code from
    :func:`_run` (``0`` on PASS/WARN, ``1`` on FAIL) so a CI/cron caller can detect
    calibration quality without parsing stdout.

    Raises
    ------
    SystemExit
        On missing/invalid arguments (e.g. no images directory or config given), on an
        unreadable first image, or with the run's own exit code once calibration
        completes.
    """
    ap = _parser()
    args = ap.parse_args()

    if args.init_config:
        cfgdir = importlib.resources.files("ds_msp.calib") / "configs"
        with importlib.resources.as_file(cfgdir / "calib_config.template.yml") as src:
            shutil.copyfile(src, args.init_config)
        print(f"wrote base calib_config template to: {args.init_config}")
        return

    cfg = _config_of(args, ap)
    raise SystemExit(_run(cfg, pass_px=args.pass_px, warn_px=args.warn_px, again=args.again))


def _parser() -> argparse.ArgumentParser:
    """The command line of ``ds-msp-calibrate``."""
    ap = argparse.ArgumentParser(description="Calibrate one camera from photos of a calibration board.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images_dir", nargs="?", help="folder of calibration images")
    ap.add_argument("--config", help="calib_config.yml — drive the whole run from it")
    ap.add_argument("--init-config", metavar="PATH", dest="init_config",
                    help="write a starter calib_config.yml template to PATH and exit")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="override a config value (repeatable, dotted keys), "
                         "e.g. --set board.rows=7")
    ap.add_argument("--board", choices=["checkerboard", "charuco", "aprilgrid"],
                    default="checkerboard",
                    help="board type (non-config mode; not recommended for extreme fisheye "
                         "— prefer charuco/aprilgrid beyond ~120 degrees FOV)")
    ap.add_argument("--rows", type=int, default=0,
                    help="interior corner rows (checkerboard/charuco)")
    ap.add_argument("--cols", type=int, default=0,
                    help="interior corner cols (checkerboard/charuco)")
    ap.add_argument("--square-size", type=float, default=0.0, dest="square_size")
    ap.add_argument("--model", default="ds", help="camera model name (default ds)")
    ap.add_argument("--pattern", default="*", help="glob pattern for image files")
    ap.add_argument("--save-dir", default=None, dest="save_dir",
                    help="output dir for the calibrated intrinsics (Kalibr camchain.yaml); "
                         "overrides save_path from --config")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress live detection progress + stage banners")
    ap.add_argument("--pass-px", type=float, default=rpt.DEFAULT_PASS_PX, dest="pass_px",
                    help=f"median-px verdict PASS threshold (default {rpt.DEFAULT_PASS_PX})")
    ap.add_argument("--warn-px", type=float, default=rpt.DEFAULT_WARN_PX, dest="warn_px",
                    help=f"median-px verdict WARN threshold (default {rpt.DEFAULT_WARN_PX})")
    ap.add_argument("--isaac-lut", action="store_true",
                    help="also export an Isaac Sim OmniLensDistortionLutAPI bundle")
    ap.add_argument("--lut-output-dir", dest="lut_output_dir",
                    help="Isaac LUT directory (default: <save-dir>/isaac_lut)")
    ap.add_argument("--lut-texture-size", nargs=2, type=int,
                    metavar=("WIDTH", "HEIGHT"), dest="lut_texture_size",
                    help="Isaac LUT texture size (default: calibrated image size)")
    ap.add_argument("--lut-overwrite", action="store_true",
                    help="replace an existing content-matched Isaac LUT bundle")
    ap.add_argument("--no-lensinfo", action="store_true", dest="no_lensinfo",
                    help="do not write lensinfo.dsl / lens.png (the conversion-ready export)")
    ap.add_argument("--again", action="store_true",
                    help="calibrate even when these photos were already calibrated with these "
                         "settings (the earlier result is shown and nothing runs otherwise); "
                         "the output folder must still hold no result")
    ap.add_argument("--ldc", action="store_true",
                    help="also export a TI LDC mesh (default folder: <save-dir>/ldc)")
    ap.add_argument("--ldc-output-dir", dest="ldc_output_dir",
                    help="LDC mesh directory (default: <save-dir>/ldc)")
    return ap


def _config_of(args, ap) -> CalibConfig:
    """The run's settings from the parsed command line: a config file with its ``--set`` items
    and flags, or the flags alone."""
    if args.config:
        sets = {}
        for kv in args.set or []:
            k, _, v = kv.partition("=")
            sets[k.strip()] = v.strip()
        cfg = load_config(args.config, sets or None)
        if args.quiet:
            cfg.verbose = False
        if args.save_dir:                       # an explicit flag wins over save_path
            cfg.save_path = args.save_dir
        if args.isaac_lut:
            cfg.isaac_lut.enabled = True
        if args.lut_output_dir:
            cfg.isaac_lut.output_dir = args.lut_output_dir
        if args.lut_texture_size:
            cfg.isaac_lut.texture_width, cfg.isaac_lut.texture_height = args.lut_texture_size
        if args.lut_overwrite:
            cfg.isaac_lut.overwrite = True
        if args.ldc:
            cfg.ldc.enabled = True
        if args.ldc_output_dir:
            cfg.ldc.output_dir = args.ldc_output_dir
        if args.no_lensinfo:
            cfg.lensinfo = False
        return cfg

    if not args.images_dir:
        ap.error("provide an images directory or --config calib_config.yml")

    cfg = CalibConfig(board=BoardConfig(type=args.board, rows=args.rows, cols=args.cols,
                                        square_size=args.square_size),
                      camera_model=args.model, images_path=args.images_dir,
                      pattern=args.pattern, save_path=args.save_dir, verbose=not args.quiet,
                      isaac_lut=IsaacLutConfig(
                          enabled=args.isaac_lut,
                          output_dir=args.lut_output_dir,
                          texture_width=args.lut_texture_size[0] if args.lut_texture_size else 0,
                          texture_height=args.lut_texture_size[1] if args.lut_texture_size else 0,
                          overwrite=args.lut_overwrite,
                      ),
                      ldc=LdcConfig(enabled=args.ldc, output_dir=args.ldc_output_dir),
                      lensinfo=not args.no_lensinfo)
    return cfg



def _key(cfg: CalibConfig, files, pass_px: float, warn_px: float) -> str:
    from dataclasses import asdict

    from ..io import results_ledger as ledger
    return ledger.capture_key("camera", {"0": [os.path.abspath(f) for f in files]},
                              {"config": asdict(cfg), "pass_px": pass_px, "warn_px": warn_px},
                              drop=_KEY_DROP)


def earlier_result(argv):
    """The ledger entry of an earlier run of exactly what ``ds-msp-calibrate`` with the
    arguments ``argv`` would calibrate, or ``None``. The assistant tools ask this before they
    start a run."""
    from ..io import results_ledger as ledger
    ap = _parser()
    args = ap.parse_args(list(argv))
    cfg = _config_of(args, ap)
    if ledger.ledger_dir() is None or not cfg.images_path:
        return None
    files, _notes = _find_images(cfg.images_path, cfg.pattern)
    return ledger.lookup(_key(cfg, files, args.pass_px, args.warn_px)) if files else None


if __name__ == "__main__":
    main()
