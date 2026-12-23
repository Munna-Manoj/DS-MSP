"""Calibrate a multi-camera rig on an MC-Calib dataset and write MC-Calib-format output.

The DS-MSP analogue of MC-Calib's ``apps/calibrate``: pick a camera model per camera (like
the config's ``camera_models`` / ``distortion_per_camera``), optimize intrinsics+extrinsics or
extrinsics-only (``--fix-intrinsics``), and save ``calibrated_cameras_data.yml`` +
``calibrated_objects_data.yml`` + ``calibrated_objects_pose_data.yml`` in MC-Calib's exact
schema. Reuses MC-Calib's detected keypoints (identical 2D inputs) so the rig *math* is what
is exercised.

This is the real CLI logic behind two entry points:

* ``pip install ds-msp`` gives you the ``ds-msp-calibrate-rig`` console command directly
  (a ``[project.scripts]`` entry point registered in ``pyproject.toml``, ``main`` below).
* A git-clone checkout can still run ``python scripts/calibrate_rig.py ...`` -- that file is
  now a thin wrapper delegating here, kept for repo-root convenience.

Only ``ds_msp*`` ships in the wheel (``scripts/`` does not), so this had to live inside the
package for pip-only users to have a CLI at all -- ``--init-config``/``--init-intrinsics``
below resolve their templates via :mod:`importlib.resources` against ``ds_msp.rig.configs``
(shipped as package data) rather than a path relative to this file's location on disk, so it
works identically whether installed from a wheel, an sdist, or an editable checkout.

Examples
--------
  # one model for all cameras
  ds-msp-calibrate-rig ../MC-Calib/Blender_Images/Scenario_1 --model ds

  # a different model per camera (camera 0 -> radtan, 1 -> double_sphere, 2 -> ucm, ...)
  ds-msp-calibrate-rig <scn> --models radtan,double_sphere,ucm

  # random valid model per camera (pinhole pool); extrinsics + intrinsics
  ds-msp-calibrate-rig <scn> --random pinhole --seed 0

  # MC-Calib style: drive everything from one config file (raw images or keypoints)
  ds-msp-calibrate-rig --init-config calib_param.yml   # write a starter config
  ds-msp-calibrate-rig --config calib_param.yml
  ds-msp-calibrate-rig --config calib_param.yml --set root_path=/abs/Images --set save_path=/abs/out
"""
from __future__ import annotations

import argparse
import importlib.resources
import os
import sys
import warnings

from .._terminal import terminal_width
from ..io.mccalib import load_scenario
from . import provenance as prov
from . import report as rpt
from .accuracy import load_accuracy_profile
from .pipeline import CalibrationRefused, calibrate_scenario, random_model_assignment


def _report_and_exit_code(rig, scn, models, save_dir, *, pass_px, warn_px, html_path,
                          audit=None, certificate=None, covariance=None, metrics=None,
                          output_paths=None, manifest=None, lens=None, crossval=None,
                          detector=None, decision=None, validation=None,
                          lens_consistency=None, refused=False, acceptance=None,
                          length_unit=None):
    """Shared tail for both entry points: assemble the full calibration deliverable ONCE
    (:func:`ds_msp.rig.report.full_report_data` — capture summary, error distributions +
    training-fit verdict, calibrated intrinsics/extrinsics with 1σ when covariance is on,
    checks (audit + certificate),
    reference comparisons, output listing), print a width-aware evaluation, and persist
    the full content as ``calibration_report.txt`` + ``calibration_report.json`` beside
    the MC-Calib output (plus the interactive HTML digital twin). Returns the process exit
    code of the decision (:func:`ds_msp.rig.decision.decide`): 0 PROCEED, 2 PROCEED WITH
    CAUTION, 3 DO NOT USE (1 is left for errors). Without a decision (older callers) it falls
    back to the training-fit verdict: 0 PASS/WARN, 1 FAIL. A refused run (``refused``) writes
    ``calibration_refused_report.*`` so an accepted report in the same folder is kept."""
    per_cam, overall = rpt.camera_and_overall_stats(rig, scn.object_obs)
    level, message = rpt.verdict(overall, pass_px=pass_px, warn_px=warn_px)
    files = dict(output_paths or {})
    if save_dir:
        files.setdefault("mccalib_output_dir", save_dir)
        stem = "calibration_refused_report" if refused else "calibration_report"
        files["calibration_report_txt"] = os.path.join(save_dir, f"{stem}.txt")
        files["calibration_report_json"] = os.path.join(save_dir, f"{stem}.json")
        files["calibration_manifest_json"] = os.path.join(
            save_dir, "calibration_refused_manifest.json" if refused else prov.MANIFEST_NAME)
    if html_path:
        files["interactive_html"] = html_path
    if manifest is None:
        manifest = prov.build_manifest(scn, configuration={"entrypoint": "rig-python-api"})
    data = rpt.full_report_data(rig, scn, models, per_cam, overall, level, message,
                                metrics=metrics, audit=audit, certificate=certificate,
                                lens=lens, crossval=crossval,
                                covariance=covariance, provenance=prov.summary(manifest),
                                output_files=files, detector=detector, decision=decision,
                                validation=validation, lens_consistency=lens_consistency,
                                fixed_intrinsics=(acceptance or {}).get("fixed_intrinsics"))
    if length_unit:
        data["length_unit"] = length_unit
    from .evaluation import EVALUATION_NAME, render_evaluation

    page = None
    if save_dir and not refused:
        page = render_evaluation(data, acceptance, length_unit)
        files["evaluation_txt"] = os.path.join(save_dir, EVALUATION_NAME)
    print()
    # Keep the persisted table stable; adapt the terminal view to the actual width.
    terminal_page = render_evaluation(data, acceptance, length_unit, width=terminal_width())
    if refused:
        terminal_page = terminal_page.replace("calibration_report.txt",
                                               "calibration_refused_report.txt")
    if not save_dir:
        terminal_page = terminal_page.replace("Full details: calibration_report.txt",
                                               "No result folder was saved.")
    print(terminal_page)
    if html_path and not refused:
        rpt.write_html_report(html_path, rig, scn, models, per_cam, overall, level, message,
                              metrics=metrics)

    if save_dir:
        paths = rpt.write_report_files(save_dir, data, refused=refused)
        if page is not None:
            with open(files["evaluation_txt"], "w") as f:
                f.write(page + "\n")
            paths["evaluation_txt"] = files["evaluation_txt"]
        manifest_path = prov.write_manifest(files["calibration_manifest_json"], manifest,
                                            {**files, **paths})
        print("\nSaved files")
        for label, path in (("Full report", paths['report_txt']),
                            ("Report data", paths['report_json']),
                            ("Evaluation", paths.get('evaluation_txt')),
                            ("Manifest", manifest_path),
                            ("Browser report", html_path if not refused else None)):
            if path:
                print(f"  {label}\n    {path}")
        if not refused:
            print("\nNext step")
            print(_studio_hint(save_dir))
    if decision is not None:
        return int(decision["exit_code"])
    return 0 if level in ("PASS", "WARN") else 1


AGAIN_HINT = "To calibrate them again, run with --again and a new save_path."


def _overrides(sets):
    """``--set KEY=VALUE`` items as the config loader takes them."""
    overrides = {}
    for kv in sets or []:
        k, _, v = kv.partition("=")
        overrides[k.strip()] = [s.strip() for s in v.split(",")] if k.strip() == "camera_models" \
            else v.strip()
    return overrides


def earlier_result(config_path, sets=None, *, pass_px=rpt.DEFAULT_PASS_PX,
                   warn_px=rpt.DEFAULT_WARN_PX, bridge_graph="legacy"):
    """The ledger entry of an earlier run of exactly what ``ds-msp-calibrate-rig --config
    config_path`` with these ``--set`` items and options would calibrate, or ``None``. Studio
    and the assistant tools ask this before they start a run. Raises ``ResultExists`` when the
    config's ``save_path`` already holds a result."""
    return _before_run(config_path, _overrides(sets),
                       {"pass_px": pass_px, "warn_px": warn_px, "bridge_graph": bridge_graph},
                       again=False)[1]


def _before_run(config_path, overrides, extra, *, again):
    """What is checked before any work: the output folder holds no result
    (:func:`ds_msp.io.results_ledger.check_free`, raises ``ResultExists``), and whether these
    photos were already calibrated with these settings. Returns ``(key, earlier entry)``."""
    from ..io import results_ledger as ledger
    from .calib_param import load_config
    from .results_key import rig_key
    with warnings.catch_warnings():                 # the run itself shows the config warnings
        warnings.simplefilter("ignore")
        cfg = load_config(config_path, overrides or None)
    ledger.check_free(cfg.save_path, "rig")
    if ledger.ledger_dir() is None:
        return None, None
    key = rig_key(cfg, extra)
    return key, (None if again else ledger.lookup(key))


def _run_config(config_path, sets, *, pass_px, warn_px, report_path, progress_path=None,
                bridge_graph="legacy", again=False):
    """MC-Calib-compatible single-file entry: parse calib_param.yml and run. ``progress_path``
    also writes the machine-readable progress log (:mod:`ds_msp.rig.progress`); it does not
    enter the run manifest, since it changes nothing about the result.

    Before any work the output folder must hold no result (``ResultExists`` otherwise). When
    these photos were already calibrated with these settings and this release (the ledger,
    :mod:`ds_msp.io.results_ledger`), the earlier result is shown and nothing runs:
    ``res["already"]`` is its entry and ``res["exit_code"]`` its exit code. ``again`` runs
    anyway. A finished run with a result folder is recorded in the ledger."""
    from ..io import results_ledger as ledger
    from .calib_param import calibrate_from_config, config_record
    overrides = _overrides(sets)
    bridge_opt = {"bridge_graph": bridge_graph} if bridge_graph != "legacy" else {}
    print("DS-MSP | Rig calibration")
    print(f"  Configuration: {config_path}", flush=True)
    key, earlier = _before_run(config_path, overrides,
                               {"pass_px": pass_px, "warn_px": warn_px,
                                "bridge_graph": bridge_graph}, again=again)
    if earlier is not None:
        print(ledger.already_text(earlier, AGAIN_HINT))
        print(f"  Read it: ds-msp-calibrate-rig --evaluate \"{earlier['folder']}\"")
        return {"already": earlier, "exit_code": int(earlier["exit_code"]),
                "config": None}
    res = calibrate_from_config(config_path, overrides or None, progress_path=progress_path,
                                **bridge_opt)
    cfg = res["config"]
    print(f"\nCapture: {os.path.basename(config_path)}")
    print(f"  Cameras: {len(res['rig'].cameras)} calibrated / {cfg.number_camera} configured")
    print(f"  Boards:  {cfg.number_board}")
    names = getattr(res.get("scenario"), "camera_names", None) or {}
    for cam, model in sorted(res['models'].items()):
        print(f"  Camera {names.get(cam, cam)}: {model}")
    html_path = report_path or (os.path.join(cfg.save_path, "report.html") if cfg.save_path
                                else None)
    source_paths = [os.path.abspath(config_path), cfg.keypoints_path, cfg.cam_params_path,
                    cfg.object_path, cfg.accuracy_profile_path]
    photos, left_out = prov.capture_inputs(cfg.root_path, cfg.cam_prefix, cfg.number_camera,
                                           cfg.frame_pattern)
    source_paths.extend(photos)
    source_paths.extend(o.image_path for o in res["scenario"].object_obs
                        if getattr(o, "image_path", None))
    replay_argv = ["--config", os.path.abspath(config_path)]
    for item in sets or []:
        replay_argv.extend(["--set", item])
    replay_argv.extend(["--pass-px", str(pass_px), "--warn-px", str(warn_px)])
    if report_path == "":
        replay_argv.extend(["--report", ""])
    if bridge_graph != "legacy":
        replay_argv.extend(["--bridge-graph", bridge_graph])
    configuration = {"entrypoint": "config", "config_path": os.path.abspath(config_path),
                     "bridge_graph": bridge_graph,
                     "overrides": list(sets or []), "resolved": config_record(cfg)}
    manifest = prov.build_manifest(
        res["scenario"], configuration=configuration, source_paths=source_paths,
        replay_argv=replay_argv, input_objects=res.get("input_objects", res["scenario"].object),
        left_out=left_out)
    code = _report_and_exit_code(res["rig"], res["scenario"], res["models"], cfg.save_path,
                                 pass_px=pass_px, warn_px=warn_px, html_path=html_path,
                                 audit=res.get("audit"), certificate=res.get("certificate"),
                                 covariance=res.get("covariance"),
                                 metrics=res.get("metrics"),
                                 output_paths=res.get("paths"), manifest=manifest,
                                 detector={"charuco_detector": cfg.charuco_detector,
                                           "legacy": bool(cfg.charuco_legacy)},
                                 lens=res.get("lens"), crossval=res.get("crossval"),
                                 decision=res.get("decision"), validation=res.get("validation"),
                                 lens_consistency=res.get("lens_consistency"),
                                 refused=bool(res.get("refused")),
                                 acceptance=res.get("acceptance"),
                                 length_unit=cfg.length_unit or None)
    res["exit_code"] = code
    if key is not None and cfg.save_path and os.path.isdir(cfg.save_path):
        ledger.record(key, cfg.save_path, "rig", code)
    return res


def _ui_available():
    """True when the ``ui`` extra (FastAPI and uvicorn) is installed. Checked without importing
    DS-MSP Studio: the library never imports it."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("fastapi", "uvicorn"))


def _studio_hint(save_dir):
    """The line the report ends with: how to open this result in DS-MSP Studio."""
    cmd = f'ds-msp studio --open "{os.path.abspath(save_dir)}"'
    if _ui_available():
        return f"view in DS-MSP Studio:  {cmd}"
    return (f"view in DS-MSP Studio:  {cmd}\n"
            f'  (needs the ui extra once: pip install "ds-msp[ui]")')


def _open_studio(save_dir, port):
    """``--studio``: serve the finished result in DS-MSP Studio until Ctrl+C, in a child
    process (``ds-msp studio --open``). The calibration's exit code is kept; a Studio problem
    only prints a message."""
    import subprocess
    if not save_dir:
        print("--studio: this run saved no result folder (save_path is empty)", file=sys.stderr)
        return
    if not _ui_available():
        print('--studio needs the ui extra: pip install "ds-msp[ui]"', file=sys.stderr)
        return
    print(flush=True)                   # the report first, then Studio's own lines
    try:
        subprocess.run([sys.executable, "-m", "ds_msp.cli", "studio", "--open",
                        os.path.abspath(save_dir), "--port", str(port)], check=False)
    except KeyboardInterrupt:
        pass


def _resolve_spec(args, cam_ids):
    if args.random:
        return random_model_assignment(cam_ids, kind=args.random, seed=args.seed)
    if args.models:
        names = [s.strip() for s in args.models.split(",")]
        if len(names) != len(cam_ids):
            raise SystemExit(f"--models has {len(names)} entries but rig has {len(cam_ids)} cameras")
        return {c: names[i] for i, c in enumerate(sorted(cam_ids))}
    return args.model            # single model name for all cameras


def _per_camera_set(config_path, sets, cams, ap) -> str:
    """``--fix-intrinsics-cams`` with ``--config``: the ``fix_intrinsic_per_camera=1,0,...``
    item for ``--set``, with the cameras named as the config names them."""
    from .calib_param import load_config
    from .camera_names import parse_cameras
    with warnings.catch_warnings():                 # the run itself shows the config warnings
        warnings.simplefilter("ignore")
        cfg = load_config(config_path, _overrides(sets) or None)
    n = cfg.number_camera
    try:
        held = parse_cameras(cams, dict(enumerate(cfg.display_names)), range(n))
    except ValueError as exc:
        ap.error(f"--fix-intrinsics-cams: {exc}")
    return "fix_intrinsic_per_camera=" + ",".join("1" if c in held else "0" for c in range(n))


def main():
    """CLI boundary: a calibration refusal is a normal nonzero outcome."""
    from ..io.results_ledger import ResultExists
    from .bridge_refusal import StrictBridgeRefusal
    try:
        return _main()
    except ResultExists as exc:                     # nothing was run and nothing was written
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except StrictBridgeRefusal as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except (ValueError, FileNotFoundError) as exc:
        # the data or the configuration cannot be calibrated (e.g. a camera whose frames do not
        # match the others): say why in one line instead of a stack trace
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


class _Parser(argparse.ArgumentParser):
    """Usage errors exit 1 (errors), not argparse's 2, which means PROCEED WITH CAUTION here."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _main():
    """Entry point for the ``ds-msp-calibrate-rig`` console command.

    Parses CLI arguments (see the module docstring for usage examples). With
    ``--init-config``/``--init-intrinsics``, writes the requested template file(s)
    and returns. Otherwise runs the rig calibration (config-file-driven via
    ``--config``, or scenario-driven from a positional scenario path), prints the
    report, and exits the process with a code reflecting the pass/warn/fail verdict.

    Raises
    ------
    SystemExit
        On calibration completion with the decision's exit code -- 0 PROCEED, 2 PROCEED WITH
        CAUTION, 3 DO NOT USE -- and with 1 on errors and CLI usage errors (e.g. neither a
        scenario nor ``--config`` given, or a ``--models`` list that doesn't match the rig's
        camera count).
    """
    ap = _Parser(description="Calibrate a camera rig from board photos or saved keypoints.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                 epilog="Start: ds-msp-calibrate-rig --init-config calib_param.yml\n"
                        "Run:   ds-msp-calibrate-rig --config calib_param.yml\n"
                        "Read:  ds-msp-calibrate-rig --evaluate ./results")
    ap.add_argument("scenario", nargs="?", help="path to a Blender_Images/Scenario_* directory")
    ap.add_argument("--config", help="MC-Calib calib_param.yml — drive the whole run from it")
    ap.add_argument("--init-config", metavar="PATH", dest="init_config",
                    help="write a base MC-Calib-compatible calib_param.yml template to PATH and exit")
    ap.add_argument("--init-intrinsics", metavar="PATH", dest="init_intrinsics",
                    help="write a camera_intrinsics.yml template (all models documented) to PATH and exit")
    ap.add_argument("--init-accuracy-profile", metavar="PATH", dest="init_accuracy_profile",
                    help="write a task-space accuracy profile JSON template to PATH and exit")
    ap.add_argument("--board", metavar="BOARD_YML",
                    help="with --config: the board.yml that ds-msp board wrote; sets the board "
                    "keys (the config key board_file does the same)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="override a config value (repeatable), e.g. --set save_path=/abs/out")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--model", default=None,
                   help="one model for all cameras (default radtan; scenario runs only -- "
                        "with --config set camera_models in the file or with --set)")
    g.add_argument("--models", help="comma-separated model per camera (cam 0,1,2,...)")
    g.add_argument("--random", choices=["pinhole", "fisheye"],
                   help="assign a random valid model per camera")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for --random")
    fx = ap.add_mutually_exclusive_group()
    fx.add_argument("--fix-intrinsics", action="store_true",
                    help="hold native intrinsics from Results/calibrated_cameras_data.yml; "
                         "model selection flags apply only when intrinsics are optimized")
    fx.add_argument("--fix-intrinsics-cams", metavar="CAMS", default=None,
                    help="hold only these cameras' lenses (comma-separated camera names or "
                         "0-based numbers) and estimate the rest jointly. Scenario runs take "
                         "the held lenses from Results/calibrated_cameras_data.yml; with "
                         "--config it sets fix_intrinsic_per_camera (lenses from "
                         "cam_params_path)")
    ap.add_argument("--save-dir", default=None,
                    help="output dir (default <scenario>/Results_dsmsp)")
    ap.add_argument("--save-reprojection", action="store_true",
                    help="also write MC-Calib-style reprojection overlay images (needs Images/)")
    ap.add_argument("--accuracy-profile", metavar="PATH",
                    help="JSON operating-volume ROI, units, required camera pairs, and limits")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress live per-stage progress (only the final report prints)")
    ap.add_argument("--no-webviewer", action="store_true",
                    help="deprecated and ignored: the live 3D view was removed")
    ap.add_argument("--progress-file", metavar="PATH", default=None,
                    help="with --config: also write progress as JSON lines to PATH (stages, "
                         "detection counts, solver iterations), for programs that follow a run")
    ap.add_argument("--studio", action="store_true",
                    help="when the calibration is done, open its result in DS-MSP Studio and "
                         "keep serving it until Ctrl+C (needs the ui extra)")
    ap.add_argument("--studio-port", type=int, default=8765, metavar="PORT",
                    help="port for --studio (default 8765; the next free one if taken)")
    ap.add_argument("--report", metavar="PATH", default=None,
                    help="path for the self-contained interactive HTML report "
                         "(default <save-dir>/report.html; --report='' disables it)")
    ap.add_argument("--pass-px", type=float, default=rpt.DEFAULT_PASS_PX,
                    help=f"median-px bar for a PASS verdict (default {rpt.DEFAULT_PASS_PX})")
    ap.add_argument("--warn-px", type=float, default=rpt.DEFAULT_WARN_PX,
                    help=f"median-px bar for a WARN (above this is FAIL) (default {rpt.DEFAULT_WARN_PX})")
    ap.add_argument("--again", action="store_true",
                    help="calibrate even when these photos were already calibrated with these "
                         "settings (the earlier result is shown and nothing runs otherwise); "
                         "save_path must still be a folder without a result")
    ap.add_argument("--evaluate", metavar="DIR",
                    help="print the one-page evaluation of a saved result folder and exit with "
                         "its decision's exit code (no calibration is run)")
    ap.add_argument("--length-unit", choices=("m", "cm", "mm"), default=None,
                    help="unit of square_size, so the evaluation shows millimetres "
                         "(config: length_unit)")
    ap.add_argument("--bridge-graph", choices=("legacy", "strict"), default="legacy",
                    help="rigid camera-group bridge mode; strict refuses unsupported or weak "
                         "bridges and requires a new output directory (default: legacy)")
    args = ap.parse_args()
    if args.no_webviewer:                   # accepted for one release so old scripts run
        from .calib_param import VIEW_REMOVED
        warnings.warn(f"--no-webviewer: {VIEW_REMOVED}", FutureWarning, stacklevel=2)

    if args.evaluate:
        import json as _json

        from .evaluation import evaluate_result_dir
        print(evaluate_result_dir(args.evaluate, args.length_unit, width=terminal_width()))
        with open(os.path.join(args.evaluate, "calibration_report.json")) as f:
            code = ((_json.load(f).get("decision") or {}).get("exit_code"))
        raise SystemExit(int(code) if code is not None else 0)

    if args.init_config or args.init_intrinsics or args.init_accuracy_profile:
        import shutil
        cfgdir = importlib.resources.files("ds_msp.rig") / "configs"
        if args.init_config:
            with importlib.resources.as_file(cfgdir / "calib_param.template.yml") as src:
                shutil.copyfile(src, args.init_config)
            print(f"wrote base calib_param template to: {args.init_config}")
        if args.init_intrinsics:
            with importlib.resources.as_file(cfgdir / "camera_intrinsics.template.yml") as src:
                shutil.copyfile(src, args.init_intrinsics)
            print(f"wrote camera intrinsics template to: {args.init_intrinsics}")
        if args.init_accuracy_profile:
            with importlib.resources.as_file(cfgdir / "accuracy_profile.template.json") as src:
                shutil.copyfile(src, args.init_accuracy_profile)
            print(f"wrote accuracy profile template to: {args.init_accuracy_profile}")
        return

    if args.config:
        if args.model or args.models or args.random:
            # The config's camera_models decides the lenses; a model flag here used to be
            # dropped without a word.
            ap.error("--model/--models/--random do not apply with --config: set camera_models "
                     "in the config file or pass --set camera_models=a,b,c")
        sets = list(args.set or [])
        if args.board:
            sets.insert(0, f"board_file={os.path.abspath(args.board)}")
        if args.fix_intrinsics_cams is not None:
            sets.append(_per_camera_set(args.config, sets, args.fix_intrinsics_cams, ap))
        if args.quiet:
            sets.append("verbose=false")
        res = _run_config(args.config, sets, pass_px=args.pass_px, warn_px=args.warn_px,
                          report_path=args.report or None, progress_path=args.progress_file,
                          again=args.again,
                          **({"bridge_graph": args.bridge_graph}
                             if args.bridge_graph != "legacy" else {}))
        if args.studio:
            _open_studio(res["already"]["folder"] if res.get("already")
                         else res["config"].save_path, args.studio_port)
        raise SystemExit(res["exit_code"])
    if not args.scenario:
        ap.error("provide a scenario directory or --config calib_param.yml")
    if args.board:
        ap.error("--board needs --config calib_param.yml")
    if args.model is None:
        args.model = "radtan"
    if args.fix_intrinsics and not os.path.isfile(os.path.join(
            args.scenario, "Results", "calibrated_cameras_data.yml")):
        ap.error("--fix-intrinsics needs Results/calibrated_cameras_data.yml "
                 "with calibrated intrinsics for every observed camera")

    from ..io.results_ledger import check_free
    check_free(args.save_dir or os.path.join(args.scenario, "Results_dsmsp"), "rig")

    # No progress receiver in scenario mode; terminal progress is printed separately.
    from .progress import NullProgress
    animator = NullProgress()

    scn = load_scenario(args.scenario)
    accuracy_profile = (load_accuracy_profile(args.accuracy_profile)
                        if args.accuracy_profile else None)
    animator.bind_scene(scn.object, scn.object_obs)
    spec = None if args.fix_intrinsics else _resolve_spec(args, scn.cam_ids)
    save_dir = args.save_dir or os.path.join(args.scenario, "Results_dsmsp")

    init_cameras = None
    fix: "bool | list[int]" = bool(args.fix_intrinsics)
    held_names: list = []
    if args.fix_intrinsics_cams is not None:
        from .calib_param import _source_model
        from .camera_names import folder_name, parse_cameras
        names = dict(getattr(scn, "camera_names", None) or {})
        names = {c: names.get(c, folder_name("Cam_", c)) for c in scn.cam_ids}
        try:
            held = parse_cameras(args.fix_intrinsics_cams, names, scn.cam_ids)
        except ValueError as exc:
            ap.error(f"--fix-intrinsics-cams: {exc}")
        missing = [names[c] for c in held if c not in scn.mccalib or scn.mccalib[c].K is None]
        if missing:
            ap.error("--fix-intrinsics-cams needs calibrated intrinsics in "
                     "Results/calibrated_cameras_data.yml for every held camera; missing: "
                     f"{', '.join(missing)}")
        init_cameras = {c: _source_model(scn.mccalib[c]) for c in held}
        base = spec if isinstance(spec, dict) else {c: spec for c in scn.cam_ids}
        spec = {c: (init_cameras[c].name if c in init_cameras else base[c])
                for c in sorted(scn.cam_ids)}
        fix = held
        held_names = [names[c] for c in held]
    if args.fix_intrinsics:
        from .calib_param import _source_model
        missing = [c for c in scn.cam_ids if c not in scn.mccalib or scn.mccalib[c].K is None]
        if missing:
            ap.error("--fix-intrinsics needs calibrated intrinsics for every observed camera "
                     f"in Results/calibrated_cameras_data.yml; missing cameras: {missing}")
        # Preserve the calibrated lens model and every parameter. Ground truth is
        # reserved for evaluation; it must not initialize the calibration.
        init_cameras = {c: _source_model(scn.mccalib[c]) for c in scn.cam_ids}
        spec = {c: model.name for c, model in init_cameras.items()}

    if args.bridge_graph == "strict":
        try:
            os.makedirs(save_dir, exist_ok=False)
        except FileExistsError:
            ap.error("strict camera-group calibration needs a new --save-dir")
    bridge_opt = {"bridge_graph": args.bridge_graph} if args.bridge_graph != "legacy" else {}
    n_cam = len(scn.cam_ids)
    print(f"=== {scn.name}: {n_cam} camera{'s' if n_cam != 1 else ''}, "
          f"{len(scn.object_obs)} object-obs ===")
    print(f"model spec: {spec}")
    image_root = os.path.join(args.scenario, "Images") if args.save_reprojection else None
    with rpt.Stage("calibrating", verbose=not args.quiet):
        try:
            res = calibrate_scenario(scn, spec, fix_intrinsics=fix,
                                     init_cameras=init_cameras, save_dir=save_dir,
                                     image_root=image_root, verbose=not args.quiet,
                                     on_iter=animator, accuracy_profile=accuracy_profile,
                                     pass_px=args.pass_px, warn_px=args.warn_px, **bridge_opt)
        except CalibrationRefused as exc:
            res = exc.result
            res["refused"] = exc.reasons
    m = res["metrics"]
    animator.finish(res["rig"], rms=m["max_rms_px"])

    html_path = args.report if args.report is not None else os.path.join(save_dir, "report.html")
    results_dir = os.path.join(os.path.abspath(args.scenario), "Results")
    source_paths = [os.path.join(results_dir, name) for name in (
        "calibrated_objects_data.yml", "detected_keypoints_data.yml",
        "calibrated_cameras_data.yml")]
    gt_path = os.path.join(os.path.abspath(args.scenario), "GroundTruth.yml")
    if os.path.exists(gt_path):
        source_paths.append(gt_path)
    replay_argv = [os.path.abspath(args.scenario)]
    if args.random:
        replay_argv.extend(["--random", args.random, "--seed", str(args.seed)])
    elif args.models:
        replay_argv.extend(["--models", args.models])
    else:
        replay_argv.extend(["--model", args.model])
    if args.fix_intrinsics:
        replay_argv.append("--fix-intrinsics")
    elif args.fix_intrinsics_cams is not None:
        replay_argv.extend(["--fix-intrinsics-cams", args.fix_intrinsics_cams])
    if args.accuracy_profile:
        replay_argv.extend(["--accuracy-profile", os.path.abspath(args.accuracy_profile)])
        source_paths.append(os.path.abspath(args.accuracy_profile))
    replay_argv.extend(["--pass-px", str(args.pass_px), "--warn-px", str(args.warn_px)])
    if args.bridge_graph != "legacy":
        replay_argv.extend(["--bridge-graph", args.bridge_graph])
    configuration = {
        "entrypoint": "scenario", "scenario": os.path.abspath(args.scenario),
        "bridge_graph": args.bridge_graph,
        "model_spec": {str(k): str(v) for k, v in spec.items()} if isinstance(spec, dict)
        else str(spec),
        "fix_intrinsics": bool(args.fix_intrinsics) or (
            bool(held_names) and len(held_names) == len(scn.cam_ids)),
        "seed": int(args.seed),
        "accuracy_profile_path": (os.path.abspath(args.accuracy_profile)
                                  if args.accuracy_profile else None),
    }
    if held_names and len(held_names) < len(scn.cam_ids):
        configuration["fixed_intrinsics"] = held_names      # only a partial set is recorded
    manifest = prov.build_manifest(scn, configuration=configuration,
                                   source_paths=source_paths, replay_argv=replay_argv,
                                   seed=args.seed, input_objects=scn.object)
    code = _report_and_exit_code(res["rig"], scn, res["models"], save_dir,
                                 pass_px=args.pass_px, warn_px=args.warn_px,
                                 html_path=html_path or None, audit=res.get("audit"),
                                 certificate=res.get("certificate"),
                                 covariance=res.get("covariance"), metrics=m,
                                 output_paths=res.get("paths"), manifest=manifest,
                                 lens=res.get("lens"), crossval=res.get("crossval"),
                                 decision=res.get("decision"), validation=res.get("validation"),
                                 lens_consistency=res.get("lens_consistency"),
                                 refused=bool(res.get("refused")),
                                 acceptance=res.get("acceptance"),
                                 length_unit=args.length_unit)
    if args.studio and not res.get("refused"):
        _open_studio(save_dir, args.studio_port)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
