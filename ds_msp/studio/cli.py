"""``ds-msp studio``: serve DS-MSP Studio over result folders.

Examples::

  ds-msp studio --root ./runs                 # http://127.0.0.1:8765, opens a browser
  ds-msp studio --root ./runs --no-browser --port 9000
  ds-msp studio --root ./runs --host 0.0.0.0   # prints a URL with an access token
  ds-msp studio --open ./runs/rig_2026_11_09  # opens straight on that one result
"""
from __future__ import annotations

import argparse
import secrets
import socket
import sys
import webbrowser
from pathlib import Path
from typing import Optional, Sequence, Tuple
from urllib.parse import quote

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _parser(prog: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description="Open DS-MSP Studio, a browser view of "
                                 "rig calibration results.")
    ap.add_argument("--root", action="append", metavar="DIR",
                    help="folder to search for result folders (repeatable; default: current "
                         "folder)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to bind (default 127.0.0.1; any other address needs a token)")
    ap.add_argument("--open", metavar="DIR", dest="open_dir",
                    help="one result folder to open directly (its parent folder is served)")
    ap.add_argument("--port", type=int, default=8765,
                    help="port (default 8765; the next free one is used when it is taken)")
    ap.add_argument("--token", default=None,
                    help="access token (default: generated)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser")
    ap.add_argument("--read-only", action="store_true",
                    help="only view results: no setting up or starting calibrations")
    ap.add_argument("--only-roots", action="store_true",
                    help="read only under --root, instead of anywhere on this computer")
    ap.add_argument("--max-depth", type=int, default=6,
                    help="folder levels to search below each root (default 6)")
    ap.add_argument("--live-replay", action="append", metavar="DIR", default=[],
                    help="a folder of images to offer as a camera for live capture (repeatable; "
                         "for trying live capture without a camera)")
    ap.add_argument("--no-live-cameras", action="store_true",
                    help="offer no camera for live capture (folders of images only)")
    ap.add_argument("--capture-profiles", metavar="FILE", default=None,
                    help="local capture-profile file for live cameras (default: "
                         "$DSMSP_CAPTURE_PROFILES or ~/.config/ds-msp/capture_profiles.json)")
    return ap


def _free_port(host: str, port: int, tries: int = 20) -> int:
    for p in range(port, port + tries):
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as sk:
            try:
                sk.bind((host, p))
                return p
            except OSError:
                continue
    raise OSError(f"no free port in {port}-{port + tries - 1}")


def _result_target(open_dir: str) -> Tuple[str, str]:
    """(root to serve, run id) for one result folder: its parent is served."""
    folder = Path(open_dir).expanduser().resolve()
    if not (folder / "calibration_report.json").is_file():
        raise NotADirectoryError(f"{folder} holds no calibration_report.json")
    return str(folder.parent), f"0:{folder.name}"


def serve(roots: Sequence[str], *, host: str = "127.0.0.1", port: int = 8765,
          token: Optional[str] = None, open_browser: bool = True, run_id: Optional[str] = None,
          max_depth: int = 6, read_only: bool = False, only_roots: bool = False,
          live_replay: Sequence[str] = (), capture_profiles: Optional[str] = None,
          live_cameras: bool = True) -> int:
    """Serve Studio until Ctrl+C. Prints the link (to ``run_id``'s page when given). A
    calibration still running when Studio stops is stopped with it."""
    try:
        import uvicorn

        from .server import create_app
    except ImportError as exc:  # fastapi / uvicorn missing
        print(f"DS-MSP Studio needs the ui extra: pip install \"ds-msp[ui]\" ({exc})",
              file=sys.stderr)
        return 2
    if token is not None and not token.strip():
        print("access token must not be empty or whitespace", file=sys.stderr)
        return 2
    # Bound to this computer and able to set up runs, Studio may read any folder here. The token
    # keeps other accounts on the same computer out of those folders.
    anywhere = host in _LOCAL_HOSTS and not read_only and not only_roots
    if token is None and (host not in _LOCAL_HOSTS or anywhere):
        token = secrets.token_urlsafe(18)
    try:
        # Bound to this computer only: answer to its local names and nothing else, so a page
        # on another site cannot reach Studio through a host name it controls.
        allowed = sorted(_LOCAL_HOSTS) if host in _LOCAL_HOSTS else None
        app = create_app(roots, token=token, max_depth=max_depth, read_only=read_only,
                         allowed_hosts=allowed, anywhere=anywhere, live_replay=live_replay,
                         capture_profiles=capture_profiles, live_cameras=live_cameras)
    except NotADirectoryError as exc:
        print(f"not a folder: {exc}", file=sys.stderr)
        return 2
    try:
        port = _free_port(host, port)
    except OSError as exc:
        print(f"cannot start DS-MSP Studio: {exc}", file=sys.stderr)
        return 2
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url_host = f"[{shown_host}]" if ":" in shown_host else shown_host
    url = f"http://{url_host}:{port}/" + (f"?token={quote(token, safe='')}" if token else "")
    if run_id is not None:
        url += f"#/run/{quote(run_id, safe='')}"
    print(f"DS-MSP Studio: {url}")
    print("Press Ctrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    except KeyboardInterrupt:
        pass
    finally:
        if app.state.live is not None:
            app.state.live.shutdown()             # release any camera before exiting
        if app.state.jobs is not None:
            app.state.jobs.shutdown()
    return 0


def run(argv: Sequence[str] | None = None, prog: str = "ds-msp studio") -> int:
    args = _parser(prog).parse_args(list(sys.argv[1:] if argv is None else argv))
    roots = args.root or ["."]
    run_id = None
    if args.open_dir:
        try:
            root, run_id = _result_target(args.open_dir)
        except NotADirectoryError as exc:
            print(f"not a result folder: {exc}", file=sys.stderr)
            return 2
        roots = [root]
    return serve(roots, host=args.host, port=args.port, token=args.token,
                 open_browser=not args.no_browser, run_id=run_id, max_depth=args.max_depth,
                 read_only=args.read_only, only_roots=args.only_roots,
                 live_replay=args.live_replay, capture_profiles=args.capture_profiles,
                 live_cameras=not args.no_live_cameras)


def main() -> None:
    raise SystemExit(run())
