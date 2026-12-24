"""Generate vector targets into a fresh directory."""

import argparse
import sys
from pathlib import Path

from ..markers import APRILGRID_FAMILIES, DICTIONARIES
from . import AprilGrid, Charuco, Checkerboard, render


def run(argv):
    p = argparse.ArgumentParser(prog="ds-msp board")
    p.add_argument("kind", choices=("charuco", "aprilgrid", "checkerboard"))
    p.add_argument("directory", type=Path, help="new output directory")
    p.add_argument("--paper", choices=[*render.PAPERS, render.FIT], default="A4",
                   help="page size; fit sizes the page to the pattern and its margins")
    p.add_argument("--page-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"),
                   help="custom page size in mm, instead of --paper")
    p.add_argument(
        "--grid", nargs=2, type=int, metavar=("ACROSS", "DOWN"), help="printed squares or tags"
    )
    p.add_argument("--size-mm", type=float, help="side of one square or tag")
    p.add_argument("--marker-mm", type=float, help="ChArUco marker width (default 75%% of square)")
    p.add_argument("--first-id", type=int, help="first ChArUco marker ID")
    p.add_argument("--dictionary", metavar="NAME",
                   help="ChArUco marker dictionary (default DICT_6X6_1000): "
                   + ", ".join(DICTIONARIES))
    p.add_argument("--family", choices=list(APRILGRID_FAMILIES),
                   help="AprilGrid tag family (default t36h11)")
    p.add_argument("--spacing", type=float, help="AprilGrid gap divided by tag width")
    p.add_argument("--measured", nargs=2, type=float, metavar=("ACROSS", "DOWN"),
                   help="measured pattern width and height of your print in mm; the settings "
                   "then use the printed square size")
    a = p.parse_args(argv)
    if a.kind != "charuco" and (a.marker_mm, a.first_id, a.dictionary) != (None, None, None):
        p.error("--marker-mm, --first-id and --dictionary require charuco")
    if a.kind != "aprilgrid" and (a.spacing, a.family) != (None, None):
        p.error("--spacing and --family require aprilgrid")
    try:
        defaults = {"charuco": Charuco, "checkerboard": Checkerboard, "aprilgrid": AprilGrid}[
            a.kind
        ]()
        if a.kind == "aprilgrid":
            board = AprilGrid(
                tuple(a.grid or defaults.tags),
                defaults.tag_mm if a.size_mm is None else a.size_mm,
                defaults.spacing if a.spacing is None else a.spacing,
                family=a.family or defaults.family,
            )
        else:
            size = defaults.square_mm if a.size_mm is None else a.size_mm
            grid = tuple(a.grid or defaults.squares)
            board = (
                Checkerboard(grid, size)
                if a.kind == "checkerboard"
                else Charuco(
                    grid,
                    size,
                    size * 0.75 if a.marker_mm is None else a.marker_mm,
                    first_id=a.first_id or 0,
                    dictionary=a.dictionary or defaults.dictionary,
                )
            )
        paper = tuple(a.page_mm) if a.page_mm else a.paper
        note = None
        if a.measured:
            note = board.check_print(*a.measured).message
            board = board.printed(*a.measured)
        b = board.config()
        _, _, w, h = render.layout(b, paper)
        pdf = render.pdf([b], paper)
        a.directory.mkdir()
        (a.directory / "board.pdf").write_bytes(pdf)
        board.export_svg(a.directory / "board.svg", paper=paper)
        board.export_config(a.directory / "board.yml")
    except (ValueError, ImportError, OSError) as exc:
        print(f"ds-msp board: {exc}", file=sys.stderr)
        return 2
    print(f"{a.directory} / board.pdf, board.svg, board.yml")
    if note:
        print(note)
    else:
        name = a.paper if a.paper in render.PAPERS and not a.page_mm else "the page"
        print(f"Print {name} at 100%. The pattern spans {w:g} x {h:g} mm; measure it and both "
              "scale bars, then pass --measured ACROSS DOWN if they differ.")
    if a.kind == "charuco":
        print("For a rig, set board_file to this board.yml in calib_param.yml, or pass "
              "--board to ds-msp rig." if board.first_id % board.count == 0 else
              f"The rig numbers boards in steps of {board.count} markers; this first ID is not "
              "one, so board.yml has no rig section.")
    return 0
