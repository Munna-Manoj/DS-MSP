"""Studio's stateless board designer. Never writes a server-side file."""

import base64
import math
from dataclasses import asdict, replace

import yaml

from ..boards import AprilGrid, Charuco, Checkerboard, render
from .configio import render_config


def _paper(body):
    paper = body["paper"]
    if paper == "custom":
        page = body.get("page_mm")
        if not isinstance(page, list) or len(page) != 2:
            raise ValueError("Give the custom page width and height in millimetres")
        return tuple(page)
    if type(paper) is not str:
        raise ValueError("Check the paper size")
    return paper


def _measured(body):
    measured = body.get("measured")
    if measured is None:
        return None
    if not isinstance(measured, dict):
        raise ValueError("Give the measured width and height in millimetres")
    across, down = measured.get("across"), measured.get("down")
    if across in (None, "") or down in (None, ""):
        return None
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (across, down)):
        raise ValueError("Give the measured width and height in millimetres")
    return float(across), float(down)


def generate(body):
    """Build one preview or the whole print set from identical typed inputs. With a measured
    print, the settings carry the printed square size; a stretched print gives no settings."""
    kind = body["kind"]
    paper = _paper(body)
    grid = body["across"], body["down"]
    size = body["size"]
    if type(size) not in (int, float) or not 0.1 <= size <= 1200:
        raise ValueError("Check the size in millimetres")
    fields = None
    if kind == "charuco":
        target = Charuco(
            grid,
            size,
            body["marker"],
            first_id=body.get("first_id", 0),
            legacy=body.get("legacy", True),
            dictionary=body.get("dictionary") or Charuco.dictionary,
        )
        if "start" in body:
            start = body["start"]
            if type(start) is not int or start < 0 or "first_id" in body:
                raise ValueError("Use a whole, non-negative first board index")
            target = replace(target, first_id=start * target.count)
        count = body.get("count", 1)
        sheets = target.sheets(count)
    elif kind == "checkerboard":
        target = Checkerboard(grid, size)
        sheets = [target]
    elif kind == "aprilgrid":
        target = AprilGrid(grid, size, body["spacing"], family=body.get("family") or AprilGrid.family)
        sheets = [target]
    else:
        raise ValueError("Choose ChArUco, checkerboard or AprilGrid")
    page = body.get("page", 0)
    if type(page) is not int or not 0 <= page < len(sheets):
        raise ValueError("Select an available sheet")
    active = sheets[page]
    b = active.config()
    layout = render.layout(b, paper)
    if body.get("pdf") is True:
        data = render.pdf([s.config() for s in sheets], paper)
        return {"pdf": base64.b64encode(data).decode("ascii")}
    check = None
    measured = _measured(body)
    if measured is not None:
        result = active.check_print(*measured)
        check = asdict(result)
        if result.usable:
            printed = round(result.size_mm, 4)
            target = replace(target, printed_mm=printed)
            active = replace(active, printed_mm=printed)
    usable = check is None or check["usable"]
    if kind == "charuco" and usable:
        fields = target.rig_fields(count)
    result = dict(
        svg=render.svg(b, paper),
        layout=layout,
        fields=fields,
        label=list(render.describe(b)),
        check=check,
        settings=yaml.safe_dump({**active.settings(), **({"rig": fields} if fields else {})},
                                sort_keys=False) if usable else None,
    )
    if fields:
        result["rig"] = render_config(fields, board_only=True)
    if kind == "charuco":
        result["ids"] = [[s.first_id, s.first_id + s.count - 1] for s in sheets]
    return result
