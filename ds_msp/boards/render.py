"""One metric layout for both vector formats. Coordinates start at the top left.

Every sheet carries its own description and two millimetre scale bars, one along each
direction, in the white margin. They sit outside the area the detectors need to be clear:
3 mm from the pattern, or one square from a plain checkerboard, whose corner search needs a
white border of that width.
"""

from __future__ import annotations

import math
from io import BytesIO
from typing import Iterator, Tuple, Union

import cv2
import numpy as np

from ..data.aprilgrid import AprilGridTarget
from ..data.boards import BoardConfig
from ..markers import (APRILGRID_FAMILIES, aprilgrid_family, aruco_dictionary,
                       dictionary_name, make_charuco_board)

PAPERS = {
    "A5": (148, 210),
    "A4": (210, 297),
    "A3": (297, 420),
    "A2": (420, 594),
    "A1": (594, 841),
    "A0": (841, 1189),
    "Letter": (215.9, 279.4),
}
#: A page sized to the pattern and its margins, for a print shop or a plotter.
FIT = "fit"
Paper = Union[str, Tuple[float, float]]

#: Distance from the pattern to the scale bars and the label, unless the target needs more.
MARK_GAP_MM = 3.0
#: Space the bars and label take beyond that gap, plus the edge many printers cannot reach.
MARK_ROOM_MM = 12.5
TEXT_MM = 2.4
LINE_MM = 0.2


def pattern_mm(b: BoardConfig) -> Tuple[float, float]:
    """Width and height of the printed pattern in mm: outer square edges, or outer tag
    edges including the corner squares of an AprilGrid."""
    if b.type == "aprilgrid":
        gap = 1000 * b.tag_size * b.tag_spacing
        w, h = (n * (1000 * b.tag_size + gap) + gap for n in (b.tag_cols, b.tag_rows))
        return w, h
    return tuple((n + 1) * b.square_size * 1000 for n in (b.cols, b.rows))  # type: ignore[return-value]


def clear_mm(b: BoardConfig) -> float:
    """White border the detector needs around the pattern, kept free of any mark."""
    return max(MARK_GAP_MM, 1000 * b.square_size) if b.type == "checkerboard" else MARK_GAP_MM


def margin_mm(b: BoardConfig) -> float:
    """Smallest white margin on each side of the pattern."""
    return clear_mm(b) + MARK_ROOM_MM


def _page_size(paper: Paper, w: float, h: float, m: float) -> Tuple[float, float]:
    if paper == FIT:
        return float(math.ceil(w + 2 * m)), float(math.ceil(h + 2 * m))
    if isinstance(paper, (tuple, list)):
        if len(paper) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                                  or not 50 <= v <= 5000 for v in paper):
            raise ValueError("A custom page is two lengths from 50 to 5000 mm")
        pw, ph = float(paper[0]), float(paper[1])
        if (w + 2 * m > pw or h + 2 * m > ph) and w + 2 * m <= ph and h + 2 * m <= pw:
            pw, ph = ph, pw
        return pw, ph
    if paper not in PAPERS:
        raise ValueError("Unknown paper size")
    pw, ph = PAPERS[paper]
    return (ph, pw) if w > h else (pw, ph)


def layout(b: BoardConfig, paper: Paper):
    """Return page and pattern extents in mm. Rotate the page if necessary, never rescale."""
    w, h = pattern_mm(b)
    m = margin_mm(b)
    pw, ph = _page_size(paper, w, h, m)
    if min(w, h) < 1 or w + 2 * m > pw + 1e-9 or h + 2 * m > ph + 1e-9:
        raise ValueError(
            f"Pattern is {w:g} × {h:g} mm. It needs a white margin of {m:g} mm on each side "
            "for the detector, the scale bars and the label. Choose a larger page or a "
            "smaller target."
        )
    return pw, ph, w, h


def describe(b: BoardConfig) -> Tuple[str, str]:
    """The two lines printed above the pattern: what the board is, and how to check it."""
    w, h = pattern_mm(b)
    if b.type == "charuco":
        (spec,) = b.charuco_specs()
        first = b.first_id
        layout_name = "legacy" if b.legacy else "OpenCV 4.6+"
        what = (f"ChArUco {spec.n_x} × {spec.n_y} squares · square {1000 * spec.length_square:g} mm"
                f" · marker {1000 * spec.length_marker:g} mm · {dictionary_name(spec.dictionary)}"
                f" · IDs {first}–{first + spec.n_markers - 1} · {layout_name} layout")
    elif b.type == "checkerboard":
        what = (f"Checkerboard {b.cols + 1} × {b.rows + 1} squares · square {1000 * b.square_size:g} mm"
                f" · {b.cols * b.rows} inner corners")
    else:
        what = (f"AprilGrid {aprilgrid_family(b.family)[1:]} {b.tag_cols} × {b.tag_rows} tags · tag {1000 * b.tag_size:g} mm"
                f" · gap {1000 * b.tag_size * b.tag_spacing:g} mm · IDs 0–{b.tag_cols * b.tag_rows - 1}")
    check = (f"Pattern {w:g} × {h:g} mm. Print at 100% with fit to page off. "
             "Measure both scale bars before calibrating.")
    return what, check


def _marker(x, y, side, dictionary, index, border):
    cells = dictionary.markerSize + 2 * border
    bits = cv2.aruco.generateImageMarker(dictionary, index, cells, borderBits=border)
    if border == 2:
        bits = np.rot90(bits, 2)  # Kalibr BL first
    yield x, y, side, 0
    unit = side / cells
    for row, col in np.argwhere(bits):
        yield x + col * unit, y + row * unit, unit, 1


def _tiles(b, page):
    pw, ph, w, h = page
    left, top = (pw - w) / 2, (ph - h) / 2
    if b.type == "aprilgrid":
        grid = AprilGridTarget(b.tag_rows, b.tag_cols, b.tag_size, b.tag_spacing)
        codes = aruco_dictionary(APRILGRID_FAMILIES[aprilgrid_family(b.family)])
        side = grid.tag_size * 1000
        gap = side * grid.tag_spacing
        for index in range(grid.n_tags):
            x, y = grid.object_points(index)[3, :2] * 1000  # top left, board y points up
            yield from _marker(left + gap + x, top + h - gap - y, side, codes, index, 2)
        for row in range(grid.tag_rows + 1):
            for col in range(grid.tag_cols + 1):
                yield left + col * (side + gap), top + row * (side + gap), gap, 0
        return
    pitch = b.square_size * 1000
    markers = {}
    if b.type == "charuco":
        (spec,) = b.charuco_specs()
        codes = aruco_dictionary(spec.dictionary)
        board = make_charuco_board(spec, codes, b.first_id, b.legacy)
        side = spec.length_marker / spec.length_square * pitch
        # Check OpenCV's layout before snapping float32 positions back to metric centres.
        inset = (pitch - side) / 2
        for index, points in zip(board.getIds().ravel(), board.getObjPoints(), strict=True):
            x, y = points[0, :2].astype(float) * (pitch / spec.length_square)
            col, row = round((x - inset) / pitch), round((y - inset) / pitch)
            if not np.allclose(
                [x, y], [col * pitch + inset, row * pitch + inset], rtol=1e-5, atol=1e-5
            ):
                raise ValueError("Unexpected ChArUco marker placement")
            markers[col, row] = int(index)
        if sorted(markers.values()) != list(range(b.first_id, b.first_id + spec.n_markers)):
            raise ValueError("Unexpected ChArUco marker IDs")
    for row in range(b.rows + 1):
        for col in range(b.cols + 1):
            x, y = left + col * pitch, top + row * pitch
            if (col, row) in markers:
                yield from _marker(x + inset, y + inset, side, codes, markers[col, row], 1)
            elif markers or (col + row) % 2 == 0:
                yield x, y, pitch, 0


def _marks(b: BoardConfig, page) -> Iterator[tuple]:
    """Scale bars and label as ("rect", x, y, w, h) and ("text", x, y, size, text, anchor,
    rotated) in page mm, black."""
    pw, ph, w, h = page
    left, top = (pw - w) / 2, (ph - h) / 2
    gap = clear_mm(b)
    # X bar under the pattern and Y bar left of it, both starting at the pattern's edge.
    for axis, length in ((0, max(10, 10 * math.floor(w / 10 + 1e-9))),
                         (1, max(10, 10 * math.floor(h / 10 + 1e-9)))):
        if axis == 0:
            y0 = top + h + gap
            yield "rect", left, y0, length, LINE_MM
        else:
            x0 = left - gap
            yield "rect", x0 - LINE_MM, top, LINE_MM, length
        for i in range(int(length) + 1):
            tick = 3.0 if i % 10 == 0 else 2.0 if i % 5 == 0 else 1.2
            if axis == 0:
                yield "rect", left + i - 0.075, y0, 0.15, tick
            else:
                yield "rect", x0 - tick, top + i - 0.075, tick, 0.15
            if i % 10 == 0:
                label = str(i) if i < length else f"{i} mm"
                if axis == 0:
                    yield "text", left + i, y0 + 3.4 + 0.75 * TEXT_MM, 0.85 * TEXT_MM, label, "middle", False
                else:
                    yield "text", x0 - 3.4, top + i, 0.85 * TEXT_MM, label, "middle", True
    # Two lines above the pattern. Shrink a long description to the page width.
    lines = describe(b)
    size = TEXT_MM
    room = pw - 16
    while size > 1.4 and max(len(t) for t in lines) * 0.52 * size > room:
        size -= 0.1
    x = max(8.0, min(left, pw - 8 - max(len(t) for t in lines) * 0.52 * size))
    yield "text", x, top - gap - 1.2 - 1.35 * size, size, lines[0], "start", False
    yield "text", x, top - gap - 1.2, size, lines[1], "start", False


def _svg_text(x, y, size, text, anchor, rotated):
    from xml.sax.saxutils import escape

    turn = f' transform="rotate(-90 {x:.12g} {y:.12g})"' if rotated else ""
    return (f'<text x="{x:.12g}" y="{y:.12g}" font-size="{size:.4g}" '
            f'font-family="Helvetica, Arial, sans-serif" text-anchor="{anchor}"{turn}>'
            f"{escape(text)}</text>")


def svg(b: BoardConfig, paper: Paper) -> str:
    page = layout(b, paper)
    w, h = page[:2]
    rects = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for x, y, s, gray in _tiles(b, page):
        color = "white" if gray else "black"
        rects.append(
            f'<rect x="{x:.12g}" y="{y:.12g}" width="{s:.12g}" height="{s:.12g}" fill="{color}"/>'
        )
    for mark in _marks(b, page):
        if mark[0] == "rect":
            _, x, y, mw, mh = mark
            rects.append(f'<rect x="{x:.12g}" y="{y:.12g}" width="{mw:.12g}" height="{mh:.12g}"/>')
        else:
            rects.append(_svg_text(*mark[1:]))
    return "\n".join([*rects, "</svg>"])


def pdf(boards: list[BoardConfig], paper: Paper) -> bytes:
    try:
        from reportlab.lib.units import mm
        from reportlab.pdfgen.canvas import Canvas
    except ImportError as exc:
        raise ImportError("Install ds-msp[boards] for PDF output") from exc
    output = BytesIO()
    canvas = Canvas(output, invariant=1)
    name = paper if isinstance(paper, str) else "custom page"
    canvas.setTitle(f"DS-MSP | {boards[0].type} | {name} at 100%")
    for b in boards:
        page = layout(b, paper)
        w, h = page[:2]
        canvas.setPageSize((w * mm, h * mm))
        canvas.translate(0, h * mm)
        canvas.scale(mm, -mm)
        for x, y, s, gray in _tiles(b, page):
            canvas.setFillGray(gray)
            canvas.rect(x, y, s, s, stroke=0, fill=1)
        canvas.setFillGray(0)
        for mark in _marks(b, page):
            if mark[0] == "rect":
                _, x, y, mw, mh = mark
                canvas.rect(x, y, mw, mh, stroke=0, fill=1)
                continue
            _, x, y, size, text, anchor, rotated = mark
            canvas.saveState()
            canvas.translate(x, y)
            canvas.scale(1, -1)
            if rotated:
                canvas.rotate(90)
            canvas.setFont("Helvetica", size)
            draw = {"start": canvas.drawString, "middle": canvas.drawCentredString,
                    "end": canvas.drawRightString}[anchor]
            draw(0, 0, text)
            canvas.restoreState()
        canvas.showPage()
    canvas.save()
    return output.getvalue()
