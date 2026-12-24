"""A small PDF writer for board sheets: filled grey rectangles and Helvetica text.

Sheets need nothing else, so DS-MSP writes the PDF itself instead of depending on a PDF
library. Coordinates are page millimetres with y down, as in the SVG. The output is
deterministic: the same sheets give the same bytes.
"""

from __future__ import annotations

import zlib

__all__ = ["Document", "text_width"]

PT_PER_MM = 72 / 25.4

# Helvetica advance widths (thousandths of the font size) from Adobe's standard AFM, for
# printable ASCII; the few WinAnsi characters board labels use are added below.
_ASCII = (
    "278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 "
    "556 556 556 556 556 556 556 556 556 556 278 278 584 584 584 556 "
    "1015 667 667 722 722 667 611 778 722 278 500 667 556 833 722 778 "
    "667 778 722 667 611 722 667 944 667 667 611 278 278 278 469 556 "
    "333 556 556 500 556 556 278 556 556 222 222 500 222 833 556 556 "
    "556 556 333 500 278 556 500 722 500 500 500 334 260 334 584"
)
_WIDTHS = {chr(32 + i): int(w) for i, w in enumerate(_ASCII.split())}
_WIDTHS.update({"·": 278, "×": 584, "÷": 584, "–": 556, "—": 1000, "µ": 556, "°": 400,
                "±": 584})


def text_width(text: str, size: float) -> float:
    """Width of `text` set in Helvetica at `size`, in the same unit as `size`."""
    return sum(_WIDTHS.get(c, 556) for c in text) * size / 1000


def _num(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _literal(text: str) -> bytes:
    raw = text.encode("cp1252", errors="replace")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


class Document:
    """Pages of grey rectangles and text, written with `bytes()`."""

    def __init__(self, title: str = ""):
        self.title = title
        self._pages: list[tuple[float, float, list[bytes]]] = []

    def page(self, width_mm: float, height_mm: float) -> None:
        # Points, origin top left, y down, unit millimetres.
        s = _num(PT_PER_MM)
        flip = f"{s} 0 0 -{s} 0 {_num(height_mm * PT_PER_MM)} cm".encode()
        self._pages.append((width_mm, height_mm, [flip]))

    def rect(self, x: float, y: float, w: float, h: float, gray: float = 0.0) -> None:
        self._ops.append(f"{_num(gray)} g {_num(x)} {_num(y)} {_num(w)} {_num(h)} re f".encode())

    def text(self, x: float, y: float, size: float, text: str, anchor: str = "start",
             rotated: bool = False) -> None:
        """Black text with its baseline at (x, y); rotated runs bottom to top."""
        shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[anchor] * text_width(text, size)
        turn = b"0 1 -1 0 0 0 cm " if rotated else b""
        self._ops.append(
            b"q 1 0 0 -1 " + f"{_num(x)} {_num(y)}".encode() + b" cm " + turn + b"0 g BT /F1 "
            + _num(size).encode() + b" Tf " + _num(-shift).encode() + b" 0 Td "
            + _literal(text) + b" Tj ET Q")

    @property
    def _ops(self) -> list[bytes]:
        if not self._pages:
            raise ValueError("Start a page first")
        return self._pages[-1][2]

    def __bytes__(self) -> bytes:
        objects: list[bytes] = []

        def add(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        catalog = add(b"")  # filled in once the page tree is known
        pages = add(b"")
        font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
                   b"/Encoding /WinAnsiEncoding >>")
        info = add(b"<< /Title " + _literal(self.title) + b" /Producer (DS-MSP) >>")
        kids = []
        for w, h, ops in self._pages:
            stream = zlib.compress(b"\n".join(ops), 9)
            content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream)
                          + stream + b"\nendstream")
            kids.append(add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 " % pages
                + f"{_num(w * PT_PER_MM)} {_num(h * PT_PER_MM)}".encode()
                + b"] /Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
                % (font, content)))
        objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages
        objects[pages - 1] = (b"<< /Type /Pages /Count %d /Kids [" % len(kids)
                              + b" ".join(b"%d 0 R" % k for k in kids) + b"] >>")
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for number, body in enumerate(objects, 1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
        out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
        out += (b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
                % (len(objects) + 1, catalog, info, xref))
        return bytes(out)
