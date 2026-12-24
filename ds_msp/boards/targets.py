"""Physical targets and matching single-camera and rig settings."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import yaml

from ..data.boards import DEFAULT_DICTIONARY, BoardConfig
from ..markers import APRILGRID_FAMILIES, aprilgrid_family, dictionary_name, marker_count
from . import render


def _positive(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


#: Largest scale difference between the two directions that a calibration with square cells
#: accepts: about what a steel rule resolves across a 150 mm pattern (0.25 mm at each end).
STRETCH_TOLERANCE = 0.003


@dataclass(frozen=True)
class PrintCheck:
    """A measured print compared with its design."""

    scale_across: float
    scale_down: float
    #: Size of one square (ChArUco, checkerboard) or tag (AprilGrid) on the print, in mm.
    size_mm: float
    usable: bool
    message: str


def _counts(pair, minimum):
    if len(pair) != 2 or any(type(n) is not int or not minimum <= n <= 100 for n in pair):
        raise ValueError(f"Counts across and down must be integers from {minimum} to 100")


class Target:
    """Export a sheet at true scale. Existing files are never overwritten.

    ``printed_mm`` is the measured size of one square or tag on the physical print. It
    replaces the design size in the calibration settings, never on the sheet itself."""

    printed_mm: Optional[float] = None

    def config(self) -> BoardConfig:
        """The design: what the sheet shows."""
        raise NotImplementedError

    def design_mm(self) -> float:
        raise NotImplementedError

    def calibration_config(self) -> BoardConfig:
        """The design with the measured size of the print, for detection and the solver."""
        b = self.config()
        if self.printed_mm is None:
            return b
        k = self.printed_mm / self.design_mm()

        def scaled(v):  # to the nanometre, so the YAML shows 0.0297 and not 0.029699999999999997
            return round(v * k, 9)

        if b.type == "aprilgrid":
            return replace(b, tag_size=scaled(b.tag_size))
        if b.type == "charuco":
            return replace(b, square_size=scaled(b.square_size), length_square=scaled(b.length_square),
                           length_marker=scaled(b.length_marker))
        return replace(b, square_size=scaled(b.square_size))

    def check_print(self, across_mm, down_mm, *, tolerance=STRETCH_TOLERANCE) -> PrintCheck:
        """Compare the measured pattern span with the design. A uniform scale gives the
        printed square size to calibrate with; different scales across and down make the
        cells rectangles that no square-cell setting describes."""
        _positive(across_mm, "Measured width")
        _positive(down_mm, "Measured height")
        w, h = render.pattern_mm(self.config())
        sx, sy = across_mm / w, down_mm / h
        size = self.design_mm() * (sx + sy) / 2
        if not (0.8 < sx < 1.25 and 0.8 < sy < 1.25):
            return PrintCheck(sx, sy, size, False,
                              f"The measurements are {100 * (sx - 1):+.1f}% and {100 * (sy - 1):+.1f}% "
                              f"from this design ({w:g} × {h:g} mm). Check that you measured "
                              "the outer edges of the pattern on this sheet.")
        if abs(sx / sy - 1) > tolerance:
            return PrintCheck(sx, sy, size, False,
                              f"The print is {100 * (sx - 1):+.2f}% across and {100 * (sy - 1):+.2f}% "
                              f"down: the squares are not square. Reprint with scaling off or use "
                              f"a professionally printed board. Calibrating with it biases the lens.")
        if abs((sx + sy) / 2 - 1) <= 0.0005:
            return PrintCheck(sx, sy, size, True, f"The print matches the design within 0.05%. "
                              f"Calibrate with {self.design_mm():g} mm.")
        return PrintCheck(sx, sy, size, True,
                          f"The printer scaled the sheet by {100 * ((sx + sy) / 2 - 1):+.2f}%, the same in "
                          f"both directions. Calibrate with the printed size, {size:.3f} mm.")

    def printed(self, across_mm, down_mm):
        """This target with the measured print size, or ValueError when it is unusable."""
        check = self.check_print(across_mm, down_mm)
        if not check.usable:
            raise ValueError(check.message)
        return replace(self, printed_mm=round(check.size_mm, 4))

    def settings(self):
        """Single-camera YAML fields, in metres. Omit unrelated detector options."""
        b = self.calibration_config()
        keys = {
            "charuco": (
                "cols",
                "rows",
                "square_size",
                "length_square",
                "length_marker",
                "first_id",
                "legacy",
                "dictionary",
            ),
            "checkerboard": ("cols", "rows", "square_size"),
            "aprilgrid": ("tag_cols", "tag_rows", "tag_size", "tag_spacing", "family"),
        }
        return {"board": {k: getattr(b, k) for k in ("type", *keys[b.type])}}

    def export_config(self, path):
        """Write the board section for ds-msp-calibrate and, for a ChArUco board, the ``rig``
        section a rig config reads through ``board_file``."""
        doc = self.settings()
        if self.config().type == "charuco" and self.first_id % self.count == 0:
            doc["rig"] = self.rig_fields()      # the rig numbers boards, see rig_fields
        with Path(path).open("x", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False)

    def export_svg(self, path, *, paper: render.Paper = "A4"):
        """Write one vector page with physical dimensions in millimetres."""
        svg = render.svg(self.config(), paper)
        with Path(path).open("x", encoding="utf-8") as f:
            f.write(svg)

    def export_pdf(self, path, *, paper: render.Paper = "A4"):
        """Write one vector page. Install ds-msp[boards] for PDF support."""
        data = render.pdf([self.config()], paper)
        with Path(path).open("xb") as f:
            f.write(data)


@dataclass(frozen=True)
class Checkerboard(Target):
    """Plain checkerboard. Count printed squares, including the outer row and column."""

    squares: tuple[int, int] = (6, 9)
    square_mm: float = 20
    printed_mm: Optional[float] = None

    def __post_init__(self):
        _counts(self.squares, 4)
        _positive(self.square_mm, "Square size")
        if self.printed_mm is not None:
            _positive(self.printed_mm, "Printed square size")

    def design_mm(self):
        return self.square_mm

    def config(self):
        x, y = self.squares
        return BoardConfig(cols=x - 1, rows=y - 1, square_size=self.square_mm / 1000)


@dataclass(frozen=True)
class Charuco(Target):
    """ChArUco sheet with contiguous marker IDs from one of OpenCV's dictionaries
    (:data:`ds_msp.markers.DICTIONARIES`; default ``DICT_6X6_1000``, MC-Calib's)."""

    squares: tuple[int, int] = (5, 7)
    square_mm: float = 30
    marker_mm: float = 22.5
    dictionary: str = DEFAULT_DICTIONARY
    first_id: int = 0
    legacy: bool = True
    printed_mm: Optional[float] = None

    def __post_init__(self):
        if self.printed_mm is not None:
            _positive(self.printed_mm, "Printed square size")
        _counts(self.squares, 3)
        _positive(self.square_mm, "Square size")
        _positive(self.marker_mm, "Marker size")
        if self.marker_mm >= self.square_mm:
            raise ValueError("The marker must be smaller than the square")
        object.__setattr__(self, "dictionary", dictionary_name(self.dictionary))
        if type(self.legacy) is not bool:
            raise ValueError("Use a boolean legacy flag")
        size = marker_count(self.dictionary)
        if type(self.first_id) is not int or not 0 <= self.first_id <= size - self.count:
            raise ValueError(f"{self.dictionary} has markers 0 to {size - 1}; this board needs "
                             f"{self.count} of them, so the first ID must be 0 to "
                             f"{size - self.count}" if self.count <= size else
                             f"{self.dictionary} has only {size} markers; this board needs "
                             f"{self.count}. Choose fewer squares or a larger dictionary")

    def design_mm(self):
        return self.square_mm

    @property
    def count(self):
        return self.config().charuco_specs()[0].n_markers

    def config(self):
        x, y = self.squares
        return BoardConfig(
            type="charuco",
            cols=x - 1,
            rows=y - 1,
            square_size=self.square_mm / 1000,
            length_square=self.square_mm / 1000,
            length_marker=self.marker_mm / 1000,
            first_id=self.first_id,
            legacy=self.legacy,
            dictionary=self.dictionary,
        )

    def sheets(self, count):
        """Allocate adjacent, disjoint marker ranges for equal-size panels."""
        if type(count) is not int or not 1 <= count <= 64:
            raise ValueError("Choose 1 to 64 boards")
        return [replace(self, first_id=self.first_id + i * self.count) for i in range(count)]

    def rig_fields(self, count=1):
        """Top-level Studio/rig board fields. Camera count is independent of panel count."""
        b = self.calibration_config()
        sheets = self.sheets(count)
        if self.first_id % self.count:
            raise ValueError(f"The rig needs a first marker ID divisible by {self.count}")
        return dict(
            number_board=count,
            boards_index=[s.first_id // self.count for s in sheets],
            number_x_square=b.cols + 1,
            number_y_square=b.rows + 1,
            square_size=b.square_size,
            length_square=b.length_square,
            length_marker=b.length_marker,
            length_unit="m",
            charuco_legacy=b.legacy,
            charuco_dictionary=b.dictionary,
        )


@dataclass(frozen=True)
class AprilGrid(Target):
    """Kalibr-style AprilGrid: tags of one family (default 36h11) with a black square at each
    gap crossing. :data:`ds_msp.markers.APRILGRID_FAMILIES` lists the families."""

    tags: tuple[int, int] = (4, 6)
    tag_mm: float = 30
    spacing: float = 0.3
    printed_mm: Optional[float] = None
    family: str = "t36h11"

    def design_mm(self):
        return self.tag_mm

    def __post_init__(self):
        if self.printed_mm is not None:
            _positive(self.printed_mm, "Printed tag size")
        _counts(self.tags, 1)
        _positive(self.tag_mm, "Tag size")
        _positive(self.spacing, "Gap to tag ratio")
        object.__setattr__(self, "family", aprilgrid_family(self.family))
        size = marker_count(APRILGRID_FAMILIES[self.family])
        if math.prod(self.tags) > size:
            raise ValueError(f"{self.family[1:]} has {size} distinct tags; this grid needs "
                             f"{math.prod(self.tags)}")

    def config(self):
        x, y = self.tags
        return BoardConfig(
            type="aprilgrid",
            tag_cols=x,
            tag_rows=y,
            tag_size=self.tag_mm / 1000,
            tag_spacing=self.spacing,
            family=self.family,
        )
