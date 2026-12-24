"""Target parameters shared by generation and calibration. No rendering dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

#: OpenCV's name of the marker dictionary MC-Calib's boards use, and every board's default.
DEFAULT_DICTIONARY = "DICT_6X6_1000"


@dataclass
class BoardSpec:
    """The ChArUco geometry from MC-Calib's config (one entry per board)."""

    n_x: int
    n_y: int
    length_square: float  # marker-generation square length (e.g. 0.04)
    length_marker: float  # marker-generation marker length (e.g. 0.03)
    square_size: float  # metric spacing used for the 3-D points (e.g. 0.192)
    id_offset: Optional[int] = None  # first marker id; None = cumulative over earlier specs
    dictionary: str = DEFAULT_DICTIONARY  # OpenCV dictionary name, see ds_msp.markers

    @property
    def n_corners(self) -> int:
        """Interior chessboard corner count, ``(n_x - 1) * (n_y - 1)``."""
        return (self.n_x - 1) * (self.n_y - 1)

    @property
    def n_markers(self) -> int:
        """ArUco marker count on this board, ``floor(n_x * n_y / 2)`` (markers fill the
        non-chessboard cells of the checker pattern)."""
        # DICT markers fill the non-chessboard cells: floor(n_x*n_y / 2).
        return (self.n_x * self.n_y) // 2


@dataclass
class BoardConfig:
    """Board geometry, one dataclass covering all three board types.

    Only the fields relevant to ``type`` need to be set; the rest keep their defaults and
    are ignored by the calibration builder. ``rows``/``cols`` are always **interior corner**
    counts for ``"checkerboard"``/``"charuco"``; ``"aprilgrid"``
    uses the separate ``tag_rows``/``tag_cols``/``tag_size``/``tag_spacing`` fields instead.
    """

    type: str = "checkerboard"  # "checkerboard" | "charuco" | "aprilgrid"

    # checkerboard / charuco (single-board) shared geometry -- interior corner counts
    rows: int = 0
    cols: int = 0
    square_size: float = 0.0  # metric 3-D spacing

    # charuco-only
    boards: List[Dict] = field(default_factory=list)  # multi-board override
    length_square: float = 0.0  # marker-generation square size; 0 -> square_size
    length_marker: float = 0.0  # marker-generation inner marker size
    legacy: bool = True
    dictionary: str = DEFAULT_DICTIONARY  # every board's; a ``boards`` entry may name its own
    charuco_detector: Optional[str] = None  # standard|refined|edge; None -> default
    tuned: Optional[bool] = None  # superseded by charuco_detector
    min_corners: int = 4

    # checkerboard-only
    larger: bool = False
    marker: bool = False

    # aprilgrid-only
    tag_rows: int = 6
    tag_cols: int = 6
    tag_size: float = 0.088
    tag_spacing: float = 0.3
    family: str = "t36h11"
    scales: List[float] = field(default_factory=lambda: [1, 2, 3])
    recover: bool = False
    first_id: int = 0  # ChArUco, first marker in a single sheet or a set

    def charuco_specs(self) -> list[BoardSpec]:
        """Resolve marker ratios and interior counts for calibration and printing."""
        result = []
        for index, b in enumerate(self.boards or [vars(self)]):
            size = b["square_size"]
            square = b.get("length_square") or self.length_square or size
            marker = b.get("length_marker") or self.length_marker or square * 0.75
            offset = b.get("first_id", self.first_id if index == 0 else None)
            result.append(
                BoardSpec(
                    b["cols"] + 1,
                    b["rows"] + 1,
                    square,
                    marker,
                    size,
                    id_offset=offset if offset or index else None,
                    dictionary=b.get("dictionary") or self.dictionary or DEFAULT_DICTIONARY,
                )
            )
        return result
