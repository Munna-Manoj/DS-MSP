"""FR-BOARDS-001. Use the shipped loaders and detectors on freshly generated pages."""

import math
import shutil
import subprocess
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from ds_msp.boards import AprilGrid, Charuco, Checkerboard
from ds_msp.calib.config import BoardConfig, build_board, load_config
from ds_msp.cli import run

pytestmark = pytest.mark.req("FR-BOARDS-001")


@pytest.mark.parametrize("target", [Charuco(), Charuco(first_id=17), Checkerboard(), AprilGrid()])
def test_metric_exports(target, tmp_path):
    target.export_svg(tmp_path / "target.svg")
    doc = ET.parse(tmp_path / "target.svg").getroot()
    assert (doc.get("width"), doc.get("height")) == ("210mm", "297mm")
    target.export_config(tmp_path / "target.yml")
    b = load_config(str(tmp_path / "target.yml")).board
    assert isinstance(b, BoardConfig)
    assert b == target.config()
    with pytest.raises(FileExistsError):
        Charuco().export_config(tmp_path / "target.yml")


@pytest.mark.parametrize(
    "target,count",
    [
        (Charuco(), 24),
        (Charuco(first_id=17), 24),
        (Charuco((6, 8), 24, 17, first_id=48, legacy=False), 35),
        (Charuco((6, 8), 24, 17, first_id=48, legacy=True), 35),
        (Checkerboard(), 40),
        (AprilGrid(), 96),
    ],
)
@pytest.mark.integration
def test_fresh_pdf_detection(target, count, tmp_path):
    if not shutil.which("pdftoppm"):
        pytest.skip("Needs Poppler")
    if isinstance(target, AprilGrid):
        pytest.importorskip("aprilgrid")
    target.export_pdf(tmp_path / "target.pdf")
    target.export_config(tmp_path / "target.yml")
    subprocess.run(
        [
            "pdftoppm",
            "-r",
            "101.6",
            "-singlefile",
            "-gray",
            tmp_path / "target.pdf",
            tmp_path / "page",
        ],
        check=True,
    )
    image = str(tmp_path / "page.pgm")
    cfg = load_config(str(tmp_path / "target.yml"))
    (obs,) = build_board(cfg).detect([image])
    uv = obs.pixels[obs.visibility]
    xy = obs.points_3d[obs.visibility, :2]
    assert len(uv) == count
    np.testing.assert_allclose(np.ptp(uv, axis=0), 4000 * np.ptp(xy, axis=0), atol=1)
    if isinstance(target, Charuco) and target.first_id:
        cfg.board.first_id = 0
        assert not build_board(cfg).detect([image])
    if isinstance(target, AprilGrid):
        np.testing.assert_allclose(uv, [126, 1044] + xy * [4000, -4000] - 0.5, atol=1)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Charuco(square_mm=float("nan")),
        lambda: Charuco(marker_mm=30),
        lambda: Charuco(first_id=-1),
        lambda: Charuco(first_id=984),
        lambda: Charuco(dictionary="OTHER"),
        lambda: Charuco(first_id=17).sheets(58),
        lambda: Charuco(first_id=1).rig_fields(),
        lambda: Checkerboard((3, 5)),
        lambda: AprilGrid((30, 20)),
        lambda: AprilGrid(spacing=0),
    ],
)
def test_invalid_design(make):
    with pytest.raises(ValueError):
        make()


def test_print_fit_and_orientation(tmp_path):
    with pytest.raises(ValueError, match="5 mm"):
        AprilGrid().export_svg(tmp_path / "small.svg", paper="A5")
    assert not (tmp_path / "small.svg").exists()
    Charuco((7, 5)).export_svg(tmp_path / "wide.svg")
    assert ET.parse(tmp_path / "wide.svg").getroot().get("width") == "297mm"


@pytest.mark.integration
def test_board_command(tmp_path):
    out = tmp_path / "sheets"
    args = ["board", "charuco", str(out), "--first-id", "17"]
    assert run([*args, "--paper", "A5"]) == 2 and not out.exists()
    assert run(args) == 0
    assert run(args) == 2
    assert load_config(str(out / "board.yml")).board == Charuco(first_id=17).config()
    assert (out / "board.pdf").read_bytes().startswith(b"%PDF-")
    assert (out / "board.svg").exists()


@pytest.mark.parametrize("target", [Charuco(), Charuco((6, 8), 24, 17, first_id=48), Checkerboard(), AprilGrid()])
def test_sheet_states_itself_outside_the_clear_border(target):
    """The label and both scale bars stay out of the white border the detector needs."""
    from ds_msp.boards import render

    b = target.config()
    page = render.layout(b, "A4")
    pw, ph, w, h = page
    left, top = (pw - w) / 2, (ph - h) / 2
    gap = render.clear_mm(b) - 1e-9
    marks = list(render._marks(b, page))
    for mark in marks:
        x, y = mark[1], mark[2]
        assert not (left - gap < x < left + w + gap and top - gap < y < top + h + gap), mark
        assert 0 <= x <= pw and 0 <= y <= ph
    texts = [m[4] for m in marks if m[0] == "text"]
    what, check = render.describe(b)
    assert what in texts and check in texts and f"{w:g} × {h:g} mm" in check
    # A bar with a tick every millimetre, both ways, over the pattern's whole length.
    assert sum(1 for t in texts if t.endswith(" mm") and t[:-3].isdigit()) == 2
    doc = ET.fromstring(render.svg(b, "A4"))
    assert what in "".join(doc.itertext())


def test_charuco_label_names_ids_and_layout():
    from ds_msp.boards import render

    what, _ = render.describe(Charuco((6, 8), 24, 17, first_id=48, legacy=False).config())
    assert "IDs 48–71" in what and "OpenCV 4.6+ layout" in what and "DICT_6X6_1000" in what
    assert "legacy layout" in render.describe(Charuco().config())[0]


@pytest.mark.integration
def test_checkerboard_found_on_a_dark_backing(tmp_path):
    """A checkerboard needs one white square around it; a 5 mm border on a dark table
    was not found (8 x 11 squares, 25 mm), the generated sheet is."""
    if not shutil.which("pdftoppm"):
        pytest.skip("Needs Poppler")
    target = Checkerboard()
    target.export_pdf(tmp_path / "c.pdf")
    subprocess.run(["pdftoppm", "-r", "50.8", "-singlefile", "-gray", tmp_path / "c.pdf",
                    tmp_path / "c"], check=True)
    sheet = cv2.imread(str(tmp_path / "c.pgm"), 0)
    canvas = np.full((sheet.shape[0] + 200, sheet.shape[1] + 200), 30, np.uint8)
    canvas[100:-100, 100:-100] = sheet
    ok, corners = cv2.findChessboardCorners(canvas, (5, 8))
    assert ok and len(corners) == 40


def test_measured_print():
    c = Charuco()
    same = c.check_print(150.0, 210.0)
    assert same.usable and same.size_mm == 30 and "within 0.05%" in same.message
    small = c.check_print(148.5, 207.9)
    assert small.usable and small.size_mm == pytest.approx(29.7) and "-1.00%" in small.message
    printed = c.printed(148.5, 207.9)
    fields = printed.rig_fields(1)
    assert (fields["square_size"], fields["length_square"], fields["length_marker"]) == (0.0297, 0.0297, 0.022275)
    assert printed.config() == c.config()            # the sheet keeps the design
    stretched = c.check_print(150.0, 207.0)
    assert not stretched.usable and "not square" in stretched.message
    with pytest.raises(ValueError, match="not square"):
        c.printed(150.0, 207.0)
    assert not c.check_print(30.0, 42.0).usable       # one square measured, not the pattern
    assert Checkerboard().printed(121.2, 181.8).settings()["board"]["square_size"] == 0.0202
    assert AprilGrid().printed(163.35, 240.57).settings()["board"]["tag_size"] == pytest.approx(0.0297)


def test_custom_and_fitted_pages():
    from ds_msp.boards import render

    b = Charuco().config()
    assert render.layout(b, "fit")[:2] == (math.ceil(150 + 2 * render.margin_mm(b)),
                                          math.ceil(210 + 2 * render.margin_mm(b)))
    assert render.layout(b, (300, 200))[:2] == (200, 300)     # turned to fit
    for bad in [(10, 10), (float("nan"), 300), (300,), "A7"]:
        with pytest.raises(ValueError):
            render.layout(b, bad)
    with pytest.raises(ValueError, match="white margin"):
        render.layout(Checkerboard((6, 9), 25).config(), "A4")


def test_board_command_measured(tmp_path, capsys):
    assert run(["board", "charuco", str(tmp_path / "a"), "--measured", "148.5", "207.9"]) == 0
    assert "29.700 mm" in capsys.readouterr().out
    assert "square_size: 0.0297" in (tmp_path / "a/board.yml").read_text()
    assert run(["board", "charuco", str(tmp_path / "b"), "--measured", "150", "207"]) == 2
    assert not (tmp_path / "b").exists()
    assert run(["board", "checkerboard", str(tmp_path / "c"), "--page-mm", "200", "260"]) == 0


def test_pdf_writer_structure():
    """The built-in writer: deterministic bytes, a valid cross-reference table, page sizes
    in points, and text placed with Helvetica metrics."""
    import re
    import zlib

    from ds_msp.boards import render
    from ds_msp.boards.pdf import Document, text_width

    a, b = Charuco().sheets(2)
    data = render.pdf([a.config(), b.config()], "A4")
    assert data == render.pdf([a.config(), b.config()], "A4")
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    xref = int(re.search(rb"startxref\n(\d+)", data).group(1))
    assert data[xref:].startswith(b"xref\n0 ")
    offsets = [int(o) for o in re.findall(rb"(\d{10}) 00000 n ", data[xref:])]
    for number, offset in enumerate(offsets, 1):
        assert data[offset:].startswith(b"%d 0 obj" % number)
    assert data.count(b"/Type /Page ") == 2
    assert b"/MediaBox [0 0 595.275591 841.889764]" in data

    assert text_width("100 mm", 10) == pytest.approx((556 * 3 + 278 + 833 * 2) / 100)
    doc = Document("t")
    doc.page(100, 50)
    doc.text(20, 30, 10, "(x)", "middle", rotated=True)
    stream = zlib.decompress(re.search(rb"stream\n(.*?)\nendstream", bytes(doc), re.S).group(1))
    assert b"1 0 0 -1 20 30 cm 0 1 -1 0 0 0 cm" in stream
    assert b"(\\(x\\)) Tj" in stream
    with pytest.raises(ValueError):
        Document().rect(0, 0, 1, 1)
