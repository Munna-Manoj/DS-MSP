"""The documented settings must match the downloadable calibration targets."""

import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from ds_msp.boards import AprilGrid, Charuco, Checkerboard
from ds_msp.calib.config import build_board, load_config
from ds_msp.detect.charuco import detect_image, make_detectors
from ds_msp.rig.calib_param import load_config as load_rig

DOCS = Path(__file__).resolve().parents[2] / "docs"
TARGETS = DOCS / "assets/boards"


def _examples():
    guide = (DOCS / "how-to/prepare_calibration_board.md").read_text()
    return [textwrap.dedent(block) for block in re.findall(r"```yaml\n(.*?)\n    ```", guide, re.S)]


def _page(name, tmp_path):
    """Render at two pixels per mm. Fall back to the site's A4 preview without Poppler."""
    base = TARGETS / name
    assert base.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    preview = cv2.imread(str(base.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    assert preview is not None
    if not shutil.which("pdftoppm"):
        return cv2.resize(preview, (420, 594), interpolation=cv2.INTER_AREA)
    subprocess.run(
        [
            "pdftoppm",
            "-singlefile",
            "-r",
            "50.8",
            "-gray",
            base.with_suffix(".pdf"),
            tmp_path / name,
        ],
        check=True,
    )
    image = cv2.imread(str(tmp_path / f"{name}.pgm"), cv2.IMREAD_GRAYSCALE)
    # Fractional points in the PDF MediaBox can round up by one pixel.
    assert image.shape[0] in (594, 595) and image.shape[1] in (420, 421)
    return image[:594, :420]


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.parametrize(
    "name,index,count", [("charuco-a", 0, 24), ("checkerboard", 1, 40), ("aprilgrid", 2, 96)]
)
def test_printed_dimensions(name, index, count, tmp_path):
    if name == "aprilgrid":
        pytest.importorskip("aprilgrid")
    config = tmp_path / "board.yml"
    config.write_text(_examples()[index])
    board = build_board(load_config(str(config)))
    image = tmp_path / "photo.png"
    assert cv2.imwrite(str(image), _page(name, tmp_path))
    (obs,) = board.detect([str(image)])
    xy = obs.points_3d[obs.visibility, :2]
    uv = obs.pixels[obs.visibility]
    assert len(uv) == count
    np.testing.assert_allclose(np.ptp(uv, axis=0), 2000 * np.ptp(xy, axis=0), atol=1)
    if name == "aprilgrid":
        # Checking counts alone misses upside-down tags and incorrect corner order.
        expected = [63, 522] + xy * [2000, -2000] - 0.5
        np.testing.assert_allclose(uv, expected, atol=1)


@pytest.mark.req("NFR-DOCS-001")
def test_two_printed_boards(tmp_path):
    config = tmp_path / "rig.yml"
    config.write_text(
        "%YAML:1.0\n" + _examples()[-1] + '\nnumber_camera: 2\ncamera_models: ["kb"]\n'
    )
    specs = load_rig(str(config)).boards
    assert [spec.id_offset for spec in specs] == [0, 17]
    detectors = make_detectors(specs)
    a, b = [_page(name, tmp_path) for name in ("charuco-a", "charuco-b")]
    for image, expected in [(a, [0]), (b, [1]), (np.hstack([a, b]), [0, 1])]:
        found = detect_image(detectors, image)
        assert sorted((i, len(ids)) for i, ids, _ in found) == [(i, 24) for i in expected]


@pytest.mark.req("NFR-DOCS-001")
def test_aprilgrid_symmetric_corners(tmp_path):
    """Each gap crossing has a black square, including the outermost corners."""
    sheet = _page("aprilgrid", tmp_path)
    # At 2 px/mm the 9 mm squares start at (45, 54), 78 px apart.
    for row in range(7):
        for col in range(5):
            x, y = 45 + 78 * col, 54 + 78 * row
            assert sheet[y + 1 : y + 17, x + 1 : x + 17].max() < 32
            assert sheet[y + 9, x - 2] > 220 and sheet[y + 9, x + 19] > 220
            assert sheet[y - 2, x + 9] > 220 and sheet[y + 19, x + 9] > 220


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.parametrize("name", ["charuco-a", "charuco-b"])
def test_charuco_metric_layout(name, tmp_path):
    """At 20 pixels/mm both a 30 mm cell and a 3.75 mm inset are integral."""
    if not shutil.which("pdftoppm"):
        pytest.skip("Exact vector print measurements require Poppler")
    subprocess.run(
        ["pdftoppm", "-singlefile", "-r", "508", "-gray", TARGETS / f"{name}.pdf", tmp_path / name],
        check=True,
    )
    page = cv2.imread(str(tmp_path / f"{name}.pgm"), cv2.IMREAD_GRAYSCALE) < 128
    assert page.shape[0] in (5940, 5941) and page.shape[1] in (4200, 4201)
    # The label and scale bars start 3 mm (60 px) from the pattern; look inside that border.
    ink = np.zeros_like(page)
    ink[870 - 59 : 5070 + 59, 600 - 59 : 3600 + 59] = page[870 - 59 : 5070 + 59, 600 - 59 : 3600 + 59]
    assert page[: 870 - 60].any() and page[5070 + 60 :].any() and page[:, : 600 - 60].any()
    y = np.flatnonzero(ink.any(axis=1))
    x = np.flatnonzero(ink.any(axis=0))
    np.testing.assert_allclose([x[0], y[0], x[-1] + 1, y[-1] + 1], [600, 870, 3600, 5070], atol=1)
    for row in range(7):
        for col in range(5):
            if (row + col) % 2:
                top, left = 870 + 600 * row, 600 + 600 * col
                j, i = np.nonzero(ink[top : top + 600, left : left + 600])
                np.testing.assert_allclose(
                    [i.min(), j.min(), 599 - i.max(), 599 - j.max()], 75, atol=1
                )


@pytest.mark.req("NFR-DOCS-001", "FR-BOARDS-001")
@pytest.mark.parametrize("indices,figure", [([0, 1], "both"), ([0], "first")])
def test_studio_board_walkthrough(indices, figure, tmp_path):
    """The best-board count alone cannot distinguish a missed panel."""
    import base64
    import xml.etree.ElementTree as ET
    from collections import Counter

    from ds_msp.studio import configio, photos

    config = configio.read_values((TARGETS / "charuco-A4.yml").read_text())
    assert not config["unknown"] and not config["problems"]
    fields = config["values"]
    assert fields["boards_index"] == [0, 1] and fields["number_board"] == 2
    assert fields["length_unit"] == "m" and fields["square_size"] == 0.03
    if figure == "first":
        fields.update(boards_index=indices, number_board=1)
    folder = tmp_path / "Cam_001"
    folder.mkdir()
    image = TARGETS / "frame001.png"
    shutil.copyfile(image, folder / image.name)
    checked = photos.check_board(str(tmp_path), dict(fields, number_camera=1))
    camera, = checked["cameras"]
    assert (camera["corners_max"], camera["corners_of"]) == (24, 24)
    sample = camera["sample"]
    assert Counter(sample["boards"]) == {i: 24 for i in indices}
    root = ET.parse(TARGETS / f"check-{figure}.svg")
    shown = root.find(".//{*}image").attrib["href"]
    assert base64.b64decode(shown.split(",", 1)[1]) == image.read_bytes()
    points = [[float(c.get("cx")), float(c.get("cy"))] for c in root.findall(".//{*}circle")]
    np.testing.assert_allclose(points, sample["corners"], atol=0.1)


@pytest.mark.req("NFR-DOCS-001", "FR-BOARDS-001")
def test_studio_practice_image_matches_download(tmp_path):
    """Both practice panels come from the actual PDF, in print order."""
    if not shutil.which("pdftoppm"):
        pytest.skip("PDF raster comparison requires Poppler")
    subprocess.run(["pdftoppm", "-r", "76.2", "-gray", TARGETS / "charuco-A4.pdf",
                    tmp_path / "panel"], check=True)
    panels = sorted(tmp_path.glob("panel-*.pgm"))
    assert len(panels) == 2
    raster = np.hstack([cv2.imread(str(panel), 0) for panel in panels])
    expected = cv2.imread(str(TARGETS / "frame001.png"), 0)
    # Poppler can round the page box up by a pixel. Compare printed areas separately.
    for rendered, saved in zip(np.hsplit(raster, 2), np.hsplit(expected, 2), strict=True):
        h, w = np.minimum(rendered.shape, saved.shape)
        assert np.mean((rendered[:h, :w] < 128) != (saved[:h, :w] < 128)) < 0.005


@pytest.mark.req("NFR-DOCS-001", "FR-BOARDS-001")
@pytest.mark.integration
def test_guide_presets_match_generated_sheets(tmp_path):
    pytest.importorskip("reportlab")
    if not shutil.which("pdftoppm"):
        pytest.skip("Needs Poppler")
    guide = TARGETS
    for name, design in zip(
        ["charuco-a", "charuco-b", "aprilgrid", "checkerboard"],
        [*Charuco().sheets(2), AprilGrid(), Checkerboard()],
        strict=True,
    ):
        design.export_pdf(tmp_path / f"{name}.pdf")
        pages = []
        for root in [guide, tmp_path]:
            subprocess.run(
                [
                    "pdftoppm",
                    "-r",
                    "101.6",
                    "-singlefile",
                    "-gray",
                    root / f"{name}.pdf",
                    tmp_path / "test",
                ],
                check=True,
            )
            pages.append(cv2.imread(str(tmp_path / "test.pgm"), 0))
        np.testing.assert_array_equal(*pages)
