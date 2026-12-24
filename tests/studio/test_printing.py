"""Studio sends exactly the board fields that generated the preview to every camera."""

import base64
import shutil
import subprocess

import cv2
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ds_msp.detect.charuco import detect_image, make_detectors  # noqa: E402
from ds_msp.rig.calib_param import load_config  # noqa: E402
from ds_msp.studio import configio  # noqa: E402
from ds_msp.studio.server import WRITE_HEADER, create_app  # noqa: E402

pytestmark = pytest.mark.req("FR-BOARDS-001")
URL = "/api/boards/generate"
DESIGN = dict(
    kind="charuco", across=5, down=7, size=30, marker=22.5, paper="A4", count=2, start=1
)
HEADERS = {WRITE_HEADER: "1"}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app([str(tmp_path)]), headers=HEADERS) as client:
        yield client


@pytest.mark.integration
@pytest.mark.parametrize("cameras", [1, 2, 8])
def test_apply_settings(client, cameras, tmp_path):
    preview = client.post(URL, json=DESIGN).json()
    assert preview["ids"] == [[17, 33], [34, 50]]
    assert preview["layout"] == [210, 297, 150, 210]
    assert preview["svg"] != client.post(URL, json={**DESIGN, "page": 1}).json()["svg"]
    board = configio.read_values(preview["rig"])
    assert board["values"] == preview["fields"] and not board["problems"]
    values = {**board["values"], "number_camera": cameras, "camera_models": ["kb"] * cameras}
    clean, issues = configio.check_values(values)
    assert not issues
    path = tmp_path / "config.yml"
    configio.write_config(path, clean)
    cfg = load_config(str(path))
    assert cfg.number_camera == cameras
    assert [b.id_offset for b in cfg.boards] == [17, 34]
    assert all(b.square_size == 0.03 and b.length_marker == 0.0225 for b in cfg.boards)


@pytest.mark.integration
def test_two_page_detection(client, tmp_path):
    pytest.importorskip("reportlab")
    if not shutil.which("pdftoppm"):
        pytest.skip("Needs Poppler")
    res = client.post(URL, json={**DESIGN, "pdf": True}).json()
    pdf = tmp_path / "pair.pdf"
    pdf.write_bytes(base64.b64decode(res["pdf"]))
    subprocess.run(["pdftoppm", "-r", "101.6", "-gray", pdf, tmp_path / "sheet"], check=True)
    fields = client.post(URL, json=DESIGN).json()["fields"]
    path = tmp_path / "rig.yml"
    configio.write_config(path, dict(fields, number_camera=2, camera_models=["kb"]))
    detectors = make_detectors(load_config(str(path)).boards)
    pages = sorted(tmp_path.glob("sheet-*.pgm"))
    assert len(pages) == 2
    for i, page in enumerate(pages):
        found = detect_image(detectors, cv2.imread(str(page), 0))
        assert [(k, len(ids)) for k, ids, _ in found] == [(i, 24)]


@pytest.mark.parametrize(
    "change",
    [
        dict(count=60),
        dict(page=2),
        dict(across=-1),
        dict(size=0),
        dict(paper="A5"),
        dict(marker=None),
        dict(first_id=1),
        dict(kind="bad"),
    ],
)
def test_bad_design(client, change):
    assert client.post(URL, json={**DESIGN, **change}).status_code == 400


def test_read_only(tmp_path):
    with TestClient(create_app([str(tmp_path)], read_only=True), headers=HEADERS) as client:
        assert client.post(URL, json=DESIGN).status_code == 403


@pytest.mark.integration
def test_measured_print_settings(client):
    """A uniform print scale changes the settings, never the sheet; a stretch gives none."""
    design = {**DESIGN, "count": 1, "start": 0}
    plain = client.post(URL, json=design).json()
    assert plain["check"] is None and plain["label"][0].startswith("ChArUco 5 × 7 squares")
    small = client.post(URL, json={**design, "measured": {"across": 148.5, "down": 207.9}}).json()
    assert small["check"]["usable"] and small["svg"] == plain["svg"]
    assert small["fields"]["square_size"] == 0.0297 and small["fields"]["length_marker"] == 0.022275
    assert configio.read_values(small["rig"])["values"]["length_square"] == 0.0297
    bent = client.post(URL, json={**design, "measured": {"across": 150, "down": 207}}).json()
    assert not bent["check"]["usable"] and bent["fields"] is None and bent["settings"] is None
    blank = client.post(URL, json={**design, "measured": {"across": "", "down": ""}}).json()
    assert blank["check"] is None and blank["fields"] == plain["fields"]
    custom = client.post(URL, json={**design, "paper": "custom", "page_mm": [250, 300]}).json()
    assert custom["layout"][:2] == [250, 300]
    assert client.post(URL, json={**design, "paper": "custom"}).status_code == 400


@pytest.mark.integration
def test_downloaded_board_yaml_drives_the_rig(client, tmp_path):
    """The Board YAML Studio offers holds the rig keys of the whole set, with its dictionary,
    so a rig config can name it as board_file."""
    design = {**DESIGN, "dictionary": "DICT_5X5_250"}
    got = client.post(URL, json=design).json()
    assert got["fields"]["charuco_dictionary"] == "DICT_5X5_250"
    (tmp_path / "board.yml").write_text(got["settings"])
    (tmp_path / "rig.yml").write_text('%YAML:1.0\n---\nnumber_camera: 2\nboard_file: "board.yml"\n')
    specs = load_config(str(tmp_path / "rig.yml")).boards
    assert [(s.id_offset, s.dictionary) for s in specs] == [(17, "DICT_5X5_250"), (34, "DICT_5X5_250")]
    april = client.post(URL, json={**DESIGN, "kind": "aprilgrid", "across": 4, "down": 6,
                                   "spacing": 0.3, "family": "t25h9"}).json()
    assert "AprilGrid 25h9" in april["label"][0] and "family: t25h9" in april["settings"]
