"""``ds_msp.io.lens_png``: the picture carries the payload exactly (PNG chunk); the QR version also
survives a screenshot within the tested range; a picture without codes refuses a screenshot."""
import cv2
import numpy as np
import pytest

from ds_msp.io.lens_png import NO_QR_HINT, decode_image, decode_png, encode_png, render
from ds_msp.io.lensinfo import build_lensinfo, decode, encode

pytestmark = pytest.mark.req("FR-IO-006")


@pytest.fixture(scope="module")
def blob(wide_kb, lens_views, lens_size):
    W, H = lens_size
    XS, VS, poses = lens_views(wide_kb, np.arange(6) * 0.06, np.arange(6) * 0.06, n_views=150,
                               seed=4)
    return build_lensinfo(wide_kb, XS, VS, poses, W, H)


@pytest.fixture(scope="module")
def art_png(blob):
    return encode_png(blob)


@pytest.fixture(scope="module")
def qr_png(blob):
    return encode_png(blob, qr=True)


def _pixels(png):
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def _code_boxes(img):
    """``(x, y, w, h)`` of each code's white background, top row first, left to right."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    n, _, st, _ = cv2.connectedComponentsWithStats((g == 255).astype(np.uint8))
    boxes = [tuple(int(v) for v in b[:4]) for b in st[1:n]
             if b[2] > img.shape[1] // 20 and b[3] > img.shape[1] // 20]
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def test_payload_re_encodes_to_the_same_bytes(blob):
    assert encode(decode(blob)) == blob


@pytest.mark.parametrize("which", ["art_png", "qr_png"])
def test_chunk_round_trip(blob, which, request):
    assert decode_png(request.getfixturevalue(which)) == blob


def test_default_picture_is_art_only(art_png, qr_png):
    art, shared = _pixels(art_png), _pixels(qr_png)
    assert art.shape[0] == art.shape[1]                 # square art, no code bands
    assert shared.shape[0] > shared.shape[1]            # bands above and below
    assert len(art_png) < len(qr_png)


def test_screenshot_of_art_only_picture_is_refused_with_the_reason(art_png):
    with pytest.raises(ValueError, match="carries no QR codes"):
        decode_image(_pixels(art_png))
    assert "--qr" in NO_QR_HINT


@pytest.mark.parametrize("scale,interp,quality", [
    (0.4, cv2.INTER_AREA, 40),        # smallest scale of the tested range, worst JPEG
    (0.7, cv2.INTER_LINEAR, 70),
    (1.3, cv2.INTER_AREA, 40),
    (2.0, cv2.INTER_LINEAR, None),    # largest scale, lossless
])
def test_qr_screenshot_decodes_within_tested_range(blob, qr_png, scale, interp, quality):
    shot = cv2.resize(_pixels(qr_png), None, fx=scale, fy=scale, interpolation=interp)
    if quality is not None:
        shot = cv2.imdecode(cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, quality])[1],
                            cv2.IMREAD_COLOR)
    assert decode_image(shot) == blob
    assert decode_png(cv2.imencode(".png", shot)[1].tobytes()) == blob   # chunk gone: from QR


@pytest.mark.parametrize("crop,scale,quality", [
    (0.02, 1.0, None),                # the reported case: 2% off every side failed even at 1x
    (0.03, 0.5, 70),
    (0.05, 0.6, None),
    (0.07, 0.4, 40),                  # the edge margin, smallest scale, worst JPEG
    (0.07, 2.0, None),
])
def test_qr_picture_cropped_on_every_side_decodes(blob, qr_png, crop, scale, quality):
    """Every code keeps EDGE of the picture from each side, so an equal crop up to that much still
    holds every code whole. Before, the code rows started 0.7% of the height from the top and a 2%
    crop cut every code."""
    img = _pixels(qr_png)
    h, w = img.shape[:2]
    dy, dx = int(h * crop), int(w * crop)
    shot = cv2.resize(img[dy:h - dy, dx:w - dx], None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if quality is not None:
        shot = cv2.imdecode(cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, quality])[1],
                            cv2.IMREAD_COLOR)
    assert decode_image(shot) == blob


def test_every_code_keeps_the_edge_margin(qr_png):
    """The white background of every code lies at least EDGE of the height from the top and bottom
    and EDGE of the width from the sides."""
    from ds_msp.io.lens_png import EDGE, NPAR, NQR

    img = _pixels(qr_png)
    h, w = img.shape[:2]
    boxes = _code_boxes(img)
    assert len(boxes) == NQR + NPAR
    for x, y, bw, bh in boxes:
        assert min(y, h - y - bh) >= EDGE * h and min(x, w - x - bw) >= EDGE * w, (x, y, bw, bh)


def test_a_picture_written_before_the_edge_margin_still_decodes():
    """The layout changed, the code text did not: a shareable lens.png written by the earlier layout
    (rows at the very edge, evenly spread; here a 0.45x JPEG of one) still decodes."""
    from pathlib import Path

    data = Path(__file__).parent / "data"
    shot = cv2.imread(str(data / "lens_share_v1_layout.jpg"))
    assert decode_image(shot) == (data / "lensinfo_v1.dsl").read_bytes()


def test_too_few_codes_read_says_how_many_not_that_there_are_none(qr_png):
    """A picture whose top row of codes is gone says how many codes it read; before, a picture
    that showed codes could be told it "carries no QR codes"."""
    img = _pixels(qr_png)
    top = _code_boxes(img)[:5]
    img[: max(y + bh for _x, y, _w, bh in top) + 1] = 0           # the top row of codes, erased
    with pytest.raises(ValueError, match=r"only 5 of its 10 could be read") as e:
        decode_image(img)
    assert "no QR codes" not in str(e.value)


def test_codes_all_cut_off_by_a_crop_are_not_called_missing(qr_png):
    """Cropped well past the edge margin, every code is cut: the error says the codes look cut
    off, not that the picture has none."""
    img = _pixels(qr_png)
    h, w = img.shape[:2]
    dy, dx = int(h * 0.12), int(w * 0.12)
    with pytest.raises(ValueError, match="look like QR codes") as e:
        decode_image(img[dy:h - dy, dx:w - dx])
    assert "no QR codes" not in str(e.value)


def test_an_opencv_error_on_a_bad_patch_is_not_raised(monkeypatch, qr_png):
    """OpenCV 5.0 raises cv2.error on some degenerate candidates (seen on a 2%-cropped picture at
    1.5x). A failing read counts as unreadable; decoding goes on and ends in a ValueError."""
    import ds_msp.io.lens_png as lp

    class Raising:
        def detectAndDecode(self, im):
            raise cv2.error("degenerate candidate")

        def detectAndDecodeMulti(self, im):
            raise cv2.error("degenerate candidate")

    monkeypatch.setattr(lp.cv2, "QRCodeDetector", Raising)
    with pytest.raises(ValueError):
        lp.decode_image(_pixels(qr_png)[:400, :400])


def test_one_lost_code_per_parity_group_is_rebuilt(blob, qr_png):
    img = _pixels(qr_png)
    for x, y, bw, bh in _code_boxes(img)[:2]:           # erase data codes 0 (even) and 1 (odd)
        img[y:y + bh, x:x + bw] = 0
    assert decode_image(img) == blob


def test_unreadable_image_raises():
    with pytest.raises(ValueError):
        decode_image(np.zeros((400, 300, 3), np.uint8))


def test_render_is_deterministic(blob):
    assert np.array_equal(render(blob, size=600), render(blob, size=600))


def test_cli_writes_a_shareable_png_without_converting(blob, tmp_path):
    from ds_msp.cli import run
    from ds_msp.io.lensinfo import write_lensinfo

    src = write_lensinfo(tmp_path / "lensinfo.dsl", blob)
    out = tmp_path / "lens_share.png"
    assert run(["convert", "--lensinfo", str(src), "--png", str(out), "--qr"]) == 0
    assert decode_image(cv2.imread(str(out))) == blob


@pytest.mark.req("FR-IO-006")
def test_codes_that_do_not_form_a_payload_are_not_called_missing(monkeypatch):
    """A picture with lensinfo QR codes that do not assemble (an older format) says so, rather
    than claiming the picture has no codes."""
    import ds_msp.io.lens_png as lp

    def fake(img, found=None):
        found.take("DSL04IRJUYMQABB3AMBQBQ")        # a pre-release code: header does not parse
        return None
    monkeypatch.setattr(lp, "_from_qr", fake)
    with pytest.raises(ValueError, match="older lensinfo format") as e:
        lp.decode_image(np.zeros((64, 64, 3), np.uint8))
    assert "no QR codes" not in str(e.value)


def test_a_converted_pinhole_lens_is_drawn_only_where_it_is_valid():
    """The picture of a converted RadTan lens is drawn through RadTan, within its field of view,
    and still carries the whole payload."""
    from ds_msp.io.lens_png import _valid_angle
    from ds_msp.io.lensinfo import Conversion

    assert _valid_angle(None) == 180.0
    assert _valid_angle(Conversion("radtan", np.zeros(9), 0.6, 130.0, 65.0)) == 65.0
    assert _valid_angle(Conversion("radtan", np.zeros(9), 0.6, None, 70.0)) == 89.0
    assert _valid_angle(Conversion("ds", np.zeros(6), 0.3, None, 100.0)) == 180.0


def test_a_clipped_pinhole_lens_draws_nothing_beyond_its_valid_angle():
    """Grid lines of a view that crosses the valid angle stop there; before, a line between two
    kept corners was drawn through rays beyond it, which a pinhole flings far off the image."""
    from pathlib import Path

    import cv2

    from ds_msp.io.lens_png import INK, _draw_art, _info_dict
    from ds_msp.io.lensinfo import decode, with_conversion
    from ds_msp.models.registry import model_class

    src = decode((Path(__file__).parent / "data" / "lensinfo_v1.dsl").read_bytes())
    W, H = src.width, src.height
    f = float(np.hypot(W, H)) / 2 / np.radians(95)            # the fixture's KB focal
    rt = model_class("radtan").from_params(np.array([f, f, 321.5, 238.0, 0, 0, 0, 0, 0]))
    info, lens = _info_dict(with_conversion(src, rt, fit_rms_px=0.5, max_fov_deg=100.0,
                                            fit_reach_deg=50.0))
    size = 900
    art = _draw_art(info, lens, size, 50.0)
    s = size * 0.80 / max(W, H)
    ox, oy = size / 2 - W * s / 2, size / 2 - H * s / 2
    lit = np.abs(art.astype(int) - np.array(INK)).sum(2) > 60
    x0, y0 = int(round(ox)), int(round(oy))
    x1, y1 = int(round(ox + W * s)), int(round(oy + H * s))
    cv2.rectangle(lit.view(np.uint8), (x0, y0), (x1, y1), 0, 5)  # the sensor outline
    yy, xx = np.nonzero(lit)
    r = np.hypot(xx - (ox + 321.5 * s), yy - (oy + 238.0 * s))
    r_limit = f * np.tan(np.radians(50)) * s                   # radtan radius at 50 deg, no distortion
    assert len(r) and r.max() < r_limit + 8, (r.max(), r_limit)


@pytest.mark.parametrize("ext", [".jpg", ".webp"])
def test_reading_a_resized_qr_screenshot_file_that_is_not_a_png(blob, qr_png, tmp_path, ext):
    """``read_lensinfo`` (behind ``ds-msp convert --lensinfo``) opens a screenshot saved as JPEG or
    WebP, not only one saved as PNG, as the Studio upload already does."""
    from ds_msp.io.lensinfo import read_lensinfo

    shot = cv2.resize(_pixels(qr_png), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    path = tmp_path / ("lens_share_small" + ext)
    assert cv2.imwrite(str(path), shot)
    assert encode(read_lensinfo(path)) == blob


def test_reading_a_picture_file_without_codes_names_the_reason(art_png, tmp_path):
    from ds_msp.io.lensinfo import read_lensinfo

    path = tmp_path / "lens_small.jpg"
    assert cv2.imwrite(str(path), cv2.resize(_pixels(art_png), None, fx=0.6, fy=0.6))
    with pytest.raises(ValueError, match="no QR codes"):
        read_lensinfo(path)
