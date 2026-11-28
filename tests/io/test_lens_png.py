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


def test_one_lost_code_per_parity_group_is_rebuilt(blob, qr_png):
    img = _pixels(qr_png)
    band = (img.shape[0] - img.shape[1]) // 2
    img[:band, : 2 * (img.shape[1] // 5)] = 0          # erase data codes 0 (even) and 1 (odd)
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
