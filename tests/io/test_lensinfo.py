"""``ds_msp.io.lensinfo``: the conversion-ready calibration export (format, budget, integrity)."""
from pathlib import Path

import numpy as np
import pytest

from ds_msp.io.lensinfo import (DEFAULT_LIMIT, VERSION, board_lattice, build_lensinfo, decode, encode,
                                is_lensinfo, with_conversion)

pytestmark = pytest.mark.req("FR-IO-006")

def test_round_trip_keeps_lens_size_and_exact_masks(wide_kb, lens_views, lens_size):
    W, H = lens_size
    xs = ys = np.arange(6) * 0.06
    XS, VS, poses = lens_views(wide_kb, xs, ys)
    blob = build_lensinfo(wide_kb, XS, VS, poses, W, H)
    assert is_lensinfo(blob) and len(blob) <= DEFAULT_LIMIT
    info = decode(blob)
    assert info.model == "kb" and (info.width, info.height) == (W, H)
    np.testing.assert_allclose(info.params, np.float32(wide_kb.params), rtol=1e-6)
    np.testing.assert_allclose(info.xs, xs, atol=1e-3)
    # every decoded mask is one of the calibration's detected sets, bit-exact
    truth_masks = {tuple(v) for v in VS}
    assert all(tuple(m) in truth_masks for m in info.masks)
    # 8-bit poses: within half a quantisation step of a real pose
    P = np.asarray([np.r_[r, t] for r, t in poses])
    step = (P.max(0) - P.min(0)) / 255
    in_steps = np.min((np.abs(info.poses[:, None, :] - P[None]) / step).max(-1), axis=1)
    assert np.all(in_steps <= 0.6)
    assert encode(info) == blob          # re-encoding a decoded file is stable


def test_budget_is_respected(wide_kb, lens_views, lens_size):
    W, H = lens_size
    XS, VS, poses = lens_views(wide_kb, np.arange(6) * 0.06, np.arange(6) * 0.06, n_views=200, seed=1)
    for limit in (384, 768, 1024):
        blob = build_lensinfo(wide_kb, XS, VS, poses, W, H, limit=limit)
        assert len(blob) <= limit
        assert len(decode(blob).poses) > (limit - 120) // 13      # at least ~13 B per view


def test_corruption_is_detected(wide_kb, lens_views, lens_size):
    W, H = lens_size
    XS, VS, poses = lens_views(wide_kb, np.arange(6) * 0.06, np.arange(6) * 0.06, n_views=20, seed=2)
    blob = bytearray(build_lensinfo(wide_kb, XS, VS, poses, W, H))
    blob[40] ^= 0x10
    assert not is_lensinfo(bytes(blob))
    with pytest.raises(ValueError, match="CRC"):
        decode(bytes(blob))


def test_non_uniform_lattice_aprilgrid_like(wide_kb, lens_views, lens_size):
    W, H = lens_size
    tag, gap = 0.04, 0.012                              # AprilGrid corners: tag edges, not a uniform pitch
    edges = np.sort(np.r_[np.arange(5) * (tag + gap), np.arange(5) * (tag + gap) + tag])
    XS, VS, poses = lens_views(wide_kb, edges, edges, n_views=30, seed=3)
    info = decode(build_lensinfo(wide_kb, XS, VS, poses, W, H))
    np.testing.assert_allclose(info.xs, edges, atol=1e-3)
    assert info.masks.shape[1] == len(edges) ** 2


def test_non_planar_target_is_rejected():
    with pytest.raises(ValueError, match="planar"):
        board_lattice([np.array([[0, 0, 0], [0.1, 0, 0.05], [0, 0.1, 0]], float)])


@pytest.mark.parametrize("sigma", [0.0, 0.5, 1.5])
def test_residual_scale_recovers_corner_noise(wide_kb, lens_views, lens_size, sigma):
    from ds_msp.io.lensinfo import residual_scale, rodrigues

    W, H = lens_size
    XS, VS, poses = lens_views(wide_kb, np.arange(6) * 0.06, np.arange(6) * 0.06, n_views=80,
                               seed=2)
    rng = np.random.default_rng(7)
    US = []
    for X, (r, t) in zip(XS, poses):
        uv, _ = wide_kb.project(np.asarray(X, float) @ rodrigues(np.ravel(r)).T + np.ravel(t))
        US.append(uv + rng.normal(0, sigma, uv.shape))
    s = residual_scale(wide_kb, XS, US, VS, poses)
    assert abs(s - sigma) <= 0.08 * sigma + 1e-9
    info = decode(build_lensinfo(wide_kb, XS, VS, poses, W, H, robust_scale=s))
    assert abs(info.robust_scale - s) <= 1e-3 * max(s, 1.0)   # stored as float16


# -- version 2: origin byte and a converted lens next to the original calibration --------------
V1_FILE = Path(__file__).parent / "data" / "lensinfo_v1.dsl"


def test_a_version_1_file_still_reads_as_a_calibration():
    """A genuine v1 payload (written before version 2) decodes, and re-encodes as v2 with the
    same lens and views."""
    blob = V1_FILE.read_bytes()
    assert blob[4] == 1
    info = decode(blob)
    assert info.model == "kb" and len(info.poses) == 40 and info.converted is None
    assert abs(info.robust_scale - 0.25) < 1e-3
    again = decode(encode(info))
    assert encode(info)[4] == VERSION == 2 and again.converted is None
    np.testing.assert_array_equal(again.params, info.params)
    np.testing.assert_array_equal(again.masks, info.masks)
    np.testing.assert_allclose(again.poses, info.poses, atol=1e-12)


def test_a_converted_file_keeps_the_original_and_adds_the_converted_lens():
    from ds_msp.models.registry import model_class

    info = decode(V1_FILE.read_bytes())
    ds = model_class("ds").from_params(np.array([300.0, 301.0, 320.0, 240.0, -0.2, 0.6]))
    blob = with_conversion(info, ds, fit_rms_px=0.42, max_fov_deg=130.0, fit_reach_deg=64.9)
    out = decode(blob)
    assert out.model == info.model and out.source_model().name == "kb"
    np.testing.assert_array_equal(out.params, info.params)
    np.testing.assert_array_equal(out.masks, info.masks)
    np.testing.assert_allclose(out.poses, info.poses, atol=1e-12)
    c = out.converted
    assert c.model == "ds" and out.lens_model().name == "ds"
    np.testing.assert_allclose(c.params, ds.params, rtol=1e-6)
    assert abs(c.fit_rms_px - 0.42) < 1e-3 and c.max_fov_deg == 130.0 and abs(c.fit_reach_deg - 64.9) < 0.05
    # converting again replaces the converted lens; the original stays
    kb2 = with_conversion(out, info.source_model(), fit_rms_px=0.0, max_fov_deg=None, fit_reach_deg=90.0)
    again = decode(kb2)
    assert again.converted.model == "kb" and again.converted.max_fov_deg is None
    assert len(blob) - len(encode(info)) == 1 + 2 + 1 + 6 * 4 + 3 * 2   # the DS block
    np.testing.assert_array_equal(again.masks, info.masks)
