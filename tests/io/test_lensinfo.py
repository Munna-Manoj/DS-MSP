"""``ds_msp.io.lensinfo``: the conversion-ready calibration export (format, budget, integrity)."""
import numpy as np
import pytest

from ds_msp.io.lensinfo import DEFAULT_LIMIT, board_lattice, build_lensinfo, decode, encode, is_lensinfo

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
