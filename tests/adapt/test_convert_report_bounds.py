"""``convert_from_lensinfo`` says when a fitted parameter ends at the edge of the target's valid
range (``param_bounds``) and when the fit stopped on its evaluation cap, so neither reads as a
failed conversion. Both are reports only: the fit itself is unchanged."""

import numpy as np
import pytest

from ds_msp.adapt import convert_from_lensinfo
from ds_msp.io.lensinfo import build_lensinfo, rodrigues, write_lensinfo
from ds_msp.models.eucm import EUCMModel
from ds_msp.models.kb import KannalaBrandtModel

W, H = 1280, 960


def _blob(fov_deg=180.0, n_views=24, seed=0):
    """A noise-free KB lensinfo with board views spread over the field of view."""
    tmax = np.radians(fov_deg / 2)
    f = np.hypot(W, H) / 2 / tmax
    lens = KannalaBrandtModel(f, f, W / 2 + 3.1, H / 2 - 2.4, 0.02, -0.01, 0.003, -0.0005)
    rng = np.random.default_rng(seed)
    g = np.mgrid[0:6, 0:8].reshape(2, -1).T * 0.06
    Xb = np.c_[g, np.zeros(len(g))]
    ctr = Xb.mean(0)
    XS, VS, PS = [], [], []
    while len(XS) < n_views:
        th = np.arccos(1 - rng.uniform() * (1 - np.cos(tmax * 0.9)))
        ph = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(0.35, 0.9)
        c = d * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        z = -c / np.linalg.norm(c)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        R = np.c_[x, np.cross(z, x), z] @ rodrigues(rng.normal(size=3) * np.radians(20))
        t = c - R @ ctr
        uv, v = lens.project(Xb @ R.T + t)
        v = np.asarray(v, bool) & np.all(np.isfinite(uv), 1)
        v &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if v.sum() >= 10:
            r = rodrigues_inv(R)
            XS.append(Xb.copy())
            VS.append(v)
            PS.append((r, t))
    return build_lensinfo(lens, XS, VS, PS, W, H)


def rodrigues_inv(R):
    """Rotation vector of ``R`` (angles below pi)."""
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if a < 1e-12:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * a / (2 * np.sin(a))


class _EUCMAlphaCapped(EUCMModel):
    """EUCM with ``alpha <= 0.3``: a manufactured target whose best fit to a 180 deg KB lens
    lies beyond the cap, so the bounded optimum binds ``alpha`` at 0.3."""

    name = "eucm"

    @classmethod
    def param_bounds(cls):
        lb, ub = EUCMModel.param_bounds()
        ub = ub.copy()
        ub[4] = 0.3
        return lb, ub


@pytest.fixture(scope="module")
def blob():
    return _blob()


@pytest.fixture(scope="module")
def capped(blob):
    """The capped-alpha conversion, solved once for the tests that read it."""
    return convert_from_lensinfo(blob, _EUCMAlphaCapped)


@pytest.mark.req("FR-ADAPT-003")
def test_a_parameter_at_its_bound_is_reported(blob, capped):
    free, _ = convert_from_lensinfo(blob, "eucm")
    assert free.alpha > 0.35                     # the unconstrained optimum is beyond the cap
    model, r = capped
    assert model.alpha == pytest.approx(0.3, abs=1e-6)
    assert [(b["param"], b["side"]) for b in r["at_bounds"]] == [("alpha", "upper")]
    b = r["at_bounds"][0]
    assert b["bound"] == 0.3 and b["value"] == pytest.approx(0.3, abs=1e-6)
    assert b["lower"] == pytest.approx(1e-6) and b["upper"] == 0.3
    assert r["notes"][0] == (f"alpha={b['value']:.4f} is at the edge of eucm's valid range "
                             "[1e-06, 0.3]: this is the best eucm fit within it")


@pytest.mark.req("FR-ADAPT-003")
def test_an_interior_fit_reports_no_bound_and_no_cap(blob):
    _, r = convert_from_lensinfo(blob, "eucm")
    assert r["at_bounds"] == []
    assert r["hit_max_nfev"] is False and r["nfev"] < r["max_nfev"] == 100
    assert r["notes"] == []


@pytest.mark.req("FR-ADAPT-003")
def test_a_fit_stopped_on_its_cap_says_how_to_raise_it(blob):
    _, r = convert_from_lensinfo(blob, "eucm", max_nfev=3)
    assert r["hit_max_nfev"] is True and r["max_nfev"] == 3
    assert any("cap of 3 evaluations" in n and "--max-nfev" in n for n in r["notes"])


@pytest.mark.req("FR-ADAPT-003")
def test_cli_prints_the_bound_and_cap_notes(blob, tmp_path, capsys):
    from ds_msp.cli import run

    path = write_lensinfo(tmp_path / "lensinfo.dsl", blob)
    assert run(["convert", "--lensinfo", str(path), "--to", "eucm"]) == 0
    assert "note:" not in capsys.readouterr().out
    assert run(["convert", "--lensinfo", str(path), "--to", "eucm", "--max-nfev", "3"]) == 0
    out = capsys.readouterr().out
    assert "note: The fit stopped at its cap of 3 evaluations" in out and "--max-nfev 6" in out


@pytest.mark.req("NFR-NUM-007")
def test_the_bound_report_is_deterministic(blob, capped):
    a, ra = capped
    b, rb = convert_from_lensinfo(blob, _EUCMAlphaCapped)
    assert np.array_equal(a.params, b.params)
    assert ra["at_bounds"] == rb["at_bounds"] and ra["notes"] == rb["notes"]


class _EUCMNarrow(EUCMModel):
    """EUCM that calls a point more than 45 deg off axis invalid but still returns a finite pixel
    for it: a model whose valid range ends before its formula stops being finite."""

    name = "eucm"
    masks: list = []

    def project(self, P):
        uv, v = super().project(P)
        P = np.asarray(P, float)
        cz = P[..., 2] / np.maximum(np.linalg.norm(P, axis=-1), 1e-12)
        v = np.asarray(v, bool) & (cz > np.cos(np.radians(45)))
        _EUCMNarrow.masks.append(v)
        return uv, v


@pytest.mark.req("FR-ADAPT-003")
def test_an_invalid_projection_is_not_scored_as_a_fitted_pixel(monkeypatch):
    """The fit scores a corner the target calls invalid like one with no finite image (1e3 per
    coordinate), even when the model still returns a finite pixel for it. Before, only
    non-finite pixels were replaced, so an invalid corner pulled the fit toward its pixel."""
    import ds_msp.adapt.lensinfo as L

    calls = []
    real = L.least_squares

    def spy(fun, x0, **kw):
        calls.append((fun, x0))
        return real(fun, x0, **kw)

    monkeypatch.setattr(L, "least_squares", spy)
    convert_from_lensinfo(_blob(n_views=8, seed=1), _EUCMNarrow, max_nfev=3)
    fun, x0 = calls[0]
    _EUCMNarrow.masks.clear()
    r = fun(x0).reshape(-1, 2)
    valid = _EUCMNarrow.masks[-1]                 # the mask of the projection behind ``r``
    assert len(valid) == len(r) and (~valid).sum() > 10 and valid.sum() > 10
    assert np.all(r[~valid] == 1e3)
    assert np.all(np.abs(r[valid]) < 1e3)
