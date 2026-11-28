"""Shared synthetic data for the lensinfo tests: a wide (190 deg) KB lens and board views spread
to the image edge, partial boards keeping only their in-image corners."""

import numpy as np
import pytest

from ds_msp.io.lensinfo import rodrigues
from ds_msp.models.kb import KannalaBrandtModel

W, H = 1280, 960


def _views(truth, xs, ys, n_views=60, seed=0, tmax=np.radians(95)):
    """Board views spread to the edge of a wide lens; partial boards keep only in-image corners."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    Xb = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    ctr = Xb.mean(0)
    XS, VS, poses = [], [], []
    while len(XS) < n_views:
        th = np.arccos(1 - rng.uniform() * (1 - np.cos(tmax)))
        ph = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(0.4, 0.9)
        c = d * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        z = -c / np.linalg.norm(c)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.c_[x, y, z] @ rodrigues(rng.normal(size=3) * np.radians(20))
        t = c - R @ ctr
        uv, v = truth.project(Xb @ R.T + t)
        v = np.asarray(v, bool) & np.all(np.isfinite(uv), 1)
        v &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if v.sum() >= 8:
            r = np.zeros(3)
            # rotation vector of R
            ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
            if ang > 1e-9:
                r = (
                    ang
                    / (2 * np.sin(ang))
                    * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
                )
            XS.append(Xb.copy())
            VS.append(v)
            poses.append((r, t))
    return XS, VS, poses


@pytest.fixture(scope="session")
def wide_kb():
    f = np.hypot(W, H) / 2 / np.radians(95)
    return KannalaBrandtModel(f, f, W / 2 + 3, H / 2 - 2, 0.02, -0.01, 0.003, -0.0005)


@pytest.fixture(scope="session")
def lens_views():
    """``lens_views(truth, xs, ys, n_views, seed)`` -> (X_world_list, visibility_list, poses)."""
    return _views


@pytest.fixture(scope="session")
def lens_size():
    return W, H
