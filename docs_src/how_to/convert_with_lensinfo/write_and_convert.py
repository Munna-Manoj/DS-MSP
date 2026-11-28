"""Write a calibration's lensinfo export, then derive another camera model from it alone.

Runs offline: a synthetic 190-degree fisheye is "calibrated" from board views, exactly as
ds-msp-calibrate would after detecting the board in real images.
"""

import numpy as np

from ds_msp.adapt import convert_from_lensinfo
from ds_msp.calib.bundle import calibrate
from ds_msp.io import build_lensinfo, decode_lensinfo
from ds_msp.io.lensinfo import rodrigues
from ds_msp.models.kb import KannalaBrandtModel

W, H = 1280, 960


def board_views(lens, n_views=40, seed=0):
    """6x8 board views spread to the edge of the lens; partial boards keep in-image corners."""
    rng = np.random.default_rng(seed)
    g = np.mgrid[0:6, 0:8].reshape(2, -1).T * 0.06
    board = np.c_[g, np.zeros(len(g))]
    X, U, V = [], [], []
    while len(X) < n_views:
        th = np.arccos(1 - rng.uniform() * (1 - np.cos(np.radians(92))))
        ph = rng.uniform(0, 2 * np.pi)
        c = rng.uniform(0.35, 0.9) * np.array(
            [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
        )
        z = -c / np.linalg.norm(c)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        R = np.c_[x, np.cross(z, x), z] @ rodrigues(rng.normal(size=3) * np.radians(20))
        uv, ok = lens.project((board - board.mean(0)) @ R.T + c)
        ok = (
            np.asarray(ok, bool)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < W)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < H)
        )
        if ok.sum() >= 10:
            X.append(board)
            U.append(np.where(ok[:, None], uv + rng.normal(0, 0.3, uv.shape), 0))
            V.append(ok)
    return X, U, V


def main():
    f = np.hypot(W, H) / 2 / np.radians(95)
    lens = KannalaBrandtModel(f, f, W / 2 + 3, H / 2 - 2, 0.02, -0.01, 0.003, -0.0005)
    X, U, V = board_views(lens)

    # 1. At calibration time: calibrate (here KB) and write the export.
    cal = calibrate(KannalaBrandtModel(1.05 * f, 1.05 * f, W / 2, H / 2), X, U, V)
    blob = build_lensinfo(cal["model"], X, V, cal["poses"], W, H)
    info = decode_lensinfo(blob)
    print(f"lensinfo: {len(blob)} bytes, {len(info.poses)} views, source={info.model}")

    # 2. Any time later, without the images: derive another model.
    eucm, report = convert_from_lensinfo(blob, "eucm")
    print(f"target={eucm.name} views_used={report['n_views']}")
    print(f"fit_rms_px={report['fit_rms_px']:.2f}")


if __name__ == "__main__":
    main()
