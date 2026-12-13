"""Reproduce the TUM-VI fisheye initialization lesson. Run beside observations.txt."""

from pathlib import Path

import cv2 as cv
import numpy as np

F = cv.fisheye if hasattr(cv.fisheye, "CALIB_FIX_SKEW") else cv
CHECK = F.CALIB_CHECK_COND | F.CALIB_FIX_SKEW
REPOSE = F.CALIB_RECOMPUTE_EXTRINSIC
GUESS = F.CALIB_USE_INTRINSIC_GUESS


def read():
    with Path(__file__).with_name("observations.txt").open() as source:
        w, h, n = map(int, source.readline().split())
        K = np.loadtxt(source, max_rows=3)
        D = np.loadtxt(source, max_rows=4)
        views = [np.loadtxt(source, max_rows=int(source.readline())) for _ in range(n)]
    X = [v[None, :, :3].copy() for v in views]
    U = [v[None, :, 3:].copy() for v in views]
    return (w, h), K, D, X, U


def solve(size, X, U, count, K=None, D=None, recompute=True):
    flags = CHECK | (REPOSE if recompute else 0)
    if K is not None:
        flags |= GUESS
        K, D = K.copy(), D.copy()
    return cv.fisheye.calibrate(
        X,
        U,
        size,
        K,
        D,
        flags=flags,
        criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, count, 1e-9),
    )


def curve(K, D, pixels):
    q = (pixels - K[:2, 2]) / K.diagonal()[:2]
    q[:, 0] -= q[:, 1] * K[0, 1] / K[0, 0]
    radius = np.linalg.norm(q, axis=1)
    poly = np.polynomial.Polynomial([0, 1, 0, D[0], 0, D[1], 0, D[2], 0, D[3]])
    roots = [x.real for x in poly.deriv().roots() if abs(x.imag) < 1e-8 and 0 < x.real < np.pi / 2]
    stop = min(roots + [np.pi / 2])
    inv = cv.fisheye.undistortPoints(q[None], np.eye(3), D)[0]
    return radius, stop, poly(stop), np.all(inv == -1e6, axis=1)


def main():
    size, K, D, X, U = read()
    print(cv.__version__, len(X), "views", sum(v.shape[1] for v in U), "corners")
    default = np.array([[256.0, 0, 255.5], [0, 256.0, 255.5], [0, 0, 1.0]])
    focal = default.copy()
    focal[0, 0] = focal[1, 1] = 240
    for name, k, d in [
        ("240 px", focal, np.zeros(4)),
        ("default", None, None),
        ("matrix only", K, np.zeros(4)),
        ("distortion only", default, D),
        ("both", K, D),
    ]:
        for count in (0, 1, 100):
            try:
                rms, lens, *_ = solve(size, X, U, count, k, d)
                print(name, count, "RMS", rms, "fx", lens[0, 0])
            except cv.error as exc:
                print(name, count, exc.func, exc.err)
    # Stop immediately after the first intrinsic update to inspect its parameters.
    _, k, d, *_ = solve(size, X, U, 1, recompute=False)
    radius, stop, limit, bad = curve(k, d.ravel(), U[21][0])
    print("peak degrees", np.degrees(stop), "peak radius", limit, "largest", radius.max())
    print("failed inverse pixels", U[21][0, bad])
    for label, keep in [
        ("all", np.arange(len(radius))),
        ("drop 27", np.delete(np.arange(len(radius)), 27)),
        ("drop 43", np.delete(np.arange(len(radius)), 43)),
        ("valid only", np.flatnonzero(~bad)),
        ("drop last two", np.arange(len(radius) - 2)),
    ]:
        try:
            result = solve(size, [X[21][:, keep].copy()], [U[21][:, keep].copy()], 0, k, d)
            print(label, "single-view pose RMS", result[0])
        except cv.error as exc:
            print(label, exc.err)

    # Removing the failed inverses also changes the next full lens estimate.
    ids = np.flatnonzero(~bad)
    X[21], U[21] = X[21][:, ids].copy(), U[21][:, ids].copy()
    _, k, d, *_ = solve(size, X, U, 1, recompute=False)
    *_, failed = curve(k, d.ravel(), U[21][0])
    print("new failures in original numbering", ids[failed])
    try:
        print("full restart RMS", solve(size, X, U, 100)[0])
    except cv.error as exc:
        print("full restart", exc.err)


if __name__ == "__main__":
    main()
