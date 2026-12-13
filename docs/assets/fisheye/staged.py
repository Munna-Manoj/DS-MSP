"""OpenCV-only fisheye calibration and held-out corner evaluation."""

from pathlib import Path

import cv2 as cv
import numpy as np

F = cv.fisheye if hasattr(cv.fisheye, "CALIB_FIX_SKEW") else cv
COMMON = F.CALIB_CHECK_COND | F.CALIB_RECOMPUTE_EXTRINSIC
STOP = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-9)
ORDER = [F.CALIB_FIX_K1, F.CALIB_FIX_K2, F.CALIB_FIX_K3, F.CALIB_FIX_K4]


def read_views(stream, n):
    rows = [np.loadtxt(stream, max_rows=int(stream.readline())) for _ in range(n)]
    return [v[None, :, :3].copy() for v in rows], [v[None, :, 3:].copy() for v in rows]


def load():
    root = Path(__file__).parent
    with (root / "observations.txt").open() as stream:
        w, h, n = map(int, stream.readline().split())
        # Skip all stored intrinsics. They belong only to the comparison replay.
        for _ in range(7):
            next(stream)
        train = read_views(stream, n)
    with (root / "validation.txt").open() as stream:
        test = read_views(stream, int(stream.readline()))
    return (w, h), train, test


def fit(size, train, order=4, initial=None, free_skew=False, extra=0):
    X, U = train
    flags = COMMON | extra
    if not free_skew:
        flags |= F.CALIB_FIX_SKEW
    for flag in ORDER[order:]:
        flags |= flag
    K = D = None
    if initial is not None:
        flags |= F.CALIB_USE_INTRINSIC_GUESS
        K, D = (a.copy() for a in initial)
    rms, K, D, *_ = cv.fisheye.calibrate(X, U, size, K, D, flags=flags, criteria=STOP)
    if not all(np.isfinite(v).all() for v in (rms, K, D)) or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid fisheye calibration")
    return rms, K, D


def predict(K, D, X, u):
    # Each four consecutive points belong to a tag. Keep entire tags together.
    pose = np.arange(len(X)) // 4 % 2 == 0
    alpha = K[0, 1] / K[0, 0]
    q = (u[pose] - K[:2, 2]) / K.diagonal()[:2]
    q[:, 0] -= alpha * q[:, 1]
    rays = cv.fisheye.undistortPoints(q[None], np.eye(3), D)
    if not np.isfinite(rays).all() or np.any(np.all(rays == -1e6, axis=-1)):
        raise ValueError("Failed pose-point inverse")
    ok, r, t = cv.solvePnP(X[pose], rays, np.eye(3), None)
    if not ok:
        raise ValueError("Pose fit failed")

    def project(r, t):
        return cv.fisheye.projectPoints(X[None], r, t, K, D, alpha=alpha)

    # Refine only the board pose, minimizing pixel error on the pose tags.
    for _ in range(15):
        p, J = project(r, t)
        error = (u[pose] - p[0, pose]).reshape(-1, 1)
        ok, delta = cv.solve(J[np.repeat(pose, 2), 8:14], error, flags=cv.DECOMP_SVD)
        if not ok or np.linalg.norm(delta) < 1e-10:
            break
        rr, tt = r + delta[:3], t + delta[3:]
        candidate, _ = project(rr, tt)
        if np.linalg.norm(u[pose] - candidate[0, pose]) >= np.linalg.norm(error):
            break
        r, t = rr, tt
    xyz = X @ cv.Rodrigues(r)[0].T + t.ravel()
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
        raise ValueError("Non-forward board")
    p, _ = project(r, t)
    return np.linalg.norm(u[~pose] - p[0, ~pose], axis=1)


def score(result, test):
    _, K, D = result
    errors = np.concatenate([predict(K, D, x[0], u[0]) for x, u in zip(*test)])
    return len(errors), np.sqrt(np.mean(errors**2)), np.median(errors), np.percentile(errors, 95)


def main():
    size, train, test = load()
    print("OpenCV", cv.__version__, "fit views", len(train[0]), "validation views", len(test[0]))
    print("model / train RMS / fx / skew / test count, RMS, median, p95")
    first = fit(size, train, order=1)
    for name, options in [
        ("one coefficient", dict(order=1)),
        ("two coefficients", dict(order=2, initial=first[1:])),
        ("three coefficients", dict(order=3, initial=first[1:])),
        ("four coefficients", dict(initial=first[1:])),
        ("four plus skew", dict(initial=first[1:], free_skew=True)),
        ("center fixed", dict(extra=F.CALIB_FIX_PRINCIPAL_POINT)),
        ("focal fixed", dict(extra=F.CALIB_FIX_FOCAL_LENGTH)),
        ("direct fit", dict()),
    ]:
        try:
            result = fit(size, train, **options)
            rms, K, D = result
            print(name, rms, K[0, 0], K[0, 1], tuple(map(float, score(result, test))))
        except (cv.error, ValueError) as exc:
            print(name, getattr(exc, "err", str(exc)))


if __name__ == "__main__":
    main()
