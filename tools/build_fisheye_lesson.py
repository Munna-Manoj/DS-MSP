"""Rebuild the OpenCV replay using the 512-pixel TUM-VI AprilGrid sequence."""

import json
import runpy
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from ds_msp.calib import AprilGridTarget, detect_aprilgrid
from ds_msp.calib.camera_seed import fit_camera
from ds_msp.detect.detect import _load_gray_u8
from ds_msp.models import KannalaBrandtModel

OUT = Path(__file__).resolve().parents[1] / "docs/assets/fisheye"


def main(sequence):
    replay = runpy.run_path(str(OUT / "replay.py"))
    curve, solve = replay["curve"], replay["solve"]

    staged = runpy.run_path(str(OUT / "staged.py"))
    files = sorted((sequence / "mav0/cam0/data").glob("*.png"))
    paths = files[::8]
    held = detect_aprilgrid(list(map(str, files[4::8])), family="t36h11", min_tags=6, refine=True)
    hx, hu, _ = AprilGridTarget().build_correspondences(held, min_corners=8)
    if len(hx) != 54 or sum(map(len, hx)) != 7160:
        raise ValueError("Validation set differs from the lesson.")
    with (OUT / "validation.txt").open("w") as f:
        print(len(hx), file=f)
        for x, u in zip(hx, hu):
            print(len(x), file=f)
            np.savetxt(f, np.column_stack((x, u)), fmt="%.17g")
    detected = detect_aprilgrid(list(map(str, paths)), family="t36h11", min_tags=6, refine=True)
    X, U, _ = AprilGridTarget().build_correspondences(detected, min_corners=8)
    if len(X) != len(paths) or len(X) != 55 or sum(map(len, X)) != 7304:
        raise ValueError("Detection set differs from the lesson. Use the frozen replay.")
    size = (512, 512)
    seed = fit_camera(KannalaBrandtModel, X, U, None, *size)
    print(seed["fit"])
    K, D = seed["model"].K, seed["model"].distortion
    with (OUT / "observations.txt").open("w") as f:
        print(*size, len(X), file=f)
        np.savetxt(f, K)
        np.savetxt(f, D)
        for x, u in zip(X, U):
            print(len(x), file=f)
            np.savetxt(f, np.column_stack((x, u)))
    X = [v[None].copy() for v in X]
    U = [v[None].copy() for v in U]
    index = 21
    _, step, dist, *_ = solve(size, X, U, 1, recompute=False)
    first = staged["fit"](size, (X, U), order=1)
    rms, final, coeff, rv, tv = solve(size, X, U, 100, *first[1:])
    free = staged["fit"](size, (X, U), initial=first[1:], free_skew=True)
    initial = np.array([[256.0, 0, 255.5], [0, 256.0, 255.5], [0, 0, 1.0]])
    uv = U[index][0]
    rows = []
    for k, d in [(initial, np.zeros(4)), (step, dist), first[1:], (final, coeff), free[1:], (K, D)]:
        r, theta, peak, bad = curve(k, d.ravel(), uv)
        rows.append(
            dict(
                K=k.tolist(),
                D=d.ravel().tolist(),
                peak=peak,
                theta=theta,
                bad=np.flatnonzero(bad).tolist(),
                radius=r.tolist(),
            )
        )
    pose = np.column_stack([cv.Rodrigues(rv[index])[0], tv[index]])
    details = dict(
        stamp=paths[index].stem,
        rms=rms,
        uv=uv.tolist(),
        points=X[index][0].tolist(),
        pose=pose.tolist(),
        models=rows,
    )
    (OUT / "view.json").write_text(json.dumps(details, allow_nan=False) + "\n")
    if not cv.imwrite(str(OUT / "view.png"), _load_gray_u8(str(paths[index]))):
        raise OSError("Could not save the view")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
