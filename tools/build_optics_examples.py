"""Rebuild the two photographic lessons from test_config.json (NFR-DOCS-001)."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ds_msp.models.ds_math import ds_project, ds_unproject

ROOT = Path(__file__).resolve().parents[1]


def build_examples():
    """Estimate each board pose with fixed intrinsics and pixel residuals."""
    data = json.loads((ROOT / "test_config.json").read_text())
    lens = data["intrinsics"]
    params = [lens[k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")]
    board = data["checkerboard"]
    xy = np.indices((board["cols"], board["rows"])).T.reshape(-1, 2)
    points = np.column_stack((xy, np.zeros(len(xy)))) * board["square_size"]
    examples = []
    for photo in data["test_images"]:
        observed = np.array(photo["keypoints_2d"])
        rays, valid = ds_unproject(observed, *params)
        if not valid.all() or not (rays[:, 2] > 0).all():
            raise ValueError("Pose initialization requires forward rays")
        ok, rotation, translation = cv2.solvePnP(
            points, rays[:, :2] / rays[:, 2:], np.eye(3), None
        )
        if not ok:
            raise ValueError("Board pose initialization failed")

        def transform(pose):
            return Rotation.from_rotvec(pose[:3]).apply(points) + pose[3:]

        def residual(pose, pixels=observed):
            u, v, _ = ds_project(transform(pose), *params)
            return (np.column_stack((u, v)) - pixels).ravel()

        seed = np.r_[rotation.ravel(), translation.ravel()]
        fit = least_squares(residual, seed)
        fitted = transform(fit.x)
        if not fit.success or not (fitted[:, 2] > 0).all():
            raise ValueError("Board pose fit failed")
        errors = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
        print(photo["file"], "median / max px", np.median(errors), errors.max())
        examples.append(dict(
            photo, pnp=dict(rotation=Rotation.from_rotvec(seed[:3]).as_matrix().tolist(),
                            translation=seed[3:].tolist()),
            rays=rays.tolist(), points=fitted.tolist(),
            rotation=Rotation.from_rotvec(fit.x[:3]).as_matrix().tolist(),
            translation=fit.x[3:].tolist(),
            predicted=(observed + residual(fit.x).reshape(-1, 2)).tolist(),
        ))
    return {"lens": lens, "board": board, "photos": examples}


if __name__ == "__main__":
    path = ROOT / "docs/assets/optics.json"
    path.write_text(json.dumps(build_examples(), indent=2) + "\n")
