"""Build TUM-VI stereo landmarks for NFR-DOCS-001."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from ds_msp.models import KannalaBrandtModel
from tools.build_stereo_lesson import OUT, STAMP

def track(a, b, points):
    opts = dict(winSize=(31, 31), maxLevel=4)
    target, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **opts)
    back, good, _ = cv2.calcOpticalFlowPyrLK(b, a, target, None, **opts)
    keep = (ok & good).ravel().astype(bool) & (np.linalg.norm(back-points, axis=1) < .5)
    return target, keep & ((target >= 0) & (target < 512)).all(axis=1)


def build(sequence, out=OUT):
    chain = yaml.safe_load((sequence / "dso/camchain.yaml").read_text())
    cams = [KannalaBrandtModel(*c["intrinsics"], *c["distortion_coeffs"])
            for c in (chain["cam0"], chain["cam1"])]
    transform = np.array(chain["cam1"]["T_cn_cnm1"])
    R, t = transform[:3, :3], transform[:3, 3]
    center = -R.T @ t
    left, right = [
        cv2.imread(str(sequence / "mav0" / name / "data" / (STAMP+".png")), 0)
        for name in ("cam0", "cam1")
    ]
    a = cv2.goodFeaturesToTrack(left, 3500, .002, 3, blockSize=5).reshape(-1, 2)
    # Add textured samples for the point cloud.
    feature_count = len(a)
    y, x = np.mgrid[8:504:4, 8:504:4]
    contrast = cv2.dilate(left, np.ones((5, 5), np.uint8)) - cv2.erode(left, np.ones((5, 5), np.uint8))
    grid = np.column_stack((x.ravel(), y.ravel()))
    grid = grid[contrast[grid[:, 1], grid[:, 0]] > 12]
    a = np.vstack((a, grid)).astype(np.float32)
    b, ok = track(left, right, a)
    left_ray, valid = cams[0].unproject(a)
    r, good = cams[1].unproject(b)
    r = r @ R
    # Closest points along two unit bearings in the left frame.
    cos = np.sum(left_ray*r, axis=1)
    s = (left_ray @ center - cos*(r @ center)) / np.maximum(1-cos*cos, 1e-12)
    q = s*cos - r @ center
    xyz = (s[:, None]*left_ray + center + q[:, None]*r)/2
    keep = ok & valid & good & (s > .4) & (s < 8) & (q > 0)
    for cam, pts, pixels in [(cams[0], xyz, a), (cams[1], xyz@R.T+t, b)]:
        uv, mask = cam.project(pts)
        keep &= mask & (np.linalg.norm(uv-pixels, axis=1) < .6)
    dense = keep & (np.arange(len(a)) >= feature_count)
    colors = left[a[dense, 1].astype(int), a[dense, 0].astype(int)]
    cloud = np.column_stack([xyz[dense], colors]).astype("<f4")
    cloud.tofile(out / "room.bin")
    keep[feature_count:] = False
    rows = np.column_stack([a, b, xyz]).astype(float)
    result = dict(dense=len(cloud), stamp=STAMP, cameras=[cam.params.tolist() for cam in cams],
                  rotation=R.tolist(), center=center.tolist(), points=rows[keep].round(7).tolist())
    print(len(result["points"]))
    (out / "tracks.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
