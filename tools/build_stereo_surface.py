"""Build the dense native TUM-VI room surface for NFR-DOCS-001."""
import json
from pathlib import Path

import cv2
import numpy as np

from ds_msp.models import KannalaBrandtModel
from ds_msp.stereo import inverse_depth_samples

BASE = Path(__file__).resolve().parents[1] / "docs/assets/stereo"


def aggregate(cost, image):
    """Four scanline paths with a lower discontinuity penalty at image edges."""
    summed = np.zeros_like(cost)
    for axis in (0, 1):
        for step in (1, -1):
            previous = last = None
            paths = (np.swapaxes(x, 0, axis)[::step] for x in (cost, image, summed))
            for row, intensity, total in zip(*paths, strict=True):
                if previous is None:
                    current = row.copy()
                else:
                    penalty = 6 + 24 / (1 + np.abs(intensity-last) / 8)
                    best = previous.min(axis=1, keepdims=True)
                    current = np.minimum(previous-best, penalty[:, None])
                    current[:, 1:] = np.minimum(current[:, 1:], previous[:, :-1]-best+2)
                    current[:, :-1] = np.minimum(current[:, :-1], previous[:, 1:]-best+2)
                    current += row
                total += current
                previous, last = current, intensity
    return summed


def build():
    data = json.loads((BASE / "tracks.json").read_text())
    left, right = [KannalaBrandtModel(*params) for params in data["cameras"]]
    a, b = [cv2.imread(str(BASE / name), 0).astype(np.float32)
            for name in ("cam0.png", "cam1.png")]
    uv = np.stack(np.meshgrid(np.arange(512.), np.arange(512.)), axis=-1)
    rays, valid = left.unproject(uv)
    ranges = inverse_depth_samples(.4, 8, 96)
    cost = np.empty((*a.shape, len(ranges)), np.float32)
    for i, distance in enumerate(ranges):
        xyz = (distance*rays-data["center"]) @ np.asarray(data["rotation"]).T
        coords, ok = right.project(xyz)
        match = cv2.remap(b, coords.astype(np.float32), None, cv2.INTER_LINEAR)
        supported = ok & valid & ((coords >= 0) & (coords <= 511)).all(axis=-1)
        diff = np.minimum(np.abs(a-match), 24)
        window = cv2.blur(np.where(supported, diff, 24), (7, 7))
        cost[..., i] = np.where(supported, window, 500)
    scores = aggregate(cost, a)
    # Preserve the actual per-track score curves for the lesson playback.
    x, y = np.asarray(data["points"])[:, :2].astype(int).T
    curves = np.where(cost[y, x] < 500, scores[y, x], np.inf)
    curves.astype("<f4").tofile(BASE / "track-scores.bin")
    winner = scores.argmin(axis=-1)
    chosen = np.take_along_axis(cost, winner[..., None], axis=-1)[..., 0]
    # Keep only interior minima, avoiding estimates pinned to the sweep limits.
    keep = (chosen < 9) & (winner > 0) & (winner < len(ranges)-1)
    # Parabolic minimum in inverse range. Do not extrapolate past adjacent bins.
    indices = np.clip(winner[..., None]+[-1, 0, 1], 0, len(ranges)-1)
    lo, mid, hi = np.moveaxis(np.take_along_axis(scores, indices, axis=-1), -1, 0)
    offset = .5*(lo-hi)/np.maximum(lo+hi-2*mid, 1e-6)
    offset[(lo > 1000) | (hi > 1000)] = 0
    inverse = 1/ranges[winner] + np.clip(offset, -.5, .5)*(1/ranges[1]-1/ranges[0])
    # Suppress isolated speckle while preserving the original rejection mask.
    inverse = cv2.medianBlur(np.where(keep, inverse, 0).astype(np.float32), 5)
    millimetres = np.where(keep & (inverse > 0), 1000/np.maximum(inverse, .125), 0)
    np.rint(millimetres).astype("<u2").tofile(BASE / "range-mm.bin")
    keep = millimetres > 0
    print("valid", keep.sum(), "range percentiles", np.percentile(millimetres[keep], [5,50,95]))


if __name__ == "__main__":
    build()
