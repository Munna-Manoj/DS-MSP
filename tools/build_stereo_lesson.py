"""Reproduce the TUM-VI room1 stereo inspector (NFR-DOCS-001).

Run python -m tools.build_stereo_lesson datasets/tumvi/dataset-room1_512_16
after downloading TUM-VI. Attribution and preprocessing are in docs/learn/stereo_depth.md.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from ds_msp.models import KannalaBrandtModel, RadTanModel
from ds_msp.stereo import inverse_depth_samples, sphere_sweep

STAMP = "1520530338150863679"
OUT = Path(__file__).resolve().parents[1] / "docs/assets/stereo"


def build(sequence, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    chain = yaml.safe_load((sequence / "dso/camchain.yaml").read_text())
    cameras, images = [], []
    for name in ("cam0", "cam1"):
        row = chain[name]
        cameras.append(KannalaBrandtModel(*row["intrinsics"], *row["distortion_coeffs"]))
        path = sequence / "mav0" / name / "data" / (STAMP + ".png")
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if frame is None or frame.shape != (512, 512):
            raise ValueError(path)
        images.append(frame)
        cv2.imwrite(str(out / (name + ".png")), frame)
    transform = np.array(chain["cam1"]["T_cn_cnm1"])
    rotation, translation = transform[:3, :3], transform[:3, 3]
    ranges = inverse_depth_samples(0.4, 8, 48)
    uv = np.stack(np.meshgrid(np.arange(512.), np.arange(512.)), axis=-1)
    rays, visible = cameras[0].unproject(uv)
    result = dict(timestamp=STAMP, ranges=ranges.tolist(), transform=transform.tolist(), views=[])
    for name, focal in (("cam1", None), ("pinhole", 190), ("crop", 380)):
        model, frame = cameras[1], images[1]
        if focal:
            model = RadTanModel(focal, focal, 255.5, 255.5)
            directions, _ = model.unproject(uv)
            source, ok = cameras[1].project(directions)
            if not (ok.all() and source.min() >= 0 and source.max() <= 511):
                raise ValueError("The virtual view needs a source validity mask")
            frame = cv2.remap(images[1], source.astype(np.float32), None, cv2.INTER_LINEAR)
            cv2.imwrite(str(out / (name + ".png")), frame)
        depth, cost, valid = sphere_sweep(
            cameras[0], images[0], [(model, frame, rotation, translation)], ranges)
        valid &= visible
        indices = np.argmin(cost, axis=2)
        colors = cv2.applyColorMap(np.uint8(indices * 255 / (len(ranges)-1)), cv2.COLORMAP_TURBO)
        colors[~valid] = 0
        cv2.imwrite(str(out / (name + "-range.png")), colors)
        samples = []
        for x, y in [(256, 256), (315, 215), (103, 237), (37, 264)]:
            xyz = ranges[:, None] * rays[y, x]
            projected, _ = model.project(xyz @ rotation.T + translation)
            samples.append(dict(pixel=[x, y], locations=projected.round(3).tolist(),
                                costs=[round(float(c), 4) if c < 1e9 else None
                                       for c in cost[y, x]]))
        print(name, valid.sum(), depth[256, 256])
        result["views"].append(dict(name=name, focal=focal, count=int(valid.sum()), samples=samples))
    (out / "sweep.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
