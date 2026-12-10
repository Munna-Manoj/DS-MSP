from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ds_msp.io.colmap import export_colmap, read_colmap
from ds_msp.io.nerfstudio import export_nerfstudio, read_nerfstudio
from ds_msp.models import KannalaBrandtModel


def main() -> None:
    camera = KannalaBrandtModel(fx=200, fy=200, cx=320, cy=240)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)  # world-to-camera
    poses[1, 0, 3] = -0.2  # second camera center is +0.2 along world X
    names = ["images/000.png", "images/001.png"]

    with TemporaryDirectory() as directory:
        colmap_dir = str(Path(directory) / "sparse")
        nerf_file = str(Path(directory) / "transforms.json")
        export_colmap(colmap_dir, camera, 640, 480, poses, names)
        export_nerfstudio(nerf_file, camera, 640, 480, poses, names)
        colmap = read_colmap(colmap_dir)
        nerf = read_nerfstudio(nerf_file)
        print("COLMAP camera:", colmap["cameras"][0].model)
        print("images:", len(colmap["image_names"]))
        print("COLMAP poses match:", bool(np.allclose(colmap["poses"], poses)))
        print("nerfstudio poses match:", bool(np.allclose(nerf["poses"], poses)))


if __name__ == "__main__":
    main()
