"""Load one calibrated camera from the results folder and project two points."""
import sys

import numpy as np

import ds_msp.rig as rig


def main(results: str) -> None:
    cam = rig.load_camera(f"{results}/calibrated_cameras_data.yml", 1)  # camera index, from 0
    print(cam)
    points = np.array([[0.0, 0.0, 2.0], [0.3, -0.2, 1.5]])  # (2, 3) camera frame, same unit as square_size
    uv, valid = cam.project(points)  # uv: (2, 2) pixels
    for p, (u, v), ok in zip(points, uv, valid):
        print(f"{p.tolist()} -> ({u:.2f}, {v:.2f}) px  valid={ok}")


if __name__ == "__main__":
    main(sys.argv[1])
