import numpy as np

from ds_msp.models import KannalaBrandtModel
from ds_msp.vo import ate_rmse, estimate_trajectory


def main() -> None:
    camera = KannalaBrandtModel(fx=200, fy=200, cx=320, cy=240)
    rng = np.random.default_rng(7)
    points = rng.uniform([-2, -1, 4], [2, 1, 8], size=(80, 3))
    centers = np.array([[0., 0., 0.], [0.2, 0., 0.], [0.4, 0., 0.], [0.6, 0., 0.]])
    frames = []
    for center in centers:
        pixels, valid = camera.project(points - center)
        frames.append({int(i): pixels[i] for i in np.flatnonzero(valid)})

    trajectory = estimate_trajectory(camera, frames, seed=0)
    error = ate_rmse(trajectory.centers, centers, align=True)
    print("camera poses:", trajectory.poses.shape)
    print("aligned ATE below 1e-6:", bool(error < 1e-6))


if __name__ == "__main__":
    main()
