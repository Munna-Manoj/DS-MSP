import numpy as np

from ds_msp.models import DoubleSphereModel


def main() -> None:
    camera = DoubleSphereModel(fx=300, fy=300, cx=320, cy=240, xi=0.3, alpha=0.6)
    points = np.array([[0., 0., 2.], [1., 0., 2.], [0., 1., 2.]])  # metres

    pixels, valid = camera.project(points)
    rays, ray_valid = camera.unproject(pixels[valid])
    directions = points[valid] / np.linalg.norm(points[valid], axis=1, keepdims=True)

    print("valid:", valid.tolist())
    print("pixels:", np.round(pixels, 2).tolist())
    print("unit rays:", np.round(rays, 3).tolist())
    print("directions match:", bool(ray_valid.all() and np.allclose(rays, directions)))


if __name__ == "__main__":
    main()
