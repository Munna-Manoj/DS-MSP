import numpy as np

from ds_msp.models import DoubleSphereModel


def main() -> None:
    camera = DoubleSphereModel(fx=300, fy=300, cx=320, cy=240, xi=0.3, alpha=0.6)
    points = np.array([[0., 0., 2.], [1., 0., 2.], [1., 0., -10.]])

    pixels, valid = camera.project(points)
    usable_pixels = pixels[valid]
    rays, ray_valid = camera.unproject(usable_pixels)
    usable_rays = rays[ray_valid]

    print("projection mask:", valid.tolist())
    print("usable pixels:", usable_pixels.shape)
    print("unprojection mask:", ray_valid.tolist())
    print("ray lengths:", np.round(np.linalg.norm(usable_rays, axis=1), 6).tolist())


if __name__ == "__main__":
    main()
