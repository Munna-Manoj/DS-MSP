import numpy as np

from ds_msp.models import KannalaBrandtModel


def main() -> None:
    # An ideal equidistant fisheye for this example, not a measured calibration.
    camera = KannalaBrandtModel(fx=200, fy=200, cx=320, cy=240)
    pixels = np.array([[320., 240.], [420., 240.], [320., 340.]])

    rays, ray_valid = camera.unproject(pixels)
    recovered, pixel_valid = camera.project(rays)
    valid = ray_valid & pixel_valid
    errors = np.linalg.norm(recovered[valid] - pixels[valid], axis=1)

    print("valid pixels:", valid.tolist())
    print("unit rays:", np.round(rays[valid], 3).tolist())
    print("round-trip below 1e-9 px:", bool(errors.size and errors.max() < 1e-9))


if __name__ == "__main__":
    main()
