import numpy as np

from ds_msp.models import DoubleSphereModel


def main() -> None:
    # Frame 01, corners 1, 6 and 30 from test_config.json.
    camera = DoubleSphereModel(
        fx=711.5744706559915, fy=711.2367154139102,
        cx=949.1837602591455, cy=518.8057004536004,
        xi=0.18321185451070932, alpha=0.8086089938575695,
    )
    pixels = np.array([[593.61, 361.01], [1029.46, 332.90], [1025.42, 764.86]])

    rays, ray_valid = camera.unproject(pixels)
    recovered, pixel_valid = camera.project(rays)
    valid = ray_valid & pixel_valid
    errors = np.linalg.norm(recovered[valid] - pixels[valid], axis=1)

    print("valid pixels:", valid.tolist())
    print("unit rays:", np.round(rays[valid], 4).tolist())
    print("round-trip below 1e-9 px:", bool(errors.size and errors.max() < 1e-9))


if __name__ == "__main__":
    main()
