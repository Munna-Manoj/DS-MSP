import numpy as np

from ds_msp.models import DoubleSphereModel
from ds_msp.stereo import inverse_depth_samples, sphere_sweep, sweep_to_points


def main() -> None:
    camera = DoubleSphereModel(130, 130, 60, 60, xi=0.3, alpha=0.55)
    u, v = np.meshgrid(np.arange(120.), np.arange(120.))
    rays, ray_valid = camera.unproject(np.stack([u, v], axis=-1))
    true_range = 5.0 / rays[..., 2]  # intersect the plane Z=5

    def render(center):
        points = center + true_range[..., None] * rays
        texture = 128 + 110 * np.sin(1.5 * points[..., 0]) * np.cos(1.7 * points[..., 1])
        return texture.astype(np.float32)

    reference = render(np.zeros(3))
    source = render(np.array([-0.6, 0., 0.]))
    depths = inverse_depth_samples(near=4.0, far=17.5, n=64)
    depth, cost, valid = sphere_sweep(
        camera, reference, [(camera, source, np.eye(3), np.array([0.6, 0., 0.]))], depths
    )  # source transform: X_source = R @ X_reference + t
    keep = valid & ray_valid
    cloud = sweep_to_points(camera, depth, keep)
    window = np.s_[35:85, 35:85]
    error = np.abs(depth[window] - true_range[window]) / true_range[window]
    print("cost volume:", cost.shape)
    print("point cloud has XYZ columns:", cloud.shape[1] == 3)
    print("central median range error below 5%:", bool(np.median(error[keep[window]]) < 0.05))


if __name__ == "__main__":
    main()
