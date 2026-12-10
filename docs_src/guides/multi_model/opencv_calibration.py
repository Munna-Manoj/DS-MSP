"""Calibrate generated board observations, then use the native OpenCV result."""
import cv2
import numpy as np

from ds_msp import KannalaBrandtModel, cv


def main():
    # Synthetic observations make this example runnable without camera photos.
    source = KannalaBrandtModel(250., 252., 320., 240., 0.03, -0.004, 0.0003, 0.)
    gx, gy = np.meshgrid(np.arange(6), np.arange(5))
    board = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]) * 0.05
    rng = np.random.default_rng(23)
    objects, images = [], []
    for i in range(12):
        rotation = np.array([0.35 * np.sin(i), 0.4 * np.cos(i), 0.08 * i])
        translation = np.array([-0.12 + 0.15 * np.sin(i), -0.1, 0.45 + 0.03 * i])
        xyz = board @ cv2.Rodrigues(rotation)[0].T + translation
        pixels, valid = source.project(xyz)
        assert valid.all()
        objects.append(board.copy())
        images.append(pixels + rng.normal(0., 0.1, pixels.shape))

    # Only correspondences and image size enter the estimator, not the source lens.
    result = cv.calibrateFisheye(objects, images, (640, 480))
    rms, K, D, rvecs, tvecs = result.as_opencv()
    overlay, _ = cv2.fisheye.projectPoints(
        objects[0][:, None, :], rvecs[0], tvecs[0], K, D)
    print("seed converged:", result.seed.status == "CONVERGED")
    print("fitted views:", len(rvecs))
    print("RMS below 0.3 px:", rms < 0.3)
    print("overlay shape:", overlay.shape)
    return result


if __name__ == "__main__":
    main()
