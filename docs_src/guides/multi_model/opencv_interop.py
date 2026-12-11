"""Exchange camera parameters, projected points and image maps with OpenCV."""
import cv2
import numpy as np

from ds_msp import cv


def main() -> None:
    K = np.array([[80., 0., 48.], [0., 82., 32.], [0., 0., 1.]])
    D = np.array([0.01, -0.002, 0.0003, -0.00002])
    camera = cv.fromOpenCV(K, D, family="fisheye")
    points = np.array([[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.]])
    rvec, tvec = np.array([0.1, -0.2, 0.]), np.array([0., 0., 1.])

    # The same call accepts DS, UCM, EUCM, KB, RadTan or a custom camera object.
    pixels, _ = cv.projectPoints(points, rvec, tvec, model=camera)
    native = cv.toOpenCV(camera)  # K, D and the distortion family travel together.
    native_pixels, _ = cv2.fisheye.projectPoints(
        points[:, None, :], rvec, tvec, native.K, native.D)
    print("projection agreement:", np.allclose(pixels, native_pixels))

    # DS-MSP builds maps; OpenCV consumes them. No lens conversion is needed.
    map_x, map_y = cv.initUndistortRectifyMap(
        model=camera, P=K, size=(96, 64), m1type=cv2.CV_32FC1)
    y, x = np.indices((64, 96))
    image = (((x // 8 + y // 8) % 2) * 255).astype(np.uint8)
    corrected = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    print("corrected image:", corrected.shape)
    print("native family:", native.family)


if __name__ == "__main__":
    main()
