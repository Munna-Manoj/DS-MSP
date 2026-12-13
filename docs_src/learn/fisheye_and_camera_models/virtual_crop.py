"""Render a square from a calibrated 2D box and check a fitted point (NFR-DOCS-002)."""
import json
from pathlib import Path

import cv2
import numpy as np

from ds_msp.models import DoubleSphereModel

ROOT = Path(__file__).resolve().parents[3]


def crop_camera(camera, box, margin=.15, policy="angular"):
    """Return K and the rotation from source to virtual coordinates."""
    left, top, right, bottom = box
    if not (left < right and top < bottom and 0 <= margin < 1):
        raise ValueError("Check box and margin")
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    opposite = np.roll(corners, -1, axis=0)
    if policy == "edges":
        samples = np.linspace(corners, opposite, 64, endpoint=False).reshape(-1, 2)
    else:
        samples = (corners + opposite) / 2
    pixels = np.vstack([corners.mean(axis=0), samples])
    rays, valid = camera.unproject(pixels)
    if not valid.all():
        raise ValueError("Box extends outside the calibrated domain")
    forward = rays[0]
    right_axis = np.cross([0, 1, 0], forward)
    if np.linalg.norm(right_axis) < 1e-8:
        raise ValueError("Choose a different roll reference")
    right_axis /= np.linalg.norm(right_axis)
    rotation = np.stack([right_axis, np.cross(forward, right_axis), forward])
    local = rays[1:] @ rotation.T
    if np.any(local[:, 2] <= 0):
        raise ValueError("The box crosses the virtual horizon")
    if policy == "angular":
        theta = np.arccos(np.clip(local[:, 2], -1, 1)).max()
        focal = 256 / (1.2 * np.tan(min(theta / 1.1, np.deg2rad(75))))
    elif policy == "span":
        xy = local[:, :2] / local[:, 2:]
        focal = 512 / np.linalg.norm(xy[:2] - xy[2:], axis=1).max()
    elif policy == "edges":
        extent = np.max(np.abs(local[:, :2] / local[:, 2:]))
        focal = 255.5 * (1 - margin) / extent
    else:
        raise ValueError("Unknown crop framing")
    return np.array([[focal, 0, 255.5], [0, focal, 255.5], [0, 0, 1]]), rotation


def render(image, camera, K, rotation):
    """Inverse-map a 512-square image. Alpha records full bilinear support."""
    v, u = np.indices((512, 512))
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3)
    directions = pixels @ np.linalg.inv(K).T @ rotation
    uv, valid = camera.project(directions)
    valid &= ((uv >= 0) & (uv < np.array(image.shape[1::-1]) - 1)).all(axis=1)
    uv[~valid] = -1
    mapping = uv.reshape(512, 512, 2).astype(np.float32)
    color = cv2.remap(image, mapping, None, cv2.INTER_LINEAR)
    return np.dstack([color, valid.reshape(512, 512).astype(np.uint8)*255])


def main():
    data = json.loads((ROOT / "docs/assets/optics.json").read_text())
    camera = DoubleSphereModel(**{k: data["lens"][k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")})
    photo = data["photos"][0]
    pixels = np.array(photo["keypoints_2d"])
    box = [*pixels.min(axis=0), *pixels.max(axis=0)]
    K, rotation = crop_camera(camera, box)
    image = cv2.imread(str(ROOT / photo["file"]))
    crop = render(image, camera, K, rotation)
    if not cv2.imwrite("board-crop.png", crop):
        raise OSError("Cannot save crop")

    # Use the fitted corner only now, as a stand-in for a metric prediction.
    point = np.array(photo["points"][0])
    virtual = rotation @ point
    pixel = K @ virtual / virtual[2]
    direction = np.linalg.solve(K, pixel)
    returned = rotation.T @ (virtual[2] * direction)
    wrong = returned / np.linalg.norm(direction)
    print(f"Focal length {K[0, 0]:.2f} px")
    print(f"Fitted pixel {pixel[0]:.2f}, {pixel[1]:.2f}")
    print(f"Depth as range error {1000*np.linalg.norm(wrong-point):.2f} mm")
    np.testing.assert_allclose(returned, point, atol=1e-12, rtol=0)


if __name__ == "__main__":
    main()
