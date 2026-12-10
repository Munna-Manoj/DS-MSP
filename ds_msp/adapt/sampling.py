"""
Sampling strategies for model conversion.

Pure numpy. Produces the pixel/ray correspondences the converter fits against.
"""

from __future__ import annotations

import numpy as np


def sample_image_grid(width: int, height: int, n_samples: int = 500) -> np.ndarray:
    """Regular grid of pixel centers, aspect-ratio preserving (FCA-style).

    Returns ``(M, 2)`` float64 pixels with ``M ≈ n_samples``.
    """
    nx = max(2, int(round(np.sqrt(n_samples * width / height))))
    ny = max(2, int(round(np.sqrt(n_samples * height / width))))
    cw = width / nx
    ch = height / ny
    xs = (np.arange(nx) + 0.5) * cw
    ys = (np.arange(ny) + 0.5) * ch
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float64)


def incidence_deg(rays: np.ndarray) -> np.ndarray:
    """Angle (deg) between each bearing ray and the optical axis; valid beyond 90 deg."""
    rays = np.asarray(rays, float)
    n = np.linalg.norm(rays, axis=1)
    return np.degrees(np.arccos(np.clip(rays[:, 2] / np.where(n > 0, n, 1.0), -1.0, 1.0)))


def sample_incidence_rings(source, width: int, height: int, theta_max_deg: float,
                           n_samples: int = 5000):
    """Lens-aware sampling: rings uniform in incidence angle (0..theta_max_deg, may exceed 90),
    azimuths proportional to ring circumference. Keeps rays the source projects into the image.

    Returns ``(rays (M,3), pixels (M,2))``.
    """
    tmax = np.radians(float(theta_max_deg))
    nr = max(2, int(np.sqrt(n_samples)))
    ref = np.sin(min(tmax, np.pi / 2))
    rays = [np.array([[0.0, 0.0, 1.0]])]
    for th in np.linspace(0.0, tmax, nr + 1)[1:]:
        na = max(6, int(2 * nr * np.sin(min(th, np.pi / 2)) / max(ref, 1e-9)))
        ph = np.linspace(0.0, 2 * np.pi, na, endpoint=False)
        rays.append(np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.full(na, np.cos(th))])
    rays = np.vstack(rays)
    uv, ok = source.project(rays)
    uv = np.asarray(uv, float)
    k = np.asarray(ok, bool) & np.all(np.isfinite(uv), axis=1)
    k &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return rays[k], uv[k]


def coverage_fov_deg(source, keypoints_list, percentile: float = 99.5) -> float:
    """Summarize observed corner angles as a full-angle field of view in degrees.

    Returns twice the requested percentile of valid corners' incidence angles
    under ``source``. The value may exceed 180 degrees. Using it as
    ``max_fov_deg`` limits the conversion's angular extent, but does not establish
    coverage at every azimuth or prevent extrapolation within that extent.
    """
    rays = []
    for u in keypoints_list:
        r, v = source.unproject(np.asarray(u, float))
        rays.append(np.asarray(r)[np.asarray(v, bool)])
    return float(2.0 * np.percentile(incidence_deg(np.vstack(rays)), percentile))
