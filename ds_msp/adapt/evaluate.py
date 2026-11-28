"""
Conversion quality evaluation (pure numpy + the CameraModel contract).

Reprojection Error (RE) = || project_target(unproject_source(u)) - u ||, plus
FOV coverage so lossy conversions (e.g. fisheye -> pinhole) are visible, never
silent.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .sampling import incidence_deg, sample_image_grid


def reprojection_report(source, target, width: int, height: int,
                        n_samples: int = 2000,
                        max_fov_deg: Optional[float] = None,
                        gt_params: Optional[np.ndarray] = None,
                        domain: str = "forward", region: str = "image") -> dict:
    """Measure how well ``target`` reproduces ``source`` over the image.

    Returns a dict with rms/max/median pixel error, sample counts, FOV coverage,
    and (if ``gt_params`` given) parameter error. ``max_fov_deg`` restricts the
    evaluated region to match a narrower target (e.g. pinhole/RadTan), so the
    report reflects the region the target is meant to cover rather than being
    dominated by unrepresentable peripheral rays. ``domain="lens"`` also evaluates rays beyond
    90 deg incidence (the default ``"forward"`` drops them, as Fisheye-Calib-Adapter does), and
    ``n_dropped_beyond_90deg`` reports how many valid source rays the forward domain skipped.
    """
    pixels = sample_image_grid(width, height, n_samples)
    rays, valid = source.unproject(pixels)
    valid = np.asarray(valid, bool) & np.all(np.isfinite(rays), axis=1)
    behind = valid & ~(rays[:, 2] > 1e-6)
    keep = valid.copy() if domain == "lens" else valid & (rays[:, 2] > 1e-6)
    if max_fov_deg is not None:
        keep &= incidence_deg(rays) <= (max_fov_deg / 2.0)
    if region == "disk":   # same fit region as convert(region="disk")
        cx, cy = float(source.K[0, 2]), float(source.K[1, 2])
        keep &= np.hypot(pixels[:, 0] - cx, pixels[:, 1] - cy) <= max(width, height) / 2.0
    pixels_k, rays_k = pixels[keep], rays[keep]

    uv, vt = target.project(rays_k)
    ok = vt
    err = np.linalg.norm(uv[ok] - pixels_k[ok], axis=1)

    ang = incidence_deg(rays_k)
    report = {
        "rms_px": float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan"),
        "max_px": float(err.max()) if err.size else float("nan"),
        "median_px": float(np.median(err)) if err.size else float("nan"),
        "n_sampled": int(len(pixels)),
        "n_forward": int(keep.sum()),
        "n_target_valid": int(ok.sum()),
        "fov_covered_deg": float(2.0 * ang.max()) if ang.size else float("nan"),
        "n_dropped_beyond_90deg": int(behind.sum()) if domain == "forward" else 0,
    }
    if gt_params is not None:
        report["param_error"] = float(np.linalg.norm(np.asarray(gt_params) - target.params))
    return report
