---
description: "Check supported dependencies, coordinate conventions, and known version-specific behavior before running DS-MSP."
---

<span id="dependency-compatibility-known-issues"></span>

# Supported dependencies and known issues

Use this page when installing DS-MSP, upgrading dependencies, or comparing results from different environments. It lists supported version ranges and known changes that can affect detected image points or documentation builds.

The numerical core uses NumPy. OpenCV detects board features, while optional interfaces add their own dependencies. Floating-point results can vary with NumPy and its underlying linear-algebra libraries; compare tolerances rather than requiring every final digit to match.

## Tested versions

| Dependency | Allowed versions | Recorded tests | What the dependency affects |
|---|---|---|---|
| `opencv-python` | `>= 4.7,<5.1` | 4.7 - 5.0 | `cv2.aruco.CharucoDetector` exists only from 4.7; later 5.x releases remain excluded until their coordinate convention is measured. |
| `numpy` | No version bound in package metadata | 1.26 / 2.x | Math foundation. |
| `scipy` | No version bound in package metadata | 1.11+ | Installed with the package; the NumPy-only core does not import it. |
| `pymdown-extensions` (docs extra) | `>= 10,<12` | 11.0.2 | 12.3 breaks the strict docs build (below). |

## Known per-version behavioral caveats

Check the dependency version and coordinate convention before reusing observations or comparing calibration runs.

### OpenCV 5.0: ChArUco corner coordinates shift by half a pixel

OpenCV 5.0 changed the ChArUco corner coordinate convention by exactly half a pixel
relative to 4.x builds.

Measured on the MC-Calib Blender Scenario_2 reference data (2026-07-19):

- Every corner detected by OpenCV 5.0.0 sits at a constant offset of `(-0.4995, -0.4990)` px from the same corners detected by the OpenCV 4.x build that produced MC-Calib's `detected_keypoints_data.yml`.
- The residual scatter after removing that constant is ≤ 0.022 px (detection quality itself is unchanged).

DS-MSP uses integer coordinates at pixel centres. Fresh ChArUco detections pass through
`ds_msp.detect.charuco._canonical_charuco_corners` before optional subpixel refinement:

| OpenCV version | Coordinate adjustment |
|---|---|
| Supported 4.x | Subtract 0.5 px from both coordinates. |
| 5.0.x | Keep the coordinates unchanged. |
| Unmeasured versions | Raise an error. |

The detector-level correction replaces the earlier policy of adding 0.5 px to OpenCV 5.0 output. The detector-level
checks in `tests/calib/test_charuco_compat.py` cover both version branches, refusal of
unmeasured versions and agreement with rendered pixel-centre truth (FR-CALIB-004).

New keypoint caches carry `pixel_convention: pixel_center`. Unlabeled caches are read
unchanged with a warning. For a cache in the old OpenCV-4 convention, set
`keypoints_pixel_convention: opencv4_charuco` to subtract 0.5 px, or re-detect the corners.

Raw OpenCV 5.0 coordinates already use the pixel-centre convention; do not apply the old
positive shift. See [ADR-0024](https://github.com/Munna-Manoj/DS-MSP/blob/main/docs/process/architecture/decisions/ADR-0024-pixel-centre-corner-convention.md)
and [Reusing detections](rig/reference/config-keys.md#reusing-detections) for cache migration.

### OpenCV builds that mis-decode ChArUco ids (ADR-0013)

A specific OpenCV build was observed to mis-decode ChArUco corner ids on a correct board,
giving a plausible but incorrect estimate of the board’s position and orientation. A low error on that board alone did not expose the mistake. The pipeline reports `inlier_rms` (error on observations below its threshold) and `n_gross` (the number of large errors), and offers an opt-in `reproj_gate_px` rejection threshold. See [quality thresholds](rig/reference/gates-profiles.md) before changing that setting.

### pymdown-extensions 12: the docs site does not build

With `pymdown-extensions` 12.3 (and Markdown 3.10.3, mkdocstrings 1.0.6, mkdocstrings-python
2.0.9), `mkdocs build --strict` aborts on the first API reference page with:

```text
TypeError: Highlight.__init__() missing 1 required positional argument: 'md'
```

With 11.0.2 and
everything else unchanged, the same tree builds. The `docs` extra is therefore pinned to
`pymdown-extensions>=10,<12`. This affects only building the documentation, not the library.

## Reporting a new instance

If a dependency upgrade changes calibration output silently (no exception, different
numbers), please open an issue with: dependency + both versions, a minimal input, and the
two outputs. Include the DS-MSP version and whether the observations were newly detected or loaded from a saved cache. A reproducible report helps distinguish a detection change from a change in the fitted model.

## Studio server and frontend

The Studio extra uses FastAPI `>=0.162,<0.166` and Uvicorn `>=0.54,<0.55`. Use a maintained
Python release; Python 3.11 or newer is recommended. Compatibility with Python 3.10 in the
numerical library is not a promise of upstream interpreter security updates.

The frontend builds with Vite 7 and React plugin 5. Node.js 22.12 or newer is the recommended
build environment; the package engine range also permits Node.js 20.19. The prebuilt Python
wheel does not require Node.js. Both the local Studio and static public builds must pass before
a frontend dependency update is released.


## OpenCV camera interoperability

The focused interoperability CI job tests `opencv-python==4.13.0.92` and
`opencv-python==5.0.0.93`. It checks model-aware operations, native parameter
exchange, image-map layouts and the guarded fisheye calibration handoff. The
supported dependency range remains wider; these two versions are the explicit
interoperability regression targets, not a claim that every historical build
has been exhaustively compared.

`ds_msp.cv` retains legacy Double Sphere `K, D` calls and adds an explicit
`model=` form. KB and RadTan parameter export requires the correct native
family. Native fisheye projection and inverse-domain restrictions remain in
force; the handoff rejects incompatible observations instead of disabling
condition checks. Its adapter resolves the fisheye flag namespace for each
version and uses row-shaped observation arrays. See [Work with OpenCV](reference/cv.md)
for runnable examples, accepted options, and error handling.
