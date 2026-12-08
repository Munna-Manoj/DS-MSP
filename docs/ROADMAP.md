# Roadmap

DS-MSP has two intertwined goals, and the roadmap serves both:

1. **A clean, correct, well-tested wide-FOV camera library** — Double Sphere plus a
   uniform multi-model layer (UCM, EUCM, Kannala-Brandt, RadTan), model
   conversion, analytic Jacobians, and Kalibr I/O.
2. **A learning resource** — a [guided, runnable curriculum](learn/README.md) that teaches
   the geometry behind SLAM / AR / robot perception on real public data.

The principle that keeps these from fighting each other: **the library stays terse and
production-grade; the teaching lives in `docs/learn/` and `examples/`.** New features land
with both a clean implementation *and* a chapter that explains them.

## Shipped foundation
- Double Sphere model with the correct >180° projection-validity condition.
- Multi-model library + parameter conversion between models.
- Generic Levenberg–Marquardt calibration with analytic Jacobians.
- Kalibr camchain I/O; OpenCV-compatible wrappers; TI LDC hardware export.
- Reproducible setup: `pip install -e .`, a tiered deterministic test suite, and a dataset fetcher.
- Learning track: **Chapters 1–2** — camera models on real TUM-VI data, and the
  Double Sphere model reproducing TUM-VI's published calibration to 0.025 px.
- **Capstone**: calibrate a real fisheye end-to-end from AprilGrid footage
  (`detect → correspond → bundle-adjust`) and match the published intrinsics to
  ~0.02% focal / 0.08 px median (multi-scale, periphery-robust detection — see the
  [deep-dive](learn/robust_aprilgrid_detection.md)). AprilGrid detection adds `ds_msp/calib/{targets,detect}.py`
  and the `[calib]` extra.
- **Model-choice deep-dives** — a measurable framework for picking a camera model
  ([choosing a camera model](explain/choosing_a_camera_model.md): capacity, Jacobian-conditioning
  identifiability, parameter redundancy, cost, FOV weighting) and an honest worked case study
  applying it ([EUCM⁺ vs DS⁺ vs KB (historical)](explain/case_study_eucmplus_dsplus_kb.md) — including a
  retracted hypothesis), both runnable via `examples/10_evaluating_camera_models.py`.

## Learning curriculum
Chapters 1, 2, 3 and 8 exist in [`docs/learn/`](learn/README.md), next to the deep-dive pages. Chapters
4-7 and 9-12 are planned and have no page yet. Each chapter is anchored to existing code and a
runnable real-data script:
- **Ch.2** Double Sphere from first principles → `ds_msp/models/ds_math.py` (shipped)
- **Ch.3** Projection validity & the >180° cone (why `z>0` is the classic bug) (shipped) —
  measures the 227° valid cone + the balance/coverage trade (`examples/07_fov_and_validity.py`)
- **Ch.4** (planned) Analytic Jacobians vs autodiff — derive, then gradient-check
- **Ch.5** (planned) Calibration by Levenberg–Marquardt from corner detections — the theory behind
  the **[capstone](learn/capstone_calibrating_a_real_camera.md)** (already runnable) and the
  **[how-to recipe](how-to/calibrate_any_model.md)** (already shipped)
- **Ch.6** (planned) Model conversion without re-shooting images — the practical recipe is
  already shipped as the **[how-to guide](how-to/convert_between_models.md)**; this chapter
  would add the narrative "why" derivation
- **Ch.7** (planned) Reproducing a *published* calibration — the capstone already does this
  for TUM-VI; the chapter would write up the method and extend it to EuRoC

## Later (capability — geometry → systems)
Extensions that turn "camera models" into "perception systems", each laptop-runnable on
the public datasets already wired up:
- **Stereo extrinsic calibration** (shipped) — recovers `T_cam1_cam0` from TUM-VI's synced
  stereo AprilGrid footage, matching the published `T_cn_cnm1` to **0.062° / 0.22 mm** (~0.2% baseline; `--stride 8`, 55 frames).
  - See the [chapter](learn/stereo_extrinsics_calibration.md) and `examples/06_stereo_extrinsics_tumvi.py`.
  - Planned next: **camera–IMU calibration** (`T_cam_imu`).
- **Monocular visual odometry** on EuRoC / TUM-VI, reusing the bundle adjuster; reported
  with standard ATE/RPE against ground truth. The first version is shipped, see Tier 2.
- **A C++ core** (planned; pybind11) for the hot kernels, plus one Ceres/Eigen calibration.
- **Inference-only modern-3D demos** (planned): learned features (SuperPoint/LightGlue) in the VO
  loop; monocular metric depth metrically corrected by the fisheye calibration.

## Tier 1 — representation-aware 3D: stereo · SfM · reconstruction
This tier covers how image-domain charts (pinhole / equirectangular / cubemap / tangent) are
used across 3D tasks, building each capability with its math, algorithm, verification number,
and target module.

The thread tying
it together: **a fisheye measures rays, so the wide-FOV 3D stack is built on `project` /
`unproject`, not on a pinhole detour** — epipolar lines become curves, disparity becomes angular,
and the essential matrix still holds on **unit bearing vectors**.

Builds on the verified pixel↔ray reprojection already shipped
([deep-dive](learn/spherical_and_cylindrical_reprojection.md), `examples/08`).

**Core library capability, shipped and tested.** The wide-FOV 3D stack exists in code:
- **Two-view geometry on rays** (`ds_msp/mvg/two_view.py`, `ransac.py`): essential
  matrix via 8-point on bearing vectors (+ spherical 360-8PA normalization), pose recovery with
  **ray cheirality**, ray triangulation, on-sphere (angular) RANSAC, and an end-to-end
  `estimate_relative_pose`. *(5-point minimal solver deferred.)*
- **Chart library** (`ds_msp/ops/reproject.py`): sphere / cylinder / pinhole / **cubemap** /
  **tangent-image (gnomonic)** charts with valid masks and FOV-aware auto-intrinsics.
- **Sphere-sweep stereo** (`ds_msp/stereo/sphere_sweep.py`): depth directly on calibrated
  fisheye, **no rectification**.
- **Angular BA residual** (`ds_msp/mvg/bundle.py`) + **Schur-complement sparse BA** for
  calibration (`ds_msp/calib/bundle.py`).
- **Spherical epipolar rectification** (`ds_msp/stereo/rectify.py`): the clean teaching
  complement to sphere-sweep; depth agrees to `<1%`.

**Manifold-optimization foundation, shipped and tested.** It underpins all of the above:
- **SO(3)/SE(3) Lie primitives** (`ds_msp/core/lie.py`) — manifold-correct pose updates; flat
  parameterization is a *correctness* bug, not just slower.
- **In-house Levenberg–Marquardt solver** (`ds_msp/core/optimize.py`) — re-basing manifold LM that
  replaced scipy; made the Lie path both fast and robust. Plus robust M-estimation kernels with
  graduated non-convexity (`ds_msp/core/robust.py`).

**Ecosystem interop, shipped and tested** (`ds_msp/io/`): export calibrated intrinsics, camera poses and sparse points to:

- **COLMAP** (`export_colmap`): KB maps to `OPENCV_FISHEYE`, RadTan to `OPENCV`, other models are converted to KB first.
- **nerfstudio** (`export_nerfstudio`).

It leans on the existing model-conversion and Kalibr I/O layers with no new heavy dependencies. There
is no openMVG or OpenMVS exporter; those are planned, not present.

**Deferred to a research extra (`[recon]`), not started:**
- **Multi-chart MVS depth fusion** and **optical-flow ERP dense reconstruction**. Both need a
  heavy external ML estimator (monocular depth or dense optical flow), which cuts against the
  "free, small, laptop-runnable, no special hardware" design rule, so they would live behind an
  optional `[recon]` extra after the inertial arc. The extra does not exist in `pyproject.toml`
  yet.

**Teaching layer gap.** The Tier-1 library shipped ahead of its curriculum.

Chapter 8 covers
two-view geometry on rays, with `examples/08_reproject_sphere_cylinder.py` and
`examples/11_two_view_pose_tumvi.py`. The rest of Part II (Ch.9-12) has no page yet, and the
manifold foundation and sphere-sweep stereo have passing tests but no chapter.

This breaks the
design rule below ("each unit lands with a chapter"), so closing it is the next priority.

**Killed assumption to honor:** there is *no* canonical spherical chart — keep everything
chart-agnostic, keyed off `project` / `unproject`.

## Tier 2 — Monocular visual odometry (VO)
Track the camera trajectory from a single fisheye stream directly on bearing vectors
(`unproject` / `project`, no pinhole detour), reusing the Tier-1 two-view geometry, ray
triangulation, angular BA residual, and the manifold LM. Reported with standard **ATE / RPE**
against ground truth on the public datasets already wired up (TUM-VI, EuRoC).

**Shipped and tested** (`ds_msp/vo/`):
- `estimate_trajectory` — two-view relative pose chained with landmark scale-propagation; a
  monocular trajectory recovered up to one global similarity.
- `metrics` — `align_sim3` (Umeyama), `ate_rmse`, `rpe_rmse`: the up-to-scale evaluation toolkit.
- Verified on synthetic trajectories to ATE `< 1e-6`; a runnable example evaluates against TUM-VI
  room1 ground truth (`examples/09_monocular_vo_tumvi.py`).

**Planned:** keyframing + local sliding-window BA + a pluggable loop-closure service for
full-sequence robustness.

The loop-closure learning companion is shipped: [`learn/loop_closure_on_fisheye.md`](learn/loop_closure_on_fisheye.md) and `examples/12_loop_closure_tumvi.py` demonstrate:

- deterministic binary BoW retrieval
- temporal exclusion
- held-out vocabulary images
- mocap labels
- calibrated bearing-ray verification

The production service should reuse that verification contract while delegating
retrieval to DBoW3 or another backend; DS-MSP should not duplicate a C++ vocabulary engine in
its camera-model core. The production service is not implemented.

## Tier 3 — Visual-inertial odometry (VIO)
Planned, not started: none of the modules below exist in the repository yet. The aim is to fuse
the IMU the datasets already carry to recover a **metric, drift-resistant** trajectory. Three
dependent units, each to be validated against ground truth:
- **Camera–IMU calibration** (planned module `ds_msp/calib/cam_imu.py`, not present) — estimate `T_cam_imu` + time offset;
  validated against the published Kalibr camchain.
- **IMU preintegration** (planned module `ds_msp/inertial/preintegration.py`, not present) — on-manifold preintegrated factors
  (Forster et al.) with bias Jacobians and covariance; verified against numerical integration.
- **Tightly-coupled VIO** (planned package `ds_msp/vio/`, not present) — sliding-window optimization fusing the angular
  reprojection residual with IMU factors on the SE(3)+velocity+bias manifold; evaluated by
  full-sequence SE(3) metric ATE on the public benchmarks, aiming for parity with established
  open-source VIO.

## Tier 4 — Integration with external 3D reconstruction
Planned. The ecosystem-interop exporters (COLMAP and nerfstudio) are shipped.

This tier would use them so a DS-MSP calibration + poses + sparse points feed external Structure-from-Motion, MVS, and Gaussian-Splatting tools.

DS-MSP provides the wide-FOV
geometry front-end; the reconstruction / splatting backend stays an external tool, exercised from
`examples/` with no heavy dependency in the core library. No such example exists yet.

## Design rules (so the two goals stay aligned)
- Every new capability ships with a test that **proves a number**, not a screenshot.
- Teaching verbosity goes in `docs/`/`examples/`, never in `ds_msp/`.
- Demos run on **free, small (<10 GB) public data** on a laptop — no special hardware.
- Prefer **validating against a published reference** over self-asserted correctness.
