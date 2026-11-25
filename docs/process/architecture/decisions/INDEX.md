# Architecture Decision Records `[ADR]`

Immutable records of architecturally significant decisions (ISO/IEC/IEEE 42010 rationale). Each ADR
is **accepted and frozen at creation** — to change a decision, write a new ADR that *supersedes* the
old one (the old file stays, with its Status updated to `Superseded by ADR-NNNN`). IDs are
zero-padded and monotonic (`ADR-NNNN`); CI checks this index stays complete and in order
(`tools/check_traceability.py`).

| ID | Title | Status | Drivers |
|----|-------|--------|---------|
| [ADR-0001](ADR-0001-layered-capability-pipeline.md) | Two-tier layered architecture: capabilities compose into pipelines | Accepted | Composability, acyclic reuse |
| [ADR-0002](ADR-0002-protocol-camera-models.md) | One `CameraModel` protocol for all interchangeable models | Accepted | Drop-in model substitution |
| [ADR-0003](ADR-0003-analytic-jacobians.md) | Hand-derived analytic Jacobians, finite-difference-checked (no autodiff) | Accepted | Speed, stability, portability |
| [ADR-0004](ADR-0004-cv2-scipy-free-foundation.md) | The math foundation is cv2/scipy-free | Accepted | Portable solver path |
| [ADR-0005](ADR-0005-dsplus-eucmplus.md) | DS⁺ / EUCM⁺ closed-form-invertible camera models | Superseded by ADR-0010, ADR-0031 | Sub-0.3px fit with a closed-form inverse |
| [ADR-0006](ADR-0006-synthetic-real-release-gate.md) | Synthetic-then-real-data release gate | Accepted | No public release without real-data validation |
| [ADR-0007](ADR-0007-deterministic-convert-seeding.md) | Deterministic shape-parameter sweep in model conversion | Accepted | Reproducible, exact self-conversion (no restart lottery) |
| [ADR-0008](ADR-0008-noncommercial-engine-scope.md) | Noncommercial license covers the robust calibrate/convert engine, not just the Plus models | Superseded by ADR-0010 | Protect the real IP, not just published math |
| [ADR-0009](ADR-0009-board-protocol.md) | One `Board` protocol unifies checkerboard / ChArUco / AprilGrid for single-camera calibration | Accepted | Config-driven, board-agnostic single-camera calibration |
| [ADR-0010](ADR-0010-mit-relicense-and-eucmplus-removal.md) | Remove EUCM⁺; relicense the whole project to plain MIT | Accepted | Simpler model surface (measured, not assumed); permissive adoption over engine protection |
| [ADR-0011](ADR-0011-rig-multiobject-merge.md) | Multi-object board fusion + merge for non-overlapping rigs | Accepted | Fix confirmed real-data bug: a rig whose cameras share no board co-observation silently calibrated as a smaller, wrong rig |
| [ADR-0012](ADR-0012-docs-top-level-allowlist.md) | Positive allowlist for top-level docs/ entries, enforced in CI | Accepted | A new top-level docs/ file with no structural check could ship to the public site unnoticed; a content-only pattern scan can miss unfamiliar phrasing |
| [ADR-0013](ADR-0013-rig-gross-outlier-reporting-and-gate.md) | Robust reporting for gross-outlier board detections, with an opt-in hard-drop gate | Accepted | A correctly down-weighted blunder no longer misreads as a failed calibration; MC-Calib's `ransac_threshold` hard-drop stays available as an explicit opt-in |
| [ADR-0014](ADR-0014-sparse-studentized-irls.md) | Studentized (bounded-influence) IRLS in the sparse Schur solver | Rejected | Sparse implementation proven correct (projector identity, FD parity) but formally proven valueless on this pipeline: robust per-view initialization forecloses the masking regime it targets, studentization slightly *worsens* accuracy even at forced leverage h=0.97, and costs 3.5x wall time at 8 cameras; only the `noise_bound` config fix survives (FR-RIG-019) |
| [ADR-0015](ADR-0015-frame-clustered-sandwich-covariance.md) | Frame-clustered sandwich covariance for rig parameter-uncertainty reporting | Accepted | Real-data cluster bootstrap measured coverage: naive 0.147, unclustered sandwich 0.275, frame-clustered 1.136 — only the honest clustered estimator is reported to users |
| [ADR-0016](ADR-0016-observability-audit.md) | Default-on observability audit with named weak directions | Accepted | A capture that never constrains a parameter combination silently returns a confident-looking fit (Cholesky-jitter rescue); no calibration library fires a degeneracy diagnostic — equilibrated-Hessian eigen-analysis with measured two-tier thresholds names the weak directions and advises the capture fix |
| [ADR-0017](ADR-0017-rotation-backbone-certificate.md) | Opt-in global-optimality certificate for the extrinsic-rotation backbone | Accepted | No calibration tool lets a user distinguish global optimum from plausible local minimum; the SE-Sync/Eriksson dual certificate (prior art: GTSAM ShonanAveraging) is surfaced as a user-facing trust output — certifies the weighted chordal backbone, positively detects a wrong-basin BA (d=57° vs 0.8° residuals), one-sided error only |
| [ADR-0018](ADR-0018-bearing-vector-pnp-wide-fov.md) | Bearing-vector DLT for non-coplanar PnP beyond 90° off-axis | Accepted | Fix confirmed 100%-failure bug: wide-FOV PnP silently broke on model-valid peripheral data |
| [ADR-0019](ADR-0019-bearing-vector-planar-pnp-wide-fov.md) | Bearing-vector homography for coplanar (planar-board) PnP beyond 90° off-axis | Accepted | Closes ADR-0018's deferred coplanar gap; fixes a latent SVD sign bug found in the process |
| [ADR-0020](ADR-0020-bearing-native-irls-refine.md) | Fully bearing-native pose refinement with a chordal residual | Accepted | Closes the refine-stage gap, removes antipodal ambiguity, and centralizes one full-sphere bearing primitive |
| [ADR-0021](ADR-0021-bearing-gnc-tls-pnp.md) | Deterministic bearing-space GNC-TLS PnP with guarded compatibility refinement | Accepted | Replaces random minimal-set sampling in the recommended and rig robust front end while preserving guarded RANSAC compatibility |
| [ADR-0022](ADR-0022-rig-run-provenance.md) | Attributable rig runs and a locked reference environment | Accepted | Every persisted calibration is tied to exact code, data, configuration, runtime, and hashed outputs and can be replayed without overwriting the original |
| [ADR-0023](ADR-0023-truthful-rig-accuracy-metrics.md) | Full-pose and operating-volume rig accuracy | Accepted | Accuracy uses all-pair relative SE(3) plus exact displacement over a declared physical ROI; reprojection remains a training-fit measure |
| [ADR-0024](ADR-0024-pixel-centre-corner-convention.md) | One pixel-centre convention for every detector | Accepted | ChArUco corners lose OpenCV 4.x's +0.5 px offset; keypoint caches are labeled and legacy caches migrate explicitly |
| [ADR-0025](ADR-0025-joint-rigid-target-refinement.md) | Joint rigid multi-board target refinement by default | Accepted | Inter-board poses are shared BA parameters with printed shape held (`structure_mode: rigid`); bend/free/off are explicit |
| [ADR-0026](ADR-0026-production-acceptance.md) | Production acceptance: uncertainty gate, strict configuration, rejection ledger | Accepted | Per-pair extrinsic 1σ from the Schur-marginalised clustered sandwich gates export; production profile refuses weak captures and unknown keys |
| [ADR-0027](ADR-0027-dsplus-experimental.md) | DS⁺ is an experimental model, not for production | Superseded by ADR-0031 | DS⁺ tilt absorbs camera x/y rotation, so rig extrinsics are not determined; docs mark it experimental |
| [ADR-0028](ADR-0028-ocam-rig-roll.md) | OCam does not determine camera roll in a rig | Superseded by ADR-0031 | The OCam affine absorbs camera roll exactly; OCam stays supported, docs warn against it for rig extrinsics |

> The first six ADRs are **retrofits**: they record decisions already embodied in the codebase, so
> the governance system is demonstrated against real architecture from day one. Adoption date is the
> date the record was written, not the date the code first shipped. **ADR-0007 onward** are decisions
> recorded as they are made (ADR-0007: a convert-robustness fix found by real-data study).
| [ADR-0029](ADR-0029-rig-frame-pose-recovery.md) | Preserve supplied lenses and recover unsupported frame poses | Accepted | Guarded resection without discarded observations; final-state support audit |
| [ADR-0030](ADR-0030-board-level-lens-seed.md) | Seed lenses from printed boards with the radial constraint | Accepted | Target and extrinsic seeds stop depending on a pinhole bootstrap; fallback retained |
| [ADR-0031](ADR-0031-remove-dsplus-and-ocam.md) | Remove the DS⁺ and OCam camera models | Accepted | Both leave rig extrinsics unobservable; deleted with no deprecation window; old files fail with the reason |
| [ADR-0032](ADR-0032-arrowhead-observability-audit.md) | Run the observability audit on the block-arrowhead information matrix | Accepted | Weak directions from exact inertia counts on the camera-block Schur complement; K x K never formed on pose-heavy rigs |
| [ADR-0033](ADR-0033-per-camera-lens-checks.md) | Check every camera's lens after a rig calibration, and name what the audit finds | Accepted | Square-root lens sigma with rotation realignment and Student-t widening; block-split cross-validation; findings named by variance share and recorded |
| [ADR-0034](ADR-0034-studio-local-web-app.md) | DS-MSP Studio is a local web app shipped in the wheel | Accepted | FastAPI server + bundled React interface behind the `ui` extra; read-only first; one config schema; nothing in the library imports it |
| [ADR-0035](ADR-0035-studio-runs-the-cli.md) | Studio sets up and runs calibrations by running the rig CLI | Accepted | Jobs are the CLI in its own process on a config Studio wrote from checked form values; progress from a CLI log; POST guard and read-only mode |
| [ADR-0036](ADR-0036-one-export-layout.md) | LDC meshes and Isaac LUTs are written by one command, in one folder layout | Accepted | One reader for every camera file; a mesh is a file with a checksummed record and its measured error; rig runs and `ds-msp export` share `write_exports`; Studio runs the command |
| [ADR-0037](ADR-0037-unified-calibration-contract.md) | One calibration contract for intrinsics, stereo, camera rigs and robot rigs in Studio | Accepted | `ds_msp.intrinsics.v1` lens record; per-camera lens sources resolved to `cam_params_path`; one `tuned` detector setting in every workflow; Studio runs the CLIs |
