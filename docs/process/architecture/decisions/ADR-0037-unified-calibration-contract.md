# ADR-0037 — One calibration contract for intrinsics, stereo, camera rigs and robot rigs in Studio

- **Status:** Accepted (recorded 2026-11-26)
- **Relates to:** ARC-CALIB, ARC-RIG, ARC-UI, ADR-0034, ADR-0035, ADR-0036, FR-CALIB-006, FR-CALIB-007, FR-RIG-003, FR-IO-005

## Context

Studio ran only multi-camera rig calibrations. Single-camera intrinsics had a CLI
(`ds-msp-calibrate`) and a result format of its own, and a rig took its starting lenses from one
MC-Calib-style file (`cam_params_path`) for all cameras. A user who calibrated each lens on its
own had no supported way to hand those results to a rig, and no way to say which camera got which
lens.

ChArUco detection had a `tuned` mode (`minMarkers=1`, `tryRefineMarkers=True`) that the
single-camera configuration could switch on but the rig detection path could not. On a 58-frame
real fisheye capture the default detector found 24% of the visible corners beyond 0.8 of the image
radius and the tuned detector found 96%. That measurement is in the experiment record for this
decision.

## Decision

1. **One lens record.** A single-camera calibration writes `intrinsics.json` with schema
   `ds_msp.intrinsics.v1`. It holds the model name, ordered parameter names and values, the image
   size, the board and detector settings used, reprojection statistics (mean, median, p95, rms,
   frames, corners), a held-out check when one was run, and provenance (DS-MSP version, source
   commit when known, SHA-256 of every image used). `status` is `validated` only after a held-out
   check passed; otherwise `provisional`. The camchain YAML is still written beside it.
2. **Per-camera lens sources for a rig.** A rig setup names, per camera, where its starting lens
   comes from: `saved` (an `intrinsics.json`), `file` (any camera in a file the FR-IO-005 reader
   lists: MC-Calib, Kalibr or DS-MSP camchain, with the camera index), or `estimate` (the rig
   calibrates it from scratch). Studio resolves the assignments into the one MC-Calib-style file
   the solver already reads (`cam_params_path`) and writes `intrinsics_sources.json` beside it
   recording each camera's source and the SHA-256 of what was read. The solver is unchanged.
   `fix_intrinsic` keeps its meaning: it is allowed only when no camera is `estimate`.
3. **One detector setting everywhere.** The board settings carry `tuned` (and nothing else about
   detection) for every workflow: intrinsics, stereo, camera rig and robot rig. The rig
   configuration gains the field (`charuco_tuned`), and every code path that builds a ChArUco
   detector takes it. The setting is recorded in each result.
4. **One core for every camera count.** Studio runs every calibration as a rig job through the
   rig CLI (ADR-0035). One camera folder gives that camera's intrinsics and the board pose of
   every view; two give a stereo pair; three or more give a multi-camera rig. All of them use the
   same detection, lens seed, robust bundle adjustment, verdict, per-camera lens check,
   observability audit and result files, and every rig run writes one `intrinsics.json` per
   camera. The single-camera library entry point (`ds-msp-calibrate`) uses the same per-camera
   seeding as the rig, so no calibration path has a weaker initialization. A robot rig is a rig
   job with a robot section and is shown as experimental until it passes its own real-data gate.
   Live camera capture writes saved images into a camera folder and starts the same job.
5. **One setup flow and one result layout.** Studio's new-calibration page takes camera folders
   and names the kind from their count, then shares the steps every kind needs (images, board and
   detector, lens model per camera, starting lens per camera). Result pages are the same for
   every count; only views that need two or more cameras (extrinsics, baselines) depend on it.

## Consequences

- An intrinsics calibration is a one-camera rig, so it gets the rig's robustness, audit and
  result pages without a second implementation.
- Any lens calibrated alone, by DS-MSP or another tool, can start a rig, camera by camera, with a
  record of where each one came from.
- Corner detection behaves the same in every workflow, and a result says which detector made it.
- Fixing some cameras and estimating others in one rig run stays unsupported; `fix_intrinsic` is
  still all-or-nothing.
- `intrinsics.json` is a new public format; changing it needs a new schema version.
