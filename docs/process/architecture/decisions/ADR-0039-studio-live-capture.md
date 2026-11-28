# ADR-0039 — Studio captures one camera's intrinsics photos from a live camera

- **Status:** Accepted (recorded 2026-11-26)
- **Relates to:** ARC-UI, ADR-0034, ADR-0035, ADR-0038, FR-UI-027, FR-UI-029, FR-UI-030,
  FR-UI-031, FR-UI-032

## Context

FR-UI-027 planned that live capture would save images for the same single-camera intrinsics
job that a folder of saved photos runs. Taking those photos was a separate step with another
tool, and whether a capture was enough was known only after a calibration: the observability
audit (`ds_msp/rig/audit.py`) and the field coverage check report weak directions and an empty
periphery from the finished result. Interactive calibration tools instead measure coverage
while the photos are taken and point to the next useful pose (Rojtberg & Kuijper, "Efficient
Pose Selection for Interactive Camera Calibration", ISMAR 2018; Peng & Sturm, "Calibration
Wizard: A Guidance System for Camera Calibration Based on Modelling Geometric and Corner
Uncertainty", ICCV 2019).

Reading a camera brings in a dependency whose behaviour varies by platform and driver: OpenCV's
V4L2 backend exists only on Linux builds with it, and a capture driver can report one packed
4:2:2 byte order (YUYV) while sending the other (UYVY), which decodes to a plausible-looking but
wrong picture rather than an error.

## Decision

1. **Live capture is an optional capability of a Studio that can write.** It is offered only
   when the server reports it (`GET /api/live/capability`): on Linux with OpenCV's V4L2
   backend, or with a replay folder given on the command line. A read-only Studio has none.
2. **One boundary to hardware, `ds_msp.studio.live.sources`.** A `FrameSource` protocol with
   two sources: `V4L2Source`, through `cv2.VideoCapture(path, cv2.CAP_V4L2)`, and
   `ReplaySource`, a folder of images played as a camera, which every test and smoke run uses.
   No compiled helper. A device is accepted only as a listed `/dev/videoN` capture node (the
   `VIDIOC_QUERYCAP` capability bits), never while another process holds it open, and only in
   a mode it lists.
3. **Byte order is measured from the frames, not trusted from the driver.** For packed 4:2:2
   formats the raw bytes are read (`CAP_PROP_CONVERT_RGB` 0) and both phases are scored as
   luma; the order is decided by a vote over the first frames with a confidence margin, can be
   detected again on demand and is shown in the interface. A user choice overrides it; a local
   capture profile is the fallback when detection is not decisive.
4. **Device quirks live in an untracked local profile file,** `capture_profiles.json`
   (schema `ds_msp.capture_profiles.v1`, path from `--capture-profiles`, `DSMSP_CAPTURE_PROFILES`
   or the user configuration folder). The code reads it; the repository ships only the schema
   and an example with made-up values.
5. **The board is found with the calibration's own detector and board settings** (the same
   `charuco_detector`, default `refined`), so a saved view's corners are those the job will
   find.
6. **Guidance is measured, not modelled.** Every few saved views a provisional lens is fitted
   (`calib.lens_seed.calibrate_from_views`); from it come the field-angle coverage
   (`rig.audit._field_coverage`), the board tilt, nearer edge and distance of every view, and
   the observability audit (`rig.audit.audit_rig`). Capture is complete when the audit finds no
   weak direction and the coverage, tilt, direction and grid checks pass. A view is saved
   automatically only when the board is still, sharp, not a repeat and adds to one of them.
7. **Calibrate runs the normal one-camera rig job** (ADR-0035, ADR-0038). The session folder
   `Intrinsics/<name>/frames/` is linked as `Cam_001` and submitted with the board values and
   the chosen model; the result page is that of any result. The folder holds a manifest
   (`ds_msp.live_capture.v1`) with each photo's SHA-256 and corners, and can be set up again
   like any photo folder.
8. **A session that nobody watches releases the camera** after a lease of 20 s without a
   status request. One session runs at a time.

## Consequences

- A Studio on macOS or Windows, or without V4L2 in its OpenCV, shows no Live camera entry.
- The live view and status are polled over the existing token-gated HTTP API; there is no
  WebSocket.
- A rendered 640 x 480 replay of 19 views reaches the stop criterion and calibrates through
  the rig job with a median error under 0.5 px (`tests/studio/test_live_calibrate.py`).
- A device whose byte order the detector cannot decide falls back to the profile, then to the
  driver's report, and the interface says which was used.
