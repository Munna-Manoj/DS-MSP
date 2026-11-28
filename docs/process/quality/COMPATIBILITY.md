# Dependency compatibility and known per-version behaviour

Features whose output depends on a third-party library that can change behaviour between its
versions. Each entry records the tested range, what was measured, and the defence that does not
rely on the library behaving.

## lens.png QR codes

- **Feature:** FR-IO-006. A `lens.png` written with QR codes (`lensinfo_png_qr`, or
  `ds-msp convert --png PATH --qr`) decodes from a screenshot, resize or JPEG of the picture.
- **Dependency:** OpenCV's `QRCodeEncoder` (writing) and `QRCodeDetector` (reading). The
  detector changed between OpenCV 4.x and 5.x.
- **Supported range:** `opencv-python>=4.7,<5.1` (`pyproject.toml`).
- **Measured** on two payloads (1017 and 1020 bytes), 66 screenshots each: scale 0.35x to 2.0x
  of the saved size, area and linear resizing, lossless and JPEG quality 70 and 40.
  - OpenCV 4.7.0 (NumPy 1.26.4): 132 of 132 decoded.
  - OpenCV 5.0.0 (NumPy 2.x): 132 of 132 decoded.
  - Across versions: pictures written with 4.7.0 decoded with 5.0.0, and the reverse, 8 of 8 at
    0.4x to 2.0x and JPEG quality 40.
- **Not covered:** rotation (a 3-degree rotation did not decode), perspective, and
  screenshots narrower than about 0.35x of the saved size.
- **Defence independent of OpenCV:** the payload carries a CRC32, and `decode_png` /
  `decode_image` return bytes only when it matches. A detector that misreads a code produces an
  error, not a wrong lens. The writer reads back every code at 1x and 0.6x and redraws it if
  OpenCV cannot read it.
- **The art-only default** carries the payload only in a PNG chunk and is read without OpenCV's
  QR code at all.

## lensinfo view selection across NumPy / OpenCV versions

- **Feature:** FR-IO-006 / FR-ADAPT-003. `build_lensinfo` picks the stored board views with
  seeded k-means++ / k-medoids.
- **Behaviour:** the selection is deterministic for one environment, but not bit-identical
  across environments. The same input under OpenCV 4.7.0 + NumPy 1.26.4 and OpenCV 5.0.0 +
  NumPy 2.x gave files of 1017 and 1020 bytes with different views (108 each).
- **Effect on the result:** conversions from the two files agree. EUCM focal length 483.55 vs
  483.53 px, DS 627.85 vs 628.01 px, fit RMS 0.0717 vs 0.0712 px and 0.0556 vs 0.0553 px.
- **Defence:** a written file is the record; reading it never re-selects views, so a stored
  `lensinfo.dsl` is the same input to a conversion in every environment.

## Live capture cameras (OpenCV `VideoCapture`)

- **Feature:** FR-UI-029, ADR-0040. Studio's live capture reads a camera by number through the
  platform's OpenCV backend, and on Linux through V4L2.
- **Dependency:** OpenCV's video I/O backends, which differ by platform and build: AVFoundation
  (macOS), Media Foundation (Windows), V4L2 (Linux). Which ones a build has is reported by
  `cv2.videoio_registry.getCameraBackends()`.
- **Measured (2026-11-28, OpenCV 5.0.0, Linux, a 2592 x 1800 packed-YUV capture device):**
  - `cv2.VideoCapture(0, cv2.CAP_V4L2)` with no size delivered 640 x 480 frames of striped grey
    noise, without an error or a warning.
  - The same device read by `V4L2Source` gave YUYV 2592 x 1800 with the UYVY byte order
    detected from the frames.
- **Defence independent of OpenCV:**
  - On Linux a camera number is never opened by number: it is read as `/dev/videoN` in its own
    mode with byte-order detection.
  - Off Linux, a size asked for must be the size delivered, and a frame whose size changes stops
    the session.
- **Not yet measured on hardware:** macOS AVFoundation and Windows Media Foundation. The code
  paths are tested with a fake `VideoCapture`.
