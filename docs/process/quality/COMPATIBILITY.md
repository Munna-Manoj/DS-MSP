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
- **Cropping:** every code, with its white margin, sits at least 7% of the picture's height
  from the top and bottom and 7% of its width from the sides (`EDGE` in `ds_msp/io/lens_png.py`).
  Measured on four payloads (249, 657, 860 and 1015 bytes), each cropped equally on all sides
  by 0 to 8%, then resized to 0.35x, 0.5x, 0.6x, 1.0x, 1.5x and 2.0x (area resizing below 1x,
  linear above), lossless and JPEG quality 70 and 40:
  - OpenCV 5.0.0 (NumPy 2.x) and OpenCV 4.12.0 (NumPy 2.2.6), each: 576 of 576 decoded with
    crops of 0 to 7%. With an 8% crop, 18 of 72 decoded (only the 249-byte payload, whose codes
    are larger, so the picture is wider). The rest report how many codes were read.
  - Pictures written before the 7% margin was added put the code rows 0.7% of the height from
    the top edge. They decode with crops of up to 1% only (36 of 36 at 0 and 1%, 0 of 126 at 2 to
    8%, same grid, 657-byte payload): a 2% crop cuts 3 to 5 module rows, including the finder
    patterns, off every code, and no reader can recover that. They still decode uncropped, and
    the test suite reads a 0.45x JPEG of one.
- **Not covered:** rotation (a 3-degree rotation did not decode), perspective, crops of more
  than 7% on a side, and screenshots narrower than about 0.35x of the saved size.
- **Errors:** when no payload can be read, the error says which case it is: some codes read
  but too few (it names the missing ones), codes of an older format, code-like patches none of
  which could be read (for example, codes cut by a crop), or no codes at all.
- **Defence independent of OpenCV:** the payload carries a CRC32, and `decode_png` /
  `decode_image` return bytes only when it matches. A detector that misreads a code produces an
  error, not a wrong lens. The writer reads back every code at 1x and 0.6x and redraws it if
  OpenCV cannot read it. The reader treats a `cv2.error` from the detector as an unreadable
  patch and goes on: OpenCV 5.0.0 raised one on a tile of a 2%-cropped picture at 1.5x.
- **The art-only default** carries the payload only in a PNG chunk and is read without OpenCV's
  QR code at all.

## lens.png QR codes read in the browser

- **Feature:** FR-UI-041. The public Convert page opens a screenshot, resized or JPEG copy of a
  shareable `lens.png` through its QR codes (`web/src/convert/lensqr.ts`, a port of the reading
  half of `ds_msp/io/lens_png.py`).
- **Dependency:** jsQR, pinned to exactly `1.4.0` in `web/package.json`; it decodes each code.
- **Measured** on the three example payloads (474, 657 and 860 bytes), each cropped equally on
  all sides by 0, 3 and 7%, resized to 0.35x, 0.5x, 0.6x, 1.0x, 1.5x and 2.0x, lossless and JPEG
  quality 70 and 40 (162 pictures, run in Node 24):
  - jsQR 1.4.0: 162 of 162 decoded to the payload; median 90 ms, at most 234 ms a picture.
  - The Python reader, OpenCV 5.0.0, on the same pictures: 162 of 162.
- **Not covered:** the same as the Python reader (rotation, perspective, crops of more than 7%).
- **Defence independent of jsQR:** the assembled payload must pass its CRC32 before the page
  opens it; a misread code gives the "no lens found" error, not a wrong lens.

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
