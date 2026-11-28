# ADR-0040 — Live capture reads cameras on every platform, V4L2 on Linux only

- **Status:** Accepted (recorded 2026-11-28)
- **Relates to:** ADR-0039, FR-UI-029, FR-UI-030

## Context

ADR-0039 offered live capture only on Linux, through OpenCV's V4L2 backend, or from a replay
folder named on the command line. A Studio on macOS or Windows could not capture at all, and a
folder of images could not be chosen from the page.

OpenCV reads a camera on every platform with `cv2.VideoCapture(index, backend)`: AVFoundation on
macOS, Media Foundation on Windows, V4L2 on Linux. It cannot list cameras or their sizes, and
opening a camera can make the system ask for camera permission.

On Linux the two ways to open the same device do not give the same picture. Measured on a
2592 x 1800 packed-YUV capture device (2026-11-28, OpenCV 5.0.0):
- `VideoCapture(0, CAP_V4L2)` delivered 640 x 480 frames of striped grey noise, with no error
  and no warning;
- `V4L2Source("/dev/video0")` read the device's own mode (YUYV 2592 x 1800, 5184-byte stride),
  detected the UYVY byte order from the frames and gave the scene.

The existing wrong-byte-order check (`packed_order_suspect`) did not flag the noise (column
ratio 0.72).

## Decision

1. **A camera by number on every platform except Linux** (`IndexSource`): read through
   `cv2.VideoCapture(N, backend)` with the platform's backend (`index_backend`).
   - Cameras are found only on request: `POST /api/live/scan` opens numbers 0-5 one at a time
     and releases each, never touching the one a running session reads.
   - A size may be asked for, and is refused when the camera sends another.
   - The first frame fixes the mode; a later frame of another size stops the session instead
     of being saved.
2. **On Linux a camera number is a V4L2 device.** `index:N` is checked and read as
   `/dev/videoN` by `V4L2Source`: the listed capture node, the busy check, the device's own
   mode and the byte-order detection of ADR-0039. `VideoCapture(N)` is never used there, and the
   page lists Linux cameras by device path only (`index_route`).
3. **V4L2 devices only on Linux.** Elsewhere the page says that device paths are listed on Linux
   only and offers cameras by number.
4. **A folder of images on every platform,** chosen on the page.
   - It must be a full path under the roots; the server resolves and checks it before the
     manager sees it, and a client cannot pass a checked path itself.
   - It plays like a replay folder.
   - Live capture is therefore offered in every Studio that can save results.

## Consequences

- Live capture works on macOS and Windows with a built-in or USB camera, and nowhere opens a
  camera without the user asking.
- A camera by number off Linux is read in whatever format the platform backend decodes to
  (8-bit BGR). There is no byte-order control there; the size check and the per-frame size
  check are the defence that does not rely on the backend.
- The Linux finding and the backend per platform are recorded in
  `docs/process/quality/COMPATIBILITY.md`.
- Tests use a fake `VideoCapture` for every platform path, and the backend choice is tested
  per platform. Real hardware was exercised on Linux (above); macOS AVFoundation needs a run on
  a Mac with camera permission.
