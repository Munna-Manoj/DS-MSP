# ADR-0048: Detect each photo once and reuse the detection in every later step

- **Status:** Accepted
- **Date:** 2026-12-18
- **Requirements:** FR-CALIB-013
- **Component:** ARC-DETECT

## Context

Before calibrating, Studio checks the board and advises on the lens types, and both steps
detect the ChArUco board in sample photos. The calibration then detected
every photo again, and so did every rerun with other settings (a lens model, a gate, the
cameras' order). The checks threw their detections away and ran on one thread.

Measured on 6 cameras x 40 frames of the public MC-Calib Seq02 sequence (240 photos, one
board), on one machine, with the steps run one after the other:

| Step | Photos detected | Time |
|---|---|---|
| Board check | 25 | 1.5 s |
| Lens advice, 6 cameras | 79 | 15.1 s |
| Calibration (detection part) | 240 | 11.7 s (2.7 s) |
| Rerun with the same photos (detection part) | 240 | 11.5 s (2.7 s) |

## Decision

1. `ds_msp/detect/store.py` keeps each photo's detection. Every detection path reads it
   first: rig detection (`detect_rig`, `detect_folder`, `detect_board_obs_images`), the board
   check and the lens advice.
2. A stored detection is used only when it equals a new one. Its key is the hash of the
   photo's bytes and the hash of every setting that changes the detection: per board, the
   squares, the marker and square lengths and the first marker id; the dictionary; the
   detector level; the legacy layout; sub-pixel refinement; the OpenCV build, whether its
   optimised code is on and the processor's instruction sets; the NumPy version; and the
   detection functions and the constants they use. A change to any of them detects the photo
   again. The functions and constants are read from the running program, not from the files on
   disk: an upgrade can replace the files while Studio still runs the old code, and its results
   must not be kept under the new code's key.
   The metric square size is not in the key, because it only scales the 3-D points.
3. A detection is stored with every board found, and the step's minimum corner count is
   applied when it is read. `detect_image` judges each board on its own, so this gives the
   same boards as detecting with that minimum.
4. A photo is hashed in 1 MiB pieces and then decoded from its file, as without the store, so
   a detection thread never holds the photo's compressed bytes and its image at once. A photo
   rewritten while it is detected (size, time or inode changed) is not stored.
5. The detectors a thread keeps between photos are matched by the boards and settings they
   were made from. They were matched by the board list's memory address, which Python can give
   to a new list, so a second rig in one process could be read with the first rig's boards.
   Without a store that spoiled one run; with one it would have been kept.
6. The store lives in the user's cache folder (`$XDG_CACHE_HOME/ds-msp/detections`), never
   in a photo folder. `DS_MSP_DETECTION_CACHE` moves it or turns it off (`off`). Entries are
   written whole (temporary file, then rename), and a damaged entry is detected again.
7. When the board check finds the board, every photo the calibration will read (chosen as
   ADR-0047 says, so stray and unreadable files are never detected or stored) is detected in
   the background, in parallel, so the lens advice and the calibration find their detections
   stored.

## Consequences

The same steps on the same photos, run one after the other on the same machine:

| Step | Before | With the store |
|---|---|---|
| Board check | 1.5 s | 0.8 s |
| Lens advice, 6 cameras | 15.1 s | 15.3 s |
| Calibration (detection part) | 11.7 s (2.7 s) | 9.7 s (0.9 s) |
| Setup and first calibration | 28.3 s | 25.8 s |
| Rerun (detection part) | 11.5 s (2.7 s) | 9.3 s (0.7 s) |

Lens advice is unchanged: on these photos its time is the fitting of lens types, not detection.

Six rendered 25-camera rigs were each calibrated from their images three times in one batch on
one machine (8 threads): with `main`, with an empty store, and again reading the store. Each
variant gave the same camera poses and lenses as `main` (largest difference 0.0), the same exit
codes and the same error against the rendered ground truth:

| Rig | `main` wall (detection) | Empty store | Store filled | Peak memory, `main` / empty / filled |
|---|---|---|---|---|
| S1a stadium, one lens | 412 s (91.9 s) | 405 s (86.7 s) | 313 s (2.8 s) | 2.44 / 2.40 / 2.36 GB |
| S1b stadium, mixed lenses | 440 s (95.5 s) | 440 s (96.3 s) | 342 s (2.9 s) | 1.96 / 1.99 / 1.86 GB |
| S2 room zones | 513 s (86.4 s) | 516 s (87.5 s) | 423 s (3.4 s) | 3.29 / 3.31 / 3.20 GB |
| S3 moving, no overlap | 692 s (423.2 s) | 668 s (397.3 s) | 270 s (2.7 s) | 1.29 / 1.25 / 1.16 GB |
| S4 outward vehicle | 436 s (95.1 s) | 430 s (90.7 s) | 342 s (3.7 s) | 2.07 / 2.10 / 2.01 GB |
| S5 corridor chain | 641 s (90.0 s) | 637 s (86.7 s) | 544 s (3.1 s) | 3.01 / 3.01 / 2.97 GB |

An empty store costs no time or memory that the runs can show.

The results do not change. The seven MC-Calib real sequences (Seq00 to Seq05 and
Stereo_Fisheye) were each run against `main` in one batch, once with an empty store and once
reading it. Every camera pose and lens parameter was identical to `main` (largest difference
0.0), with the same exit codes and held-out errors.

The timings above were measured before this change was moved onto the photo chooser of
ADR-0047, which changes which files are read, not how a photo is detected. After the move the
correctness runs were repeated in one batch against `main`: the six rendered rigs gave
byte-identical camera files, decisions and ground-truth errors with an empty and with a filled
store; the seven MC-Calib sequences gave identical poses, lenses, exit codes and held-out
errors; and the real-data tests (`tests/realdata`) had the same outcome, test by test.

The store grows with the photos detected, by about 7 KB per photo here (1.6 MB for the 240
photos above). Nothing removes old entries; deleting the folder is safe. Keypoint-file
runs do not detect, so the store does not touch them.
