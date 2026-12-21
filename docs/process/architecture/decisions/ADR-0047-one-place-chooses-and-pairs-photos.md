# ADR-0047 — One place chooses the photos and pairs them across cameras

- **Status:** Accepted (recorded 2026-12-18)
- **Relates to:** ARC-DETECT, ARC-IO, ARC-RIG, ARC-UI, FR-IO-007, FR-RIG-025, FR-UI-019

## Context

Studio's checks and the rig calibration each listed photos by file extension, in separate code. Both
read the last number in a file name as the frame number. Two kinds of folder broke this:

- A camera that saves a raw or depth TIFF beside each photo. The detector cannot decode 32-bit
  pixels, yet these files were counted as photos and used up places in the samples of **Find the
  board** and **Measure my lenses**.
- Names that end in a random tag, such as `shot_4100_aa01.png`. The last digits of the tag were
  taken for a frame number, or the name was refused, although every camera carried the same shot
  number.

Pairing photos of different moments gives a wrong calibration that can still look plausible, so a
guess is worse than a refusal.

## Decision

`ds_msp/detect/photo_set.py` is the only code that chooses the photos of a rig and gives them frame
numbers. Every place that reads a camera folder calls it: Studio's checks, both rig detectors,
the run manifest, Studio's check whether saved detections can be reused, live replay and the
single-camera command. Its rules are:

1. **Judge a file by its content, not its extension.** A file the detector cannot decode is left
   out. A TIFF that decodes is a photo like any other.
2. **State what is left out**, with the reason and an example. Never move or change a file.
3. **Pair only by names:** `frame_pattern` if set, else the trailing frame number, else a part of
   the names that is exactly the same in the cameras (`ds_msp/io/frame_keys.py`). Never pair by
   place in the folder, by extension or by the nearest time.
4. **Refuse when the names do not settle it**, before any detection, and name the files.

Detection therefore depends on `ds_msp.io` for the name matcher. `components.csv` records the new
edge, and the import contracts still hold.

## Alternatives considered

- **Ignore TIFF files.** Rejected: many cameras save ordinary photos as TIFF.
- **Pair by the nearest timestamp.** Rejected: the right tolerance depends on the capture, and a
  wrong one pairs different moments without a sign.
- **Ask the user to clean the folder.** Rejected: the files are recognisable, and deleting raw data
  is a loss.

## Consequences

- Text, NumPy, Blender and other stray files can stay beside the photos.
- A PNG or JPEG is checked for its start and end only, because decoding every large file would take
  minutes. One with damaged pixels inside is counted at first; the run reports it when it does not
  decode.
- Hidden files, folders and broken links are skipped without a note.
- Matching names show that files belong to one moment. They do not show that the exposures were
  simultaneous, and they cannot show that a file holds the wrong picture. Check the fit, and a
  second capture.
- The folder chooser lists many folders at once, so it counts files with alike names together and
  reads three of them. One damaged photo among good ones is still counted there.
- The run manifest hashes the photos a run reads, and lists the other files of the camera folders
  with the reason they were left out. A file added beside the photos that cannot be read does not
  stop the reuse of saved detections.
- Live replay skips a photo that does not decode and says so, instead of stopping.

## Verification

`tests/rig/test_photo_set.py` covers stray files under random names, damaged files, TIFF photos,
unequal cameras, duplicates and names that must be refused. It also fails when another module in
`detect`, `rig`, `studio` or `calib` starts its own list of photo extensions. The manifest, the
reuse check, live replay and the single-camera command each have a test with stray files in
`tests/rig/test_provenance.py`, `tests/studio/test_capture.py`,
`tests/studio/test_live_sources.py` and `tests/calib/test_cli.py`. `tests/studio/test_lineup.py`
follows one capture from the Studio scan to the rig's detection.
