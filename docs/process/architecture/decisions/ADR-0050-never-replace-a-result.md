# ADR-0050: A result is never replaced, and photos already calibrated show that result

- **Status:** Accepted
- **Date:** 2026-12-23
- **Requirements:** FR-RIG-044, FR-CALIB-007, FR-UI-008, FR-AGENT-001
- **Component:** ARC-RIG

## Context

A rig or camera run wrote its files into `save_path` whatever the folder held. Run twice into
one folder, the second run replaced the first result without a word, and a refused run
next to an accepted result left files of two runs in one folder. The assistant tools
(ADR-0049) and Studio already chose a new folder for each run, but the command line and the
Python API did not.

A user also calibrates the same photos again without knowing it: from Studio and then from a
terminal, from a copy of the capture, or after a restart. Each time the run took the full
time and gave the same files. The run manifest records a hash of every photo a run read
(IFC-11), so the same photos can be recognised by their content.

## Decision

1. Before any work, every calibration entry checks its output folder: the rig command line,
   `calibrate_from_config`, `calibrate_scenario`, `ds-msp-calibrate`, Studio and the
   assistant tools. A folder that holds a file of a result (the list is per kind in
   `ds_msp/io/results_ledger.py`) is refused with `ResultExists`. The message names the
   files found and a free folder next to it (`out-2`, `out-3`…). Nothing is written. There is
   no option to overwrite. Inputs in the folder, such as the settings file Studio writes,
   do not count as a result.
2. A finished run is recorded in a ledger, one JSON file per key in the user's data folder
   (`DS_MSP_LEDGER` moves it, `off` turns it off), and in `capture_key.json` in the result
   folder. The key is a SHA-256 over the kind of run, the DS-MSP release, each camera's
   photos as (file name, content hash) pairs in camera order, and the settings. In the
   settings, a path to an existing file is replaced by the file's content hash. The output
   folder, the photo folder and display options are left out. The same photos copied to
   another folder therefore give the same key, and a changed photo, setting, input file or
   release gives another.
3. Before a run, the key is looked up. When a recorded result is still in its folder and that
   folder's `capture_key.json` still holds the key, the run prints when it was made, where it
   is and its decision, and exits with that decision's exit code. Nothing runs and no folder
   is made. Studio answers 409 with the result and offers **Open the result** and
   **Calibrate again**; the assistant tools return `state: already_calibrated`. `--again`
   (Studio's `again`, the tools' `again`) calibrates anyway, into a folder that holds no
   result. A repeat from Studio and `tools/replay_rig_manifest.py` pass `--again`, because
   they exist to calibrate again.
4. A ledger that cannot be read or written never fails a run: the result is on disk either
   way, and the next run calibrates.

## Consequences

Measured on the public MC-Calib Stereo_Fisheye sequence with the README's two-camera config,
on one machine:

| Run | Exit | Time |
|---|---|---|
| First run | 2 | 11.1 s |
| Again into the same folder | 1, refused, names `out-2` | 0.55 s |
| Into a new folder | 2, already calibrated, no folder made | 0.78 s |
| A copy of the photos in another folder | 2, already calibrated | not timed |
| Another camera model (`ds`) | 3, calibrated | not timed |
| `--again` into a new folder | 2 | 9.7 s, `calibrated_cameras_data.yml` byte-identical |

Scripts that ran twice into one folder now stop with exit 1 and must name a new folder per
run. A script that reads the exit code of an already-calibrated run reads the earlier
decision, as a run would give it. The test suite turns the ledger off (`tests/conftest.py`),
so tests that calibrate the same data twice are not answered from a ledger. The tests that
check the ledger turn it on in a folder of their own.

Only runs from a config (`--config`), `ds-msp-calibrate`, Studio and the assistant tools are
recorded; the `scenario` and `keypoints` forms of the rig command line and the Python API
refuse a held folder but do not look up or record a key.
