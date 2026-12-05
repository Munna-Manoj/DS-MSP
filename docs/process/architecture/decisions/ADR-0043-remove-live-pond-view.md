# ADR-0043 — Remove the live 3D view of a rig calibration

- **Status:** Accepted (recorded 2026-12-03)
- **Deciders:** maintainer
- **Relates to:** ARC-RIG, FR-RIG-014, FR-RIG-018, FR-RIG-033; ADR-0011, ADR-0013, ADR-0035
- **Retires:** FR-RIG-009, FR-RIG-010, FR-RIG-011, FR-RIG-012, FR-RIG-013

## Context

Every rig calibration opened a browser tab by default (`ds_msp/rig/web3d.py`,
`WebLive3DAnimator`, 1671 lines). It served a Three.js animation from a local HTTP server: the
cameras drawn as fish and other sea creatures in a pond, rising as their reprojection error fell,
with a finale and a "digital twin" replay of the board poses.

- It did not change the calibration. Its only inputs were the solver's progress callbacks.
- Its outputs were not kept. The animation ended with the process.
- What a user needs from a run is already written down: terminal progress (`verbose`), the
  `--progress-file` log (FR-RIG-033), the HTML report, and the calibration decision.
- It was the default, so headless runs, CI and the Studio job runner each had to turn it off
  (`webviewer: false`, `--no-webviewer`).
- It carried its own regressions: a crash after the multi-object merge (ADR-0011), and a
  depth rule for gross outliers (ADR-0013).

Its recorded replay in the docs was removed earlier.

## Decision

1. Delete `ds_msp/rig/web3d.py` and `tests/rig/test_web3d.py`.
2. The rig pipeline still calls one progress receiver (`on_iter`, `bind_scene`, `set_stage`,
   `detect_progress`, `save_progress`, `finish`). With `--progress-file` it is
   `progress.ProgressLog`, which now wraps nothing. Without it, it is the new
   `progress.NullProgress`, whose hooks do nothing. Terminal progress does not go through
   either, so `verbose` output is unchanged.
3. The `webviewer` config key and the `--no-webviewer` flag stay accepted for one release and
   do nothing.
   - An explicit `webviewer: true`, or `--no-webviewer`, prints one `FutureWarning`: "the live
     3D view was removed; this setting is ignored". `FutureWarning` is shown by default; a
     `DeprecationWarning` raised from library code is not.
   - The default (key absent) and `webviewer: false` print nothing.
   - The `webviewer` extra in `pyproject.toml` stays, empty, so existing install commands work.
4. Requirements FR-RIG-009 to FR-RIG-013 described only the live view. They are deleted from
   `requirements.csv`, because a requirement's status is `implemented` or `planned` and there
   is no retired status. Their IDs are not reused. FR-RIG-014 now states the deprecation.
   FR-RIG-018 loses its live-view clause.

## Consequences

**Positive**

- A calibration no longer opens a browser tab or a local HTTP server by default.
- 1671 lines of library code and their tests are gone, with the Three.js page they served.
- No run has to turn the view off.

**Negative / costs**

- There is no live picture of a running calibration. `--progress-file` and Studio's job view
  report progress; the HTML report shows the result.
- Scripts and the Studio job runner that pass `--no-webviewer` now print one warning per run
  until they stop passing it.
- The `webviewer` key, flag and extra are to be removed in a later release. That will be a
  breaking change for configs that still set the key.
- Earlier ADRs (ADR-0011, ADR-0013, ADR-0031, ADR-0035) mention `web3d.py`, the pond replay or
  the live view. They are left unchanged as history.
