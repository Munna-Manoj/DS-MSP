# AGENTS.md

DS-MSP is a Python library and set of command-line tools for calibrating fisheye and wide-angle
cameras (models kb, ds, eucm, ucm, radtan), single cameras and multi-camera rigs. The pip
package is `ds-msp`.

This file has two parts. The first is for people who use DS-MSP and want an assistant to run
tasks for them. The second is for people who change this repository.

## Using DS-MSP

Connect DS-MSP to the assistant once, from the installed package:

```bash
pip install "ds-msp[calib]"
ds-msp agent install all        # or: claude, codex, gemini
```

This registers the `ds-msp` MCP server (tools `inspect_photos`, `calibrate_rig`,
`calibrate_camera`, `job_status`, `read_result`, `convert_lens`, `export`, `lookup`) and
copies the skills of the installed release. Use the tools; use `lookup` for the Python API,
config keys, camera models and reason codes instead of reading the source.

Without the tools, each task has one skill file with exact commands and expected output, in
`ds_msp/agent/skills/<name>/SKILL.md` (Agent Skills format). Read the skill for the task and
follow it; do not read the source or the docs first.

| Task | Skill |
|---|---|
| Install DS-MSP and connect an assistant | `ds-msp-install` |
| Calibrate one camera from board photos | `ds-msp-calibrate-camera` |
| Calibrate a stereo pair | `ds-msp-stereo-pair` |
| Calibrate a rig, read the verdict, validate with a second capture | `ds-msp-rig` |
| Find intrinsics, extrinsics, uncertainty and the verdict in result files | `ds-msp-read-results` |
| Convert a lens to another model | `ds-msp-convert-lens` |
| Export a TI LDC mesh / an Isaac Sim lens LUT | `ds-msp-export-ldc` / `ds-msp-export-isaac-lut` |
| Load a camera, project and unproject in Python | `ds-msp-python-api` |
| PROCEED WITH CAUTION, DO NOT USE, or a failed run | `ds-msp-troubleshoot` |
| Learn how calibration and the camera models work | `ds-msp-learn` |

Rules for the assistant:

- Run the commands and quote the numbers they print. Do not guess a value or a flag.
- Ask the user for the board's squares across and down and the measured square size.
- Report the verdict (PROCEED, PROCEED WITH CAUTION, DO NOT USE) with the reasons, not only
  the pixel error. Name cameras by the user's folder names.

## Working on this repo

Contributor rules are in `CONTRIBUTING.md` and `docs/process/HANDBOOK.md` (process index).
Read them before changing code or docs. The mandatory gates, in short:

1. Link a requirement ID (`FR-` or `NFR-`) from `docs/process/srs/requirements/<AREA>.csv`. A new
   architectural decision needs a new ADR.
2. Tests at the right level, each marked `@pytest.mark.req("FR-...")`. A defect fix gets a
   regression test that fails before and passes after. A new model gets the contract suite
   and a `-m jac` gradient check.
3. Keep the layering: core, data, geometry and models stay NumPy-only (no cv2, no scipy).
4. Before committing run `ruff check .`, `lint-imports`,
   `python tools/check_traceability.py --check`, `python tools/check_tree_hygiene.py` and
   `python tools/check_docs_zone.py`. Run the full `pytest` before pushing.
5. Branch off `main` (`feat/`, `fix/`, `docs/`, `chore/`), use Conventional Commits, never
   commit to `main`.
6. Measure before you explain, and cite the paper or the file and line. Never claim a camera
   model "can't" do something without a measured residual under a correct initialization.
7. No secrets, absolute local paths or hostnames in tracked files.

## Documentation review

Read the required review in docs/WRITING_GUIDE.md before changing any page. Name the
input and decision before referring to them. Introduce unfamiliar concepts in plain
language. Remove sentences and figures that do not help the reader perform or check
the task. Run the navigation tests and review each changed lesson as a direct entry point.
No page needs an interactive figure unless it serves the lesson.

## Applied geometry tutorials

Apply these rules to DS-MSP lessons, examples and interactive documentation (NFR-DOCS-001,
NFR-DOCS-002). Start with an engineering decision and a real capture. Finish with a result
the reader can reproduce, inspect and use. Keep equations and code in separate blocks outside
explanatory sentences. Define symbols, frames, units and assumptions before using them.

- Use photographs paired with their actual calibration, target specifications and observations.
  Distinguish measurements, fitted quantities, chosen demo values and independent truth. A
  synthetic control can check the math after the real example.
- Explain each technical concept and mathematical step visually, including those in guides
  and API examples. Link a real annotated 2D observation to its calibrated 3D geometry and
  add a controlled simulation or rendering. Show what changes, what stays fixed and a
  numerical check. Map each equation term to the selected observation, frame and units.
  Label simulated changes and distinguish them from captured data and solver iterations.
  A shared scene must open at the relevant example for each concept.
- Every 3D visualization must show labeled X, Y and Z axes by default. Anchor each frame
  at its origin and orient it with the actual pose. Use red X, green Y and blue Z, state
  the coordinate convention and identify any inset. Verify axes after orbit, zoom and pose
  changes on desktop and mobile. A floor grid alone is insufficient.
- Teach rays with linked image and 3D views. Place a known board using its fitted pose and
  measured scale. Wrap the actual image on the ray surface. Never imply scene depth from a
  single bearing. Keep the physical camera, board and observations fixed when changing the
  representation. Show where a selected pixel goes and which samples leave the field of view.
- Prefer an inspectable control over a GIF. Show balance, planar, spherical and cylindrical
  remaps on the same capture. Identify experimental surfaces as such. Link to the existing
  Lens Play site for general model exploration instead of duplicating its animations.
- Teach PnP in the single-camera board view. Link measured pixels to fixed unprojected rays,
  the rigid board pose and reprojection residuals. Label deliberate offsets separately from
  solver estimates. Keep the stereo sweep focused on the synchronized pair.
- For monocular inference, demonstrate a fixed-resolution virtual crop, output intrinsics,
  orientation, depth convention and the inverse transform back to the source camera. Test
  the round trip. Separate resampling effects from changes in geometry.
- For stereo, use a synchronized TUM-VI pair and its actual extrinsics. Compare native and
  mixed-lens or cropped sphere sweeps. Expose costs, missing overlap and ambiguous matches.
  Link the camera images to an orbitable reconstruction. Let readers follow a measured
  match through unprojection, triangulation and reprojection, and propagate pixel and
  extrinsic errors into 3D. Distinguish sampled sensitivity
  from a statistical confidence interval or a guaranteed bound.
  Attribute data and record preprocessing. Never present a winning hypothesis as ground truth.
- Before release, verify numerical outputs against the library, exercise the controls and
  inspect desktop and mobile layouts. Check invariants when users change representations.
