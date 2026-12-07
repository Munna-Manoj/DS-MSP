# AGENTS.md

DS-MSP is a Python library and set of command-line tools for calibrating fisheye and wide-angle
cameras (models kb, ds, eucm, ucm, radtan), single cameras and multi-camera rigs. The pip
package is `ds-msp`.

This file has two parts. The first is for people who use DS-MSP and want an assistant to run
tasks for them. The second is for people who change this repository.

## Using DS-MSP

Each task has one skill file with exact commands and expected output. Read the skill for the
task and follow it. Do not read the source or the docs first. Each file is plain Markdown with
YAML front matter (the Agent Skills format), so any assistant can load it.

If you are working outside a clone, fetch a skill from
`https://raw.githubusercontent.com/Munna-Manoj/DS-MSP/main/skills/<name>/SKILL.md`.
A short index of the docs for models that read `llms.txt` is at
`https://munna-manoj.github.io/DS-MSP/llms.txt`.

| Task | Skill |
|---|---|
| Install DS-MSP (core, `[calib]`, `[ui]`) | `skills/ds-msp-install/SKILL.md` |
| Calibrate one camera from a folder of board photos (CLI and Studio) | `skills/ds-msp-calibrate-camera/SKILL.md` |
| Calibrate a stereo pair | `skills/ds-msp-stereo-pair/SKILL.md` |
| Calibrate a rig of 3 or more cameras, read the verdict, validate with a second capture | `skills/ds-msp-rig/SKILL.md` |
| Find intrinsics, extrinsics, uncertainty and the verdict in the result files | `skills/ds-msp-read-results/SKILL.md` |
| Convert a lens to another model (`.dsl`, `lens.png`, `--qr`) | `skills/ds-msp-convert-lens/SKILL.md` |
| Export a TI LDC mesh | `skills/ds-msp-export-ldc/SKILL.md` |
| Export an Isaac Sim lens LUT | `skills/ds-msp-export-isaac-lut/SKILL.md` |
| Load a camera, project and unproject points in Python | `skills/ds-msp-python-api/SKILL.md` |
| A run says PROCEED WITH CAUTION or DO NOT USE, or fails | `skills/ds-msp-troubleshoot/SKILL.md` |

Rules for the assistant:

- Run the commands and quote the numbers they print. Do not guess a value or a flag.
- Ask the user for what a skill lists under "Inputs". The board size and the square size must
  match the printed board.
- Report the verdict (PROCEED, PROCEED WITH CAUTION, DO NOT USE) with the reasons, not only
  the pixel error.

## Working on this repo

Contributor rules are in `CLAUDE.md` (working principles) and `docs/process/HANDBOOK.md`
(process index). Read them before changing code or docs. The mandatory gates, in short:

1. Link a requirement ID (`FR-` or `NFR-`) from `docs/process/srs/requirements.csv`. A new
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
