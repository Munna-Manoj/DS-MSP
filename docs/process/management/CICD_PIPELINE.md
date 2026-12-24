# CI/CD Pipeline `[CICD]`

> The automated pipeline that enforces the quality gates and ships releases (ISO/IEC/IEEE 12207
> §6.3). Maps each GitHub Actions workflow to what it guards, and records how to keep this document in
> sync with the workflows.

## Test tiers (the design that keeps the PR gate fast)

Tests are split into three tiers by cost and purpose, so the per-PR gate stays **under 15 minutes**
while the expensive validation still runs — just not on the PR path:

| Tier | Marker | What | Where it runs | Budget |
|------|--------|------|---------------|--------|
| **fast** | *(default, `not slow`)* | unit + contract + Jacobian gradient-checks + **rig smoke** (small-fixture end-to-end) | **every PR / push** (`ci.yml`) | seconds-to-minutes; per-test `--timeout` |
| **slow** | `@pytest.mark.slow` | heavy synthetic statistical validation (multi-model × multi-seed sweeps, robustness sweeps, full-size bundle adjustment) | **nightly** (`nightly.yml`) | ≤ 60 min |
| **realdata** | `@pytest.mark.realdata` | validation against real datasets (TUM-VI, MC-Calib Blender); dataset-gated, self-skips without data | **nightly** when provisioned; manually dispatched and evidenced before a release-gated release | ≤ 30 min |

The rig tests are tiered in `tests/rig/conftest.py`: only the genuinely-heavy tests are marked `slow`
(listed explicitly there), everything else is a fast smoke test. This was a deliberate correction — the
suite used to blanket-mark **all** rig tests `slow`, which hid ~34 fast tests and left the rig pipeline
with no PR-time coverage while the slow job grew past the CI timeout.

**Structural guard against regressing this.** The fast tier runs under a per-test `--timeout`
(`ci.yml`): a `not slow` test that exceeds it *fails*, so a heavy full-BA test can never silently rejoin
the <15-min PR gate — it must be marked `slow` (→ nightly) or shrunk. A `--cov-fail-under` gate on the
same run keeps coverage from regressing.

## Workflows

The PR and Security workflows use `actions/setup-python@v6`, `actions/setup-node@v6`
and `actions/upload-artifact@v6`, which run on Node.js 24. This action runtime is separate
from the Node.js 22 environment selected for web builds and dependency audits.

### `ci.yml` — the PR / push gate (fast, < 15 min)

| Job | Steps | Guards |
|-----|-------|--------|
| `detect changes` | `dorny/paths-filter` → `code` output | routes docs-only changes around the test work (see below) |
| `lint + types + layering` | `ruff check .`; `lint-imports`; `mypy ds_msp/core` | code style; the layered architecture (NFR-ARCH-001/002); typed core |
| **`governance`** | `check_traceability.py --check` and `--write`; `check_tree_hygiene.py`; `check_docs_zone.py`; `check_doc_inventory.py --write`; `check_docs_src_coverage.py`; `check_packaging.py` | requirement↔test↔ADR traceability; no tracked local-only/leak content; top-level docs allowlist; source-backed tested examples; **docs never advertise a subpackage the wheel excludes**. Keeps the traceability matrix and the documentation inventory as the `governance-records-<commit>` artifact |
| `docs site build (mkdocs --strict)` | `pytest tests/docs/` | the published site builds with no broken link |
| `tests (py3.10/3.11/3.12)` | `pytest -m "not slow" --timeout=120 --cov=ds_msp --cov-fail-under=80` on the version matrix | the fast tier, parallelized; portability (NFR-PORT-001); the timeout + coverage budget guards |
| `studio interface build` | `tsc` + `vite` for Studio and the Pages site | the bundle `ds-msp studio` serves; runs only when `web/` or `ds_msp/studio/` changed |
| **`ci ok`** | waits for every job above | **the one check branch protection requires** (ADR-0053): fails if any job failed or was cancelled; a job skipped by its path filter counts as passed |

**Merge rule.** Branch protection on `main` requires `ci ok` and a branch that is up to date with
`main`. Because `ci ok` covers every job, adding, renaming or splitting a job needs no settings change.
The traceability matrix is generated, not committed, so updating a branch from `main` does not
conflict in it.

The **slow** and **realdata** tiers are **not** in this workflow — they run in `nightly.yml`. This is the
change that keeps the PR gate fast: the heavy synthetic suite (30+ min) no longer gates a merge.

The traceability, hygiene, and docs-structure checks use only the standard library. The packaging
check installs the project and imports each advertised entry point, because static inspection alone
cannot prove that the wheel's public commands resolve. The governance job always runs; a docs-only PR
is exactly when these contracts still matter.

**Concurrency.** `concurrency: { group: ci-<workflow>-<ref>, cancel-in-progress: true }`, so a second
push to a PR cancels the superseded run instead of paying for both.

**Path filtering (docs-only changes).** The `detect changes` job decides whether the diff touches code
(`ds_msp/`, `tests/`, `scripts/`, `tools/`, `configs/`, `examples/`, `benchmarks/`, build files, or any
workflow). On a **docs-only** change the `lint`/`tests` job *steps* are gated off (the required jobs still
report green in seconds), while `governance` always runs in full. If the diff cannot be determined, the
filter defaults to running everything.

### `nightly.yml` — the heavy validation (scheduled + on-demand, not on PRs)

Runs daily (`cron: 0 6 * * *`) and via `workflow_dispatch`:

| Job | Runs | Purpose |
|-----|------|---------|
| `slow synthetic suite` (3-shard matrix) | `pytest -m "slow" --timeout=1200` | the full multi-model × multi-seed rig statistical validation; ≤ 60 min per shard |
| `fast tier + coverage (matrix)` | `pytest -m "not slow" --cov` on 3.10/3.11/3.12 | daily portability + coverage snapshot |
| `real-data dataset available?` | looks for the `DSMSP_*_DIR` folders on the runner | when none exists, marks the run "not run" with a warning and skips the job below; a manual dispatch with `require_realdata=true` fails instead |
| `real-data validation (dataset-gated)` | Python 3.10 reference environment; `pytest -m "realdata"` | runs only where a dataset exists, and fails unless at least one test executed. Hosted runners hold no dataset, so on them this job shows as skipped, never as passed (ADR-0053) |

The slow synthetic shards are serial at the pytest level but internally parallel: rig calibration
tests exercise the production `ProcessPoolExecutor` path. Running those cases through an additional
xdist pool would multiply the per-calibration worker pools and starve them. The two statistical test
modules run in dedicated hosted jobs; a catch-all shard selects every other current or future slow
test. A POSIX signal timeout preserves the 1,200-second per-test cap without starting a watchdog
thread before the calibration workers fork.

### `security.yml` — pull requests, main, weekly and manual

The Studio boundary job runs authentication, result-file, browser-policy and request-size
regressions on Linux, macOS and Windows with Python 3.12. The dependency job audits the installed
Python runtime and the complete web lockfile, and fails on high-severity Bandit findings.
Audit JSON is retained as a workflow artifact, including when a check fails. A scheduled run
checks for newly published dependency advisories even when the source has not changed.

**Runner availability.** A job with no executed steps and an annotation saying that a hosted
runner could not acquire it failed during provisioning. Check GitHub's runner-capacity notice
and rerun the failed job when capacity returns. Increasing test timeouts does not resolve this
queue failure. When steps did execute, inspect their logs before classifying the failure.

These checks complement the existing test matrix. They do not certify multi-user hosting,
native decoder safety, or production infrastructure settings.

### `release.yml` — on push to `main`

`release-please` maintains a release PR (version bump + `CHANGELOG.md` from Conventional Commits).
Merging it cuts the tag + GitHub Release and triggers the PyPI publish via **Trusted Publishing
(OIDC)** — no stored token (CON-07, ADR-0006). A separate job attaches the traceability matrix built
from the release tag to the GitHub Release (ADR-0053). See [`RELEASING.md`](../../../RELEASING.md).

### `deploy-pages.yml`

Builds and publishes the documentation site.

## The release gate

The policy (ADR-0006): a release involving any requirement whose registry row (`docs/process/srs/requirements/<AREA>.csv`) has
`release_gated=yes` requires both `tools/check_traceability.py --release` to pass **and** its linked
`realdata` tests to execute and pass against real datasets. `realdata` tests are dataset-gated and
skipped in ordinary PR CI to keep PRs fast.

Status: the structural `--release` check and the scheduled/on-demand `nightly.yml` real-data runner
are wired. A manual dispatch with `require_realdata=true` also runs
`tools/require_tests_executed.py`, so missing datasets/all-skipped tests fail and cannot be retained
as release evidence. `release.yml` does not yet consume that prior workflow result automatically;
until that remaining RSK-07 dependency is wired, the maintainer must retain the required dispatch's
green URL before merging a release PR that contains release-gated work.

## Lifecycle mapping (ISO/IEC/IEEE 12207)

```
requirement (§6.4.1)  →  design / ADR (§6.4.3, 42010)  →  branch (§6.3.2)
   →  implement (§6.4.4: ruff / mypy / import-linter + independence)
   →  verify-synthetic (§6.4.6: pytest, -m jac, contract, integration)
   →  validate-real-data (§6.4.9: realdata tests/scripts)
   →  review (§6.3.7: CODEOWNERS)  →  release (§6.4.10: release-please + OIDC)
```

## Keeping this document current

This file is **descriptive of the workflows**, which are authoritative. When a workflow changes:

1. Update the matching row/section here in the same PR.
2. If a new gate is added, add it to the [Definition of Done](../quality/DEFINITION_OF_DONE.md) and the
   PR template.
3. If a gate enforces a requirement, ensure that requirement's `verify_method` points at the workflow
   or test, so traceability stays complete.
