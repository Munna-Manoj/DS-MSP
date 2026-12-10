# Security Policy

## Supported versions

The latest released minor of DS-MSP on PyPI receives security fixes. Pre-release/`main` is fixed
directly.

## Reporting a vulnerability

**Please do not open a public issue for security problems.** Report privately via GitHub Security
Advisories:

➡️ https://github.com/Munna-Manoj/DS-MSP/security/advisories/new

Include, where possible: affected version, a minimal reproduction (inputs/seed), the impact, and any
suggested fix. You can expect an acknowledgement and, once triaged, a coordinated fix and disclosure.

## Scope

DS-MSP includes a numerical library, file converters, and the optional Studio web server.
The relevant classes of issue include:

- Vulnerabilities in how the library **parses external files** (the IO adapters: Kalibr, COLMAP,
  nerfstudio, MC-Calib) — e.g. unsafe deserialization of untrusted input.
- Studio authentication, browser isolation, filesystem boundaries, and job execution.
- Vulnerabilities introduced via a **third-party dependency** (numpy, opencv, scipy, pyyaml) —
  tracked as risk RSK-08.

Loading untrusted calibration/reconstruction files should be treated with the same caution as any
untrusted input; prefer the safe-loading paths the library provides.

## Handling

A confirmed vulnerability is tracked as an S1/S2 defect
(`docs/process/management/ISSUE_DEFECT_PROCESS.md`), fixed with a regression test, and shipped as a
patch release via the standard release path (`docs/process/management/CHANGE_RELEASE_MGMT.md`).

## Studio deployment model

Studio is supported as a single-user workstation tool. Its token grants access to the whole
instance; it is not a multi-user authorization system. Keep the default loopback binding and
use an SSH tunnel for remote viewing. Run Studio without administrator privileges and use
`--only-roots` or `--read-only` when the task permits it. Use a maintained Python release.

Reports are sandboxed when served by Studio. Result-owned files must stay inside their result
folder after resolving symlinks; external capture inputs follow the selected root policy. Repeated jobs validate the configuration
and overrides they execute, including second-capture inputs. Custom camera output names must
be filenames without directory components.
These checks do not protect against another process concurrently replacing files in directories
that it can write. Native input parsers and calibration workers are not operating-system
sandboxes. See the [Studio security guide](docs/studio-tutorial/reference.md#security).

A shared hosted service is not supported yet. It requires independent user identities,
per-user authorization and storage, isolated workers, resource quotas, session expiry and
revocation, TLS, and operational monitoring before deployment.

## Automated checks

The Security workflow runs boundary regressions on Linux, macOS and Windows, checks installed
Python dependencies with pip-audit, audits the web lockfile, and scans Python source with Bandit.
It also runs weekly to detect newly published advisories. A clean scan is not a security
certification; findings still require review and appropriate regression tests.
