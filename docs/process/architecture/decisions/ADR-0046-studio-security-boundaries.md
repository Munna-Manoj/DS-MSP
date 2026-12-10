# ADR-0046: Studio security boundaries and future hosted deployment

- **Status:** Accepted
- **Date:** 2026-12-10
- **Requirements:** FR-UI-003, FR-RIG-007, NFR-SEC-001
- **Component:** ARC-UI

## Context

Studio runs with the workstation user's filesystem and camera permissions. Calibration results
can originate elsewhere. A result's HTML, symlinks, embedded paths and saved configuration must
not silently acquire authority beyond the intended result or input boundary.

The current shared access token identifies one trusted instance user. It cannot distinguish
customers, assign ownership of a result, or isolate calibration jobs from one another.

## Decision

1. Keep the single-user local deployment model. Prefer loopback binding and SSH forwarding.
   A remote bind requires a token; explicitly empty tokens are invalid. Exchange URL tokens
   for an HTTP-only, same-site cookie through a redirect before serving content. Use Secure
   cookies when the request arrives over HTTPS.
2. Serve HTML reports with a Content-Security-Policy sandbox allowing scripts, but without
   same-origin privileges, network connections, forms or embedded frames. Escape text and
   script-embedded JSON in generated standalone reports as a separate defense.
3. Resolve final result-owned file paths under the result folder. Apply this to metadata,
   diagnostics, settings, job records and exports, including references embedded in metadata.
   Explicit capture inputs remain governed by the instance's readable roots or local
   unrestricted-input mode. This policy is not an operating-system sandbox or protection
   from concurrent filesystem changes by a process with write access.
4. Limit HTTP request bodies to 24 MiB before parsing, including streamed bodies. Retain the
   one-calibration-at-a-time queue. Native decoders and workers run as the workstation user.
5. Run automated security boundary tests on the supported desktop operating systems and
   scheduled dependency scans. Keep the security requirement linked to tests and the CI workflow.

## Consequences

External symlinks in result artifacts are rejected. Copy result artifacts into the result
folder when importing a capture; selecting external capture photos remains a separate action.
HTML report charts continue to work offline and in Studio, while served reports cannot call the
Studio API. Token links redirect once and should not be logged or shared.

A future hosted service needs a separate deployment design before implementation: individual
identities and revocable sessions; authorization on every result, file and job; per-user storage;
workers isolated from the web process and other users; CPU, memory, disk and queue quotas; TLS;
audit events, retention, backups and operational monitoring. Local unrestricted input access must
not become a hosted tenant capability. Tests must exercise two independent tenants and prove that
neither can read, modify or cancel the other's work.

The path and HTTP-policy modules provide explicit boundaries to reuse or replace in that design.
No multi-user hosting support or security certification is claimed by this decision.
