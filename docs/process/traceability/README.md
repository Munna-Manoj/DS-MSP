# Traceability matrix

The matrix links every requirement (FR/NFR) to the tests that verify it. It is generated from the
requirement files in [`../srs/requirements/`](../srs/requirements/) and the
`@pytest.mark.req(...)` markers in `tests/`, and it is not committed (ADR-0053).

Get it in one of three ways:

- **For a commit or pull request:** download the `governance-records-<commit>` artifact of its CI run.
- **For a release:** download `TRACEABILITY.md` from the GitHub Release.
- **On your computer:** run `python tools/check_traceability.py --write`. It writes
  `TRACEABILITY.md` in this folder, where git ignores it.
