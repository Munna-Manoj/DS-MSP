# Documentation inventory

`documentation-inventory.csv` records every Git-indexed Markdown,
reStructuredText, text, AsciiDoc, CSV, PDF, notebook, citation, and license document in the
repository. It excludes itself. Images and source code are not document rows.

Each row records the relative path, first heading, intended audience, publication and navigation
status, word and heading counts, runnable-example includes, and a SHA-256 content hash.
Counts are structural indicators, not a claim that a page has passed editorial review.

## Update the inventory

After editing documentation, stage any new document paths and run:

```console
python tools/check_doc_inventory.py --write
python tools/check_doc_inventory.py
```

CI regenerates the inventory from every checked-out commit and retains it, with the
traceability matrix, as the `governance-records-<commit>` workflow artifact. The CSV is
generated, not committed, so automated changelog updates do not require a separate inventory commit. The second local
command above detects edits made since the last generation. Untracked local notes are
deliberately excluded. To include a new document before committing,
use `git add --intent-to-add path/to/document.md`.

## Use the columns

- `published=yes`: a file is inside `docs/` and outside the explicit `exclude_docs` paths in
  `mkdocs.yml`. Non-Markdown files can be downloadable assets without a rendered page.
- `in_navigation=yes`: the Markdown page is an explicit destination in `mkdocs.yml`.
- `audience`: reader, contributor, assistant, dataset user, or registry. This is a routing label
  derived from the file location; it does not certify technical accuracy.
- `source_examples`: the count of `docs_src` includes in the document. The separate
  `check_docs_src_coverage.py` gate checks their existence and mirrored tests.
- `sha256`: use this to see whether a document changed since a previous inventory.

Review a reader page without a navigation entry deliberately: it may be a linked companion,
or it may need a place in the learning path. Keep historical comparisons labeled as historical
and separate their findings from instructions for the current release.

## Feature coverage

`feature-coverage.csv` connects major capabilities to their implementation, learning material,
task guide, and reference. `tests/docs/test_feature_coverage.py` checks every top-level package,
root API implementation module, and installed console command has a mapped destination in
navigation. This is a coverage check, not an editorial quality score or exhaustive verification
of every function, argument, and use case.

When adding a capability, update the map and the public [feature guide](../../learn/features.md).
Review the linked material with the GitBook skills in [the writing guide](../../WRITING_GUIDE.md),
including a cold-reader prerequisite check and a browser inspection of the rendered page.
