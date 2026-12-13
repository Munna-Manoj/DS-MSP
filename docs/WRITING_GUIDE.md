# Documentation writing guide

Write for the person trying to understand or use DS-MSP. A successful build proves that pages can be generated; it does not prove that a reader can follow them. Review the rendered page and the complete path to its prerequisites before considering a documentation change finished.

## Required review for every page

Open the published page directly, without the sidebar or a previous lesson. Apply these rules to introductions, captions, interactive controls and downloadable examples.

1. **Identify the subject before referring to it.** Name the camera, input, dataset or task in the opening. Give the decision or observation the reader will make. Avoid openings such as “This fisheye works” or “Use this page.” A reference page can begin with the operation and its required input.
2. **Give each sentence a job.** It must establish context, define a term, guide an action, interpret evidence or state a limit. Delete repeated summaries, audience labels and promises about what the page will explain.
3. **Explain a term where it first matters.** Describe the physical operation before introducing its technical name. Expand unfamiliar abbreviations. For an alternative model, explain what changes, when to use it and one limit. A link alone cannot teach the prerequisite.
4. **Separate prose from notation.** Put formulas and runnable code in their own blocks. Define frames, units, symbols and assumptions first. Follow each block with the expected result and how to interpret it.
5. **Show the evidence beside the question.** Identify the capture and label measured, fitted and simulated quantities. For a comparison, align both views, change one variable, mark the same object and state the visible consequence with units. A reader must be able to identify the change without guessing a color code. Provide a text equivalent and keyboard controls.
6. **Use a figure only where it answers the page’s question.** Never add a demonstration to satisfy a page count. Keep unrelated exercises off the path to the first result. Inspect the initial state and a failure case on desktop and phone. Label axes and coordinate frames in every 3D scene.
7. **Bound conclusions.** Report the inputs, method, retained observations, independent checks and limitations of comparisons. Separate a failed configuration from a limitation of the model. Keep private captures and identifiers out of the public site.

Before merging, run the navigation checks in the documentation tests. They catch mechanical violations. For each changed lesson, a reviewer must also be able to name the input, predict what a control changes and explain what the result permits them to conclude. Revise any page that fails that reading test.

### Read the lesson twice

On the first reading, follow one observation from the input to the decision. Before touching a control, predict what will change. After using it, name what stayed fixed and explain the result in ordinary language. If the explanation depends on a term introduced later, move its definition to the point of need.

On the second reading, ask another reviewer to start at the figure or example with no preceding context. Can they distinguish the measurement, the model estimate and the simulation? Have them reproduce one value, try a boundary case and state what the evidence leaves uncertain. Revise the prose and the figure together, then repeat the failed check.

For example, a fisheye photograph can contain a corner whose ray never meets a plane in front of the camera. A caption that says the corner disappeared leaves the reader guessing which representation lost it. Name the missing intersection and show that the measured pixel remains visible.

## Apply the GitBook documentation skills

Use the relevant skills from [GitBook's AI toolkit](https://www.gitbook.com/ai-toolkit) when editing documentation:

| Skill | Apply it to |
|---|---|
| [AI readability](https://github.com/GitbookIO/docs-skills/blob/main/skills/ai-readiness/SKILL.md) | Descriptions, openings, headings, independent sections, tables, literal values, and descriptive links |
| [Humanizer](https://github.com/GitbookIO/docs-skills/blob/main/skills/humanizer/SKILL.md) | Inflated claims, filler, excessive emphasis, repetitive prose, and unnatural wording |
| [Prerequisite gap checker](https://github.com/GitbookIO/docs-skills/blob/main/skills/prerequisite-gap-checker/SKILL.md) | Tools, working directories, input files, earlier steps, and expected end states |
| [SEO/AEO documentation](https://github.com/GitbookIO/docs-skills/blob/main/skills/seo-aeo-documentation/SKILL.md) | One clear intent per page, direct answers, terminology, qualification, and canonical links |

Read the actual skill instructions. Do not claim a GitBook score or certification from a local review. The AI-readability `SUMMARY.md` check is not applicable to this MkDocs site; check `mkdocs.yml` navigation instead.

Preserve literal code, commands, names, and supported facts during a prose-only edit. When a factual correction is needed, check the source or reproduce the result separately and record its evidence. Do not preserve a known error simply to keep a rewrite small.

## Give each page one job

A tutorial teaches a sequence. A how-to completes a task with known inputs. Reference documents an interface. Explanation develops the reasoning. The [book](learn/book.md) orders existing lessons; the [feature guide](learn/features.md) lets a working reader skip to the right task.

The root GitHub README is a visual front door. Preserve its thumbnail-based overview: a visitor should recognize the project and choose a task quickly. Long derivations, exhaustive API lists, and implementation history belong on linked pages.

## Organize around the reader's next action

Use four top-level navigation entries: Start here, Calibrate cameras, Build with Python, and Learn the concepts. A reader should not need to distinguish a tutorial from a how-to before finding the right page.

- **Calibrate cameras** takes a person from their equipment and board photos to a checked calibration and usable export. Explain Studio controls without assuming programming or geometry knowledge.
- **Build with Python** starts with working calls, then develops integration workflows and links the complete interface reference.
- **Learn the concepts** connects geometry, calibration, and optimization through definitions, examples, equations, and limits. Mark unfinished topics as planned, including the full sensor-fusion course.

Keep one canonical page for each topic and link to it from the other paths. Preserve existing URLs. Command and settings references belong beside the workflows that need them; Python module references belong beside integration material.

Use the bundled Source Sans 3 font and shared stylesheet. Keep paragraphs, code, captions, and tables readable at their normal size; never shrink text to make a dense page fit. Put optional full programs or alternate terminal instructions behind descriptive disclosures when the main explanation remains complete without them.

## Start with the reader's outcome

Use a short, specific title and an opening of at most two sentences that identifies the task and reader. Put a useful result image near the start of a visual lesson, with a caption that explains what to compare. Do not open with benchmark badges, a wall of prerequisites, or an unexplained command.

Each public page has a factual `description` in frontmatter, between 50 and 160 characters. Derive it from the content; do not make promises the page does not fulfill.

A tutorial normally proceeds through:

1. The result or concept the reader will understand.
2. Prerequisites and input preparation before the first action.
3. A complete small example or a clearly linked larger experiment.
4. Expected output and how to interpret success or failure.
5. The explanation needed to use the result correctly.
6. A small exercise and a specific next lesson.

Use this order when it helps. Do not force reference pages or mathematical arguments into a step template.

## Make prerequisites actionable

State Python or other runtime requirements and link installation. State when commands must run from a repository checkout; `pip install ds-msp` does not provide `docs_src` modules or repository scripts. Name the input files, their producer, and the directory where relative paths resolve.

Separate synthetic examples, bundled fixtures, downloaded datasets, user-supplied captures, and hardware-only steps. A tutorial must not require a large download before its first useful explanation unless the task itself requires that data.

Offer the correct starting point for each input: an existing camchain should not send a reader through a new calibration. Link a config-creation step before invoking that config. Start Studio before telling readers to click its controls.

## Keep examples executable and checkable

Small displayed Python programs live in `docs_src/` and are included with the existing macro:

```text
{* docs_src/learn/first_steps/tutorial_py310.py hl[10,11] *}
```

Every included program has a mirrored test in `tests/docs_src/`. It must run with synthetic data or committed fixtures, without a downloaded dataset. Tests check the behavior and displayed results. Use a Python-version suffix when the include mechanism would otherwise advertise an unsupported version.

For a larger external-data experiment, link the complete file in `examples/`, label excerpts, state the data setup, and explain which settings produced quoted results. Do not call an excerpt self-contained if its variables come from another block.

Show commands and output immediately. Use `bash` for a copyable command and `text` for its output, or the existing static `termy` wrapper for a command/output transcript. Do not animate typing. Label expected output separately from a historical recorded run.

## Explain the evidence without overstating it

A small round-trip residual checks numerical consistency on the tested inputs. It does not prove a function correct everywhere or show that a calibration matches a physical lens. A training residual is not independent validation. Keep the dataset, settings, units, and scope next to every measurement.

Do not call a model incapable based on one failed fit. Distinguish initialization, conditioning, coverage, and model mismatch using evidence. Do not promise an exact final digit across platforms when floating-point variation is expected.

For every new equation, define the symbols and explain the relationship. Use display math for a substantial relationship. Put optional algebra in a plain `<details markdown="1">` section or link its explanation page. Keep domain restrictions attached to the formula.

## Use consistent readable structure

Use logical heading levels: H2 for main sections, H3 for subsections. Headings name their subject or action. Add a sentence between a parent heading and its first subheading. Avoid clever headings that hide what the section answers.

Leave a blank line before every Markdown list and table. Check the HTML: a source file can look like a list while the rendered site shows one long paragraph. Use numbered lists for sequences and tables for comparable attributes; keep reasoning in connected paragraphs.

Tables need descriptive column headings, meaningful cells, and short entries. Use `None` or `Not applicable` when that is the actual value. Split a wide parameter or benchmark table by subject instead of shrinking its font.

Bold only a critical warning or the exact UI label a reader must find. Avoid decorative callouts, emoji, repeated summaries, and promotional language. Use the same term for the same object throughout a procedure.

Use the shared CSS. Check readable text, code, tables, focus outlines, and image captions in both themes and on a narrow screen. Scrolling within a code block or wide table is acceptable; page-level horizontal overflow is not.

## Keep figures and navigation reproducible

Repository-owned figures are published from `assets/` by `tools/docs_hooks.py`; pages link to their relative `assets/` path. This keeps one figure source and prevents an old version of a lesson from loading a newer image from GitHub `main`.

Use text captions and state essential labels and values outside the image. Figures should come from reproducible scripts or a documented application run. Studio screenshots should show the actual control and outcome. Do not rely on a moving animation as the only explanation.

Keep URLs stable when reorganizing the book. Update links when a section moves. Put planned chapters in the roadmap, not in the current reading sequence. Use `feature-coverage.csv` to connect major capabilities, source modules, learning material, task guides, and references.

## Review before publishing

- Read the page cold and follow its prerequisite links.
- Run relevant example tests and the strict documentation build.
- Inspect the actual first screen, code, figures, tables, and next-step links in a browser.
- Check the feature map, descriptions, and document inventory after additions or moves.
- Apply the GitBook skills and record unresolved issues without inventing a passing score.
- Complete the repository's traceability, lint, layering, hygiene, and publication review gates.

`tests/docs/test_docs_build.py` checks for collapsed lists in generated paragraphs and the presence of the first lesson's bundled figure. Those checks prevent known regressions; they do not replace editorial and visual review.

## Edit the reading experience, not only the formatting

An overview should help a reader choose. Group links by the question or task they answer; avoid a single list of every package or topic. A roadmap distinguishes available work, planned work, and deferred ideas, and links each available item to a usable destination. Keep benchmark details in the pages that explain their evidence.

Give each paragraph one idea. Separate context, action, and interpretation when they answer different questions. A short paragraph can still be confusing; splitting every sentence or placing every paragraph in a card does not supply a missing explanation.

Review a page's opening, one middle section, and its ending in the rendered site. A reader should be able to explain the page's purpose, recognize their current step, and find a useful next step. Record editorial review separately from inventory coverage and build success. Fix stale status claims when adding or finishing a lesson.
