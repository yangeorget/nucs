---
name: open-pull-request
description: Takes a complex change of NuCS from a branch to a pull request ready for review — the branch and its base, the checks, the push, the PR body, the CI, a code review and the hand-over. Use when a change is a complex feature or a step of a plan, when asked to open a PR, when deciding whether a change needs a branch and a PR or only a commit, or when writing an entry in CHANGELOG.md.
---

# Open pull request

This skill says **how** to open a pull request. It does not give the permission to push: follow the rules of your
user about when to push and when to ask.

## 1. Decide if the change needs a PR

- **A PR:** a complex feature, a change with more than one commit, or a step of a plan (for example a step of
  `design/proposals/lcg.md`, 7.0).
- **A commit only:** a small change, such as a rename, a fix of a few lines, or a move of code in one module. Commit it
  when your user asks.

## 2. Make the branch from the right base

- A change for all of NuCS: from an up-to-date `main` (`git fetch origin`, then
  `git checkout -b <branch> origin/main`).
- A step of a feature that has its own branch (stacked PRs): from that feature branch, with a name that shows the
  step, for example `lcg-step7` from `lcg`. The PR goes into the feature branch, and the feature branch has its own
  draft PR into `main`.

Before the first push, check that the base runs CI on pull requests: `.github/workflows/test.yml` must trigger on
`pull_request` for that base. If it does not, the PR gets no CI until it reaches `main`.

## 3. Check before the push

- `check-style` passes. The pre-commit hook also runs it.
- `run-tests`: the whole suite passes with the JIT. Let CI run the suite without the JIT, except for the paths that the
  JIT hides.
- A new test fails when the change is broken: break the rule that it guards, run it, and restore the code.
- `CHANGELOG.md` has an entry for the change, when it needs one (see [Changelog entry](#changelog-entry)).
- The documents agree with the change (see [Documents to update](#documents-to-update)).
- When the change can change the search (a solver, a propagator, the heuristics), compare the counters on the examples
  with those of the base. When it touches the hot path, measure the speed against the base with the
  `measure-speed` skill.

## 4. Push and open the PR

```bash
git push -u origin <branch>
gh pr create --base <base> --head <branch> --title "<title>" --body-file -
```

Write the title and the body in Simplified Technical English. The body has these sections, and leaves out a section
that has nothing to say:

- **Change**: what changes, and why.
- **Behavior**: what a user sees, or "no change", and why.
- **Tests**: what was run, and the results.
- **Speed**: the ratios against the base, with the number of runs.
- **Departures from the design**: each place where the code is different from the design document, and why.

End the body with the attribution line that your environment gives for pull requests.

## 5. Wait for the CI

```bash
gh pr checks <number> --watch
```

If a check fails, read its log (`gh run view <run-id> --log-failed`), fix the cause with a new commit, and push again.

## 6. Review the code

For each step of a complex feature, when the CI passes, run `/code-review medium --comment`. Use `high` for code that
keeps a solver invariant: soundness, idempotence, or a trail that must stay in step with the state. The findings go on
the lines of the PR. Fix each confirmed finding with a new commit. Skip this step for a small PR or a PR of
documentation only. A PR that rewrites many comments or docstrings is not "documentation only" here: run the review.
A shorter sentence can change a technical meaning, and no test sees it. The AST checks of #307 proved that no code
changed, but they could not see a wrong statement.

## 7. Hand the PR over

Tell your user the number and the link of the PR, the CI result, and the findings of the review with what was done for
each.

## Documents to update

`design/README.md`, [Where a text goes](../../../design/README.md#where-a-text-goes), gives the four levels of
documents and the rule that separates them. Update the documents in the same pull request as the code:

- **The change modifies how a mechanism works:** its technical document in `design/`. Describe the new state only, not
  the way to it.
- **A part appears, goes away or moves** (a module, a package, a step of a solve loop): `ARCHITECTURE.md`.
- **A measurement decided something:** an entry in `design/experiments.md`, with the date, the result and the numbers
  ([How to add an entry](../../../design/experiments.md#how-to-add-an-entry)). A negative result with no code gets an
  entry too.
- **The change is a step of a proposal:** the proposal. When the last step is done or the rest is rejected, set its
  status, in the document and in the index of `design/README.md`, and move what stays true to a technical document.
- **A user of NuCS can see the change:** the user documentation in `docs/`, and the changelog entry below.

When a document moves, or a title or a section number changes, run `pytest tests/test_documents.py`: it lists the dead
references of the code, the tests, the skills and the documents. It does not see a section number without the name of
its document (the numbers that `design/proposals/lcg.md` uses for its own sections), nor a step or a rule by its
number: search for these.

## Changelog entry

Write the entry in the same commit as the change, under `## Unreleased`. Write it in Simplified Technical English.
The `release` skill reads this section to decide the level of the next release, so an entry that is missing or
vague gives the wrong level.

- **Which changes need an entry.** Each change that a user of NuCS can see: a new or changed API, a new propagator or
  FlatZinc builtin, a fix, a change of speed or of pruning, a new script under `scripts/`. A change of skills,
  documents, tests or internal code with no visible effect needs no entry.
- **The heading.** Add the entry under the heading that applies, and add the heading when `## Unreleased` does not
  have it yet: `### Added`, `### Removed`, `### Changed` or `### Fixed`. Never change the section of a released
  version.
- **The form.** One bullet. It starts with a sentence in bold that says the change, then tells why, and what a user
  must do. Use the names of the code in backquotes.
- **`### Removed`**: a documented extension point that goes away makes the next release a major. Give what replaces
  it.
- **`### Changed`**: start with `Breaking:` when a program that worked can stop working, and tell what to change.
  For a change of speed, give the model, the ratio and the times before and after (`design/benchmarking.md`).
- **`### Fixed`**: give what a user saw, a small example, the cause, and the fix. Say how the bug was found when the
  tests did not find it.

When one change has entries under two headings, refer from one to the other: `(see "Changed")`.

## Rules

- Never push to `main`, and never merge a PR: the maintainer merges. The only exception is the release commit of a
  release that your user asked for (the `release` skill).
- Never force-push a branch under review. After a review comment, push new commits to the same branch: the comments
  then stay on the right lines.
- Do not push to a feature branch while its CI runs, unless your user asks: the push starts the run again.
- When a PR is merged into a feature branch, pull that branch before you make the next step from it.
