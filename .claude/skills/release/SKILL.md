---
name: release
description: Cuts a NuCS release — decides the level (major, minor or patch) under NuCS's own rule, sets the version in pyproject.toml and the changelog, commits, tags, and creates the GitHub release that publishes to PyPI and Docker Hub. Use when asked to bump the version, to judge whether the pending changes are a major, a minor or a patch, to tag a version, or to cut or publish a release.
---

# Release

A release has two parts. Steps 1 and 2 only edit files. Steps 3 to 7 commit, tag and publish.

- When your user asks only to bump the version or to judge the level, do steps 1 and 2, leave the diff unstaged, and
  stop.
- When your user asks for a release, do steps 1 to 5, then stop and ask before step 6. Step 6 publishes to PyPI and
  Docker Hub, and PyPI refuses a second upload of a version: you cannot undo it.

## 1. Decide the level

The `CHANGELOG.md` preamble gives the rule, which is stricter than the rule of semver.org: a major bump means that
the extension points documented in the docs changed shape. The `## Unreleased` section is the evidence. Read it; do
not compare with the last tag. Take the highest level that one entry needs:

- **major**: a documented extension point changed shape or was removed. Examples: the signature of a consistency
  algorithm, of a heuristic or of a public method of `Problem`; the functions that a propagator module must export.
  "Documented" means that it is under `docs/source/`. The internals of a propagator are not.
- **minor**: something new, and each existing program still works. Examples: a new propagator and its `ALG_*`, a new
  FlatZinc builtin, a new heuristic or solver option, a new optional parameter.
- **patch**: nothing new to call and nothing to learn again. Examples: a bug fix, stronger pruning, speed, a
  dependency pin.

Two frequent cases:

- Stronger pruning, or entailment that a propagator did not report before, is a **patch**: it changes the time of a
  solve, not its answer. A change to the solutions that come back is a bug fix, so also a patch.
- A new `ALG_*` is a **minor**, also when it only replaces a decomposition that MiniZinc posted before: the constant
  is now part of the public API.

When two levels are possible, take the higher one. An unnecessary major costs a version number; a missed major lets
the program of a user break with no warning. Before you edit, say the level and the entry that sets it.

## 2. Edit the files

- `pyproject.toml`: `version = "X.Y.Z"`, with the lower fields set to 0 (16.3.1 becomes 17.0.0 for a major, 16.4.0
  for a minor). `docs/source/conf.py` reads it.
- `nucs/fzn/share/nucs.msc`: it has a copy of the version, which MiniZinc shows. Do not edit it: after the change of
  `pyproject.toml`, run the function that copies the version, then the test that compares the two. The CI is too late
  to find an error: it runs after the push of the release commit.

  ```bash
  python -c "from nucs.fzn.register import sync_template_msc; sync_template_msc()"
  pytest tests/fzn/test_register.py -q
  ```
- `CHANGELOG.md`: rename `## Unreleased` to `## X.Y.Z`, and add a new empty `## Unreleased` above it. The headings
  have no date; the tag records it.
- `README.md`: the line that points to the changelog lists the releases that have a migration note. Add this release
  only when its section has a `### Migrating from ...` heading.
- Make sure that no other file has the old number:
  `grep -rn '<old version>' --exclude-dir={.git,build,dist,docs/output} .`

## 3. Commit

```bash
git add pyproject.toml nucs/fzn/share/nucs.msc CHANGELOG.md README.md
git commit   # subject "release X.Y.Z"; the body gives the level and the entry that sets it
```

Put no other change in this commit: the tag names it, and a revert of the release must not remove other work.

## 4. Tag the release commit, and push the tag before the release exists

The release commit goes directly on `main`. This is the only push to `main`, and you do it only when your user asked
for the release. The rule of `open-pull-request` ("never push to `main`") applies to all other changes.

Push the tag before you create the release. When the tag does not exist, GitHub makes it at the tip of `main` at the
time of the click, not at the release commit: `v16.0.0` points 111 commits after its release commit, and PyPI 16.0.0
contains them.

```bash
git push origin main
git tag vX.Y.Z <release commit>   # lightweight, as every NuCS tag; give the commit, not HEAD
git push origin vX.Y.Z
git ls-remote --tags origin | grep vX.Y.Z      # points to the release commit
git show vX.Y.Z:pyproject.toml | sed -n '3p'   # shows version = "X.Y.Z"
```

## 5. Write the notes from the changelog

The notes are the section of the version, with no change. A new summary would say something different from the
repository.

```bash
{ sed -n '/^## X\.Y\.Z$/,/^## /p' CHANGELOG.md | sed '1d;$d'   # escape the dots: 17\.0\.0
  echo '**Full Changelog**: https://github.com/yangeorget/nucs/compare/vPREV...vX.Y.Z'
} > <scratch>/notes.md
```

- Do not use the awk notation for a field (a dollar sign and a digit). When the skill gets the version as its
  argument, the loader replaces that token with the version, and the command then finds nothing.
- Read the file. It must start at the first line of the section and stop before the heading of the previous version.
  `--notes-file` replaces the body of the release, so the compare link is there only because the command adds it.

## 6. Create the release: this step publishes

Ask your user before this step, also during a release that they asked for. Give the notes when you create the
release: the release of 16.1.0 was created with an empty body, and it kept it.

- **With `gh`** (`gh auth status` must show `yangeorget`; `! gh auth login` from your user restores it):

  ```bash
  gh release create vX.Y.Z --title "X.Y.Z" --notes-file <scratch>/notes.md --verify-tag
  ```

  `--verify-tag` stops the command when the tag does not exist, so that it does not make a tag at the wrong commit.
- **Your user, in the GitHub UI**: *Draft a new release*, choose the **existing** tag `vX.Y.Z`, title `X.Y.Z`, paste
  `<scratch>/notes.md`. The *target* can stay on `main`: GitHub does not move a tag that exists.

To repair the notes after the release, use `gh release edit vX.Y.Z --notes-file <scratch>/notes.md`. `publish.yml`
runs on `release: [created]` only, so an edit publishes nothing again.

## 7. Check what was published

```bash
gh run list --workflow=publish.yml --limit 3
curl -s https://pypi.org/pypi/nucs/json | python -c "import json,sys; print(sorted(json.load(sys.stdin)['releases'])[-3:])"
```

The two jobs must pass: PyPI, and the Docker image `minizinc-nucs:X.Y.Z` and `:latest`. When the release came from
the wrong commit, the tag is public: do not move it. Tell your user, and correct it with the next version.
