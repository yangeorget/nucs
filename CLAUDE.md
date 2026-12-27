# CLAUDE.md

Guidance for Claude Code working in this repository.
For repository layout and core concepts: see `ARCHITECTURE.md`.
For the design documents and the proposals, with their status: see `design/README.md`. Before you write in
`ARCHITECTURE.md` or in `design/`, read its section
[Where a text goes](design/README.md#where-a-text-goes).

## How to answer

Use ASD-STE100 Simplified Technical English for all the text that you write. This rule applies to:

- your answers to me,
- code comments and docstrings,
- commit messages, the changelog and release notes,
- documentation, skills and memory files.

## Conventions

Each convention lives in a skill under `.claude/skills/`, loaded on demand — invoke it at the moment below:

- Creating, writing, editing or refactoring any Python file under `nucs/`, `tests/` or `scripts/`, writing a
  docstring, or choosing a name: `write-python-code`. It also has the `header.txt` banner and the docstring format.
- Writing or editing an `@njit` function: `write-numba-friendly-python-code`.
- Making the solver faster, judging a change to the speed or to the pruning, or comparing two commits:
  `measure-speed`.
- Comparing NuCS with other MiniZinc solvers, or running a benchmark round on challenge instances: `compare-solvers`.
- Changing a FlatZinc builtin, a `.mzn` file of the NuCS library, the filtering of a propagator or an explain
  function, or checking an answer that another solver contradicts: `differential-test`.
- After editing any Python file under `nucs/`, `tests/` or `scripts/`: `check-style`. It must pass before committing.
- Running or debugging tests, with or without the JIT: `run-tests`.
- Writing or editing a test: `write-tests`.
- Raising the version in `pyproject.toml`, judging whether the pending changes are a major, tagging a version, or
  cutting the GitHub release that publishes it: `release`.
- Taking a complex feature, or a step of a plan, from a branch to a pull request ready for review: `open-pull-request`.
- Writing an entry in `CHANGELOG.md`, also for a change that gets no pull request: the section
  [Changelog entry](.claude/skills/open-pull-request/SKILL.md#changelog-entry) of `open-pull-request`.

## FlatZinc adapter

Register NuCS as a MiniZinc solver, then solve a `.mzn` model:

```bash
fzn-nucs --register
minizinc --solver nucs model.mzn
```

## Example

```python
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_ALLDIFFERENT
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver


class QueensProblem(Problem):
    def __init__(self, n: int):
        super().__init__([(0, n - 1)] * n)
        self.add_propagator(ALG_ALLDIFFERENT, range(n))
        self.add_propagator(ALG_ALLDIFFERENT, range(n), range(n))
        self.add_propagator(ALG_ALLDIFFERENT, range(n), range(0, -n, -1))


solver = BacktrackSolver(QueensProblem(8))
solution = next(solver.solve(), None)
```
