---
name: differential-test
description: How to compare the answers of NuCS with those of Gecode and Chuffed on random MiniZinc models — tests/fzn/test_differential.py, the wide sweep of scripts/differential_sweep.py, how to add a generator for a global, how to sort a disagreement, and how to make a regression test from a seed. Use after a new or changed FlatZinc builtin, a change to a .mzn file of the NuCS library, a change to the filtering of a propagator or to an explain function, or when a solve gives an answer that another solver contradicts.
---

# Differential test

`tests/fzn/test_differential.py` makes small random MiniZinc models. It solves each model with Gecode and Chuffed (the
references), and with NuCS, with and without `--lcg`. For a satisfaction model, the sets of solutions must be equal;
for an optimization model, the optima must be equal. It also runs `LcgSolver` in debug mode against
`BacktrackSolver` on the same FlatZinc. The test finds a lost solution, which no error shows: a wrong pruning rule, a
wrong learned clause, or a library file that reads an index set wrong.

## 1. When to run it

| change | run |
|---|---|
| a FlatZinc builtin in `nucs/fzn/builtins.py`, or a `.mzn` file in `nucs/fzn/share/minizinc/nucs` | the test, then a sweep of 2,000 seeds of each kind |
| the filtering of a propagator, or its explain function for `LcgSolver` | the test, then a sweep of 2,000 seeds |
| the search, the clause store, the conflict analysis | the test, then a sweep of 5,000 seeds |
| a solve that another solver contradicts | a sweep, and section 4 on the model |

The test is skipped when `minizinc` lists neither Gecode nor Chuffed, and a seed is skipped when only Chuffed gives an
answer. Until #275, Gecode did not start on CI (no `libEGL.so.1`), and 39 of the 40 seeds were skipped with no
failure. The step "Verify MiniZinc" of the workflow now solves a model with each reference, and pytest runs with
`-rs`: when a CI log shows skips of this test, read their reasons. Locally, Chuffed comes from `shell.nix`, which sets
`MZN_SOLVER_PATH`:

```bash
minizinc --solvers  # must list Gecode and Chuffed
pytest tests/fzn/test_differential.py -q -rs
```

The suite runs two kinds of model:

- `test_solve_random_model` (40 seeds): scalar variables, and linear, reified, arithmetic and global constraints.
- `test_solve_random_model_on_offset_index_sets` (20 seeds): globals on arrays whose index sets start at -1, 0 or 2
  (`array1d(b..b+k-1, [...])`). MiniZinc gives each FlatZinc array the index set `1..n`, but it does not change the
  values. A `.mzn` file of NuCS that reads `index_set` must give the offset to the propagator. `bin_packing_load` and
  `diffn` returned UNSAT on 0-based arrays before this was correct.

## 2. Sweep more seeds

```bash
python scripts/differential_sweep.py --seeds 0:2000 --jobs 8
python scripts/differential_sweep.py --seeds 0:2000 --offset-index-sets --jobs 8
```

The script gives the outcome of each seed: `passed`, `skipped` (the references give no answer to trust, or the model
has more than `MAX_SOLUTION_NB` solutions), `failed` (NuCS gives a wrong answer; the report gives the model) or
`error` (an exception: a reference solver stopped with an error or did not complete its search, a timeout of a
subprocess, a NuCS search that stopped at its time limit (`IncompleteSearchError`), or an exception of NuCS such as
`FznUnsupportedError`; read the message). It runs all the seeds, and at the end it exits with status 1 when a seed failed
or had an error. With 8 processes, 2,000 seeds take 4 to 6 minutes.

- Do not change the sources of NuCS during a sweep: each process imports them when it starts. To check that a sweep
  finds a bug, break the code after the sweep (see 5).
- Use seeds that the suite does not run (from 40, or from 20 with `--offset-index-sets`) to look for new bugs.

## 3. Add a generator for a global

A maker is a function `(rng, xs, lo, hi, fresh) -> list[str]` that returns the lines of one constraint. Add it to
`CONSTRAINT_MAKERS`, or to `OFFSET_INDEX_SET_MAKERS` when the meaning of the global, or its `.mzn` file in NuCS,
depends on the index sets of its arrays.

- Use the scalar variables `xs`. The solvers then print the solutions in the same form. To put an array on an index
  set, use `_array1d(base, items)`, which declares no variable.
- When the global needs values in a set of its own (`circuit`, `inverse`, the bins of `bin_packing`), declare new
  scalars, add them to `fresh`, link one of them to `xs` (`constraint y1 != x2;`), and add the maker to
  `FRESH_VARIABLE_MAKERS`. A model gets at most one of these makers: two permutations gave 1.27 million solutions.
- Keep the domains and the arrays small: each model must have at most some thousands of solutions. The test skips a
  seed whose model has more than `MAX_SOLUTION_NB` (10,000): a new maker that makes many such models tests nothing.
- Check that Gecode accepts each form: Gecode rejects `arg_max`, `arg_min` and `inverse` on a negative index set
  ("Number out of limits"). A seed that only Chuffed accepts is skipped, so a form that Gecode rejects tests nothing.
- A new maker changes the models of all the seeds of its kind. Run the test and a sweep before you commit, and give
  the result in the pull request.

## 4. Sort a disagreement

1. **Run the seed again.** A timeout or a busy computer can give an `error`. A `failed` seed must fail again. An
   `IncompleteSearchError` that comes back when the seed runs alone is a NuCS search that does not end: a bug.
2. **Check the references.** Solve the model with each reference and with a third solver
   (`minizinc --solver cp-sat -a model.mzn`). Known errors of the references:
   - Chuffed (0.13.2 and 0.14.0) is wrong on some models with `div` or `mod` on negative values, and it rejects `div`
     and `mod` on a variable whose sign is not fixed. Example: `z = x mod y` with x in -7..-1 and y in 1..4 has 28
     solutions, and Chuffed 0.14.0 finds 13.
   - Chuffed 0.14.0 accepts the subgraph with no node in `connected`, which MiniZinc and Gecode refuse, and it loses a
     solution when two edges have the same ends. The generator makes neither form.
   - CP-SAT 9.15 gives `UNKNOWN` for a `mod` whose divisor can be negative.
   - With `s = t`, Gecode accepts t in `value_precede(s, t, x)`; the decomposition of MiniZinc forbids it. The
     generator gives two different values.
   - The Gecode of the MiniZinc 2.10.1 bundle of the CI rejected two models that Gecode 6.4.0 solves.

   When the references disagree, the test skips the seed before NuCS runs.
3. **Make the model smaller.** Remove one constraint at a time and keep the removal when NuCS still disagrees. Then
   make the domains smaller. A model of 1 to 3 constraints usually shows the cause.
4. **Find the part of NuCS.** Solve the small model with `--lcg` and without it. When only one disagrees, the cause is
   in that solver (for LCG: an explanation, a learned clause). Then look at the FlatZinc (`minizinc -c --solver nucs`):
   a wrong builtin or library file shows in the constraints that it makes.

## 5. Make a regression test

Do not keep the seed as the regression test: a new maker changes the model of each seed. Put the small model in
`tests/fzn/test_minizinc.py`, with the solution count of the references (`_count_solutions`), as
`test_diffn_non_one_based_index` does. A bug of a propagator also gets a case in the test of the propagator
(`write-tests`).

Make sure that the sweep finds the bug: after the fix, break it again, run a sweep on the seeds that failed, and
restore the fix. Set `PYTHONDONTWRITEBYTECODE=1` for a broken copy of a Python module (`write-tests`).
