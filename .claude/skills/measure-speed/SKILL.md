---
name: measure-speed
description: How to predict whether a change makes NuCS faster, and how to measure two commits with scripts/ab_benchmark.py under the protocol of design/benchmarking.md. Use when making the solver faster, before proposing a change for speed, when judging a change to the speed or to the pruning, or when comparing two commits or two releases.
---

# Measure speed

`design/benchmarking.md` gives the protocol and the reason for each rule. This skill tells how to apply it.

## 1. Predict the speed before you build

Each rule below comes from a change that was built and measured. Read the table of the
[experiments](../../../design/experiments.md#the-table) before you propose a change for speed: the idea may be there
already, also in the column of the variants that lost.

- **Remove calls before you make calls cheaper.** The cost of a model is mostly the number of propagator calls for
  each node. Change reporting (3x on `magic_sequence`) and an in-call fixpoint (`linear_eq_c`: 28-49% fewer calls)
  won; changes that only made each call cheaper gave approximately zero.
- **Do not reduce the number of parameters for speed.** From jitted code to jitted code, 29 array parameters cost the
  same as 5. At the boundary from Python to jitted code, each array costs about 23 ns, and that boundary is crossed
  once for each solution.
- **Do not expect speed from merging or shrinking small arrays.** The arrays that have one cell for each propagator
  are already in the L1 cache. Each merge measured zero or a loss: an `int32` record array was 4% slower, and the
  `uint8` `propagator_infos` (#213) was neutral. Make such a merge for clarity only, and predict zero. To expect
  speed, find a real cache miss first.
- **A sparse live set pays only when the candidate set becomes small and the arity is large.** Build it when less
  than 20% stays live; never when more than 40% stays live. It costs about 15 ns for each call, at all sizes.
- **A delta of the changes pays only when the propagator makes many calls for each filtering.** Predict it from the
  calls for each filtering, not from the size of the delta. Below approximately 3 calls, it loses (`count_eq`:
  0.75-0.80x).
- **Inline a callee of the propagation loop when LLVM does not.** `inline="always"` on `update_domains` gave 5.8%,
  because LLVM can then optimize across the two functions.
- **To price one part of a propagator, run the part two times in each call** (`design/benchmarking.md`,
  [Probes by duplication](../../../design/benchmarking.md#probes-by-duplication)). The node count must not change.

Write the prediction down before you measure. A result that is far from the prediction tells you that the model of
the cost is wrong, and that is the more useful finding.

## 2. Choose the models

- **Subjects**: models that call the code that you changed. `python scripts/fzn_benchmark.py --coverage` tells which
  FlatZinc model calls each propagator. A model is a key of `scripts/benchmark.py` (`queens_12`, `bibd_10`) or the
  stem of a model in `datasets/fzn` (`count_eq_shifts`).
- **Each subject must solve in 100 ms or more.** The solve time is a whole number of ms, so under 100 ms, 1 ms is
  more than the 5% threshold.
- **Control**: a model that the change cannot affect. `queens_12` (only `alldifferent`) is the default.
  `nvalue_assign` and `regular_shifts` are also good controls. For a change to the engine, no model is a safe
  control: use two subjects of different shapes, and predict how the ratio between them moves.

## 3. Run the comparison

Commit the change first: the script measures commits, never the working tree.

```bash
python scripts/ab_benchmark.py main --only count_eq_shifts --only magic_sequence_200
python scripts/ab_benchmark.py <base> <head> --only <model> --control nvalue_assign --runs 8 --json <scratch>/ab.json
```

The script applies rules 1 to 8 of `design/benchmarking.md`. It makes one worktree and one new Numba cache for each
commit, checks that each commit imports NuCS from its worktree, and discards one warm-up run. Then it alternates the
order of the two commits and gives each run an environment variable of random length. It removes the worktrees at
the end; `--keep` keeps them.

**No time includes the JIT.** In each run, the runner solves the model two times in the same process and times only
the second solve (`--warm-up`): the first solve of a process loads the search loop from the Numba cache, also when
the cache is warm, or compiles it when the cache is cold. The runner counts the events of the JIT in the timed solve
(`scripts/jit_activity.py`), and the script stops when there is one. When it warns that the runners of a commit do
not count them (an old commit with `--own-runners`), report that the times can include the JIT.

**Never time a solve yourself in a new process**, for example with `fzn-nucs`, `minizinc -s` or a script of your
own. Its `solveTime` includes the load of the search loop (7.0 ms against 2.2 ms on queens 8 with a warm cache), and
the whole compilation on a cold cache (16.3 s against 0.43 s on `tower` with `-f`). When you must measure outside
`ab_benchmark.py`, use `fzn_benchmark.py --warm-up` or `benchmark.py --warm-up`: their reports mark a time that
includes JIT work with JIT.

- For a change to `LcgSolver` (an explain function, the learned clauses, the conflict analysis), give `--lcg`: the
  FlatZinc models then run with `LcgSolver`, as `fzn-nucs --lcg`. Without it, they run with `BacktrackSolver`, which
  never calls this code, and the A/B shows the same tree. The Python models, the control included, ignore `--lcg`.
- Do not run another heavy job, for example the test suite, at the same time. It moves the times of one side.
- The runners are the scripts of the current checkout. When an old commit does not have an API that they use, the
  script tells you to give `--own-runners`. Each commit then uses its own runner scripts: check that the two
  runners make the same model.
- The two commits solve the FlatZinc that the library of the registered NuCS makes. When the builtins of the two
  commits read a FlatZinc name in different ways, they solve different models: across 44ab1ba9, `fzn_count_leq` and
  `fzn_count_geq` changed meaning, so do not compare `count_shifts`, or a model with `at_most`, `at_least`, or
  `count(...) <= k` or `>= k`, across that commit.

## 4. Read the table

- **B/A solve** is the ratio of the median solve times: under 1, B is faster.
- **A first** and **B first** are the ratios of the runs in each order. When they do not agree on the direction, the
  order of the runs makes the difference, not the change.
- **Note**:
  - `result`: the difference is 5% or more, and more than the difference of each control.
  - `under 5%: no result`, or `control moved as much: no result`: report no difference.
  - `under 100 ms: too short to measure`: choose a larger instance.
- **Same tree**: `yes` when all the counters are the same, including the calls of each propagator. Then a time
  difference is a cost for each node. `no (k)`: the change also changes the search, and the script lists the
  counters that differ. A change to the pruning must decrease the node count (`SOLVER_CHOICE_NB`) on its target
  model. If the node count does not change, the change does not do what it claims.
- **B/A wall** includes the start of the process. When the wall time changes and the solve time does not, the cause
  is a start cost, often a new jitted function that is not `inline="always"`. Use `python -m cProfile` to find a
  `compile_extra` frame (a cache miss).

## 5. Report

Give the ratio of each subject and of each control, the note, the number of runs, and the two commits. In a pull
request, this is the **Speed** section (`open-pull-request`). When the result decides something, also a rejection, add
an entry to the [experiments](../../../design/experiments.md#how-to-add-an-entry). For "no result", say "no measurable
difference", not a percentage.
