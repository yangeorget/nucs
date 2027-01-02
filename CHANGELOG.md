# Changelog

Notable changes to NuCS. This file starts at 15.0.0; for earlier releases see the
[git history](https://github.com/yangeorget/nucs/commits/main) and the release tags.

NuCS follows [semantic versioning](https://semver.org/): a major bump means the extension points
documented in [the docs](https://nucs.readthedocs.io/) changed shape.

## Unreleased

### Changed

- **The propagators of `relation`, `member`, `nvalue` and `alldifferent` have a new rank in the propagation queue.**
  Their ranks are now measured, and not the theoretical cost of a call: `relation`, `member` and `nvalue` run earlier,
  and `alldifferent` runs later, so the solver makes fewer calls. With `BacktrackSolver`, 113 instances of the MiniZinc
  Challenge that have one of these constraints take 0.92 of the time on average, with the same search: 0.61 on `p1f`,
  0.69 on `fast-food` and `opt-cryptanalysis`, and 1.05 at most on `spot5`. With `LcgSolver`, the search changes, and
  the results are neither better nor worse. The Python examples do not change (#402).

### Fixed

- **An `alldifferent` or a `gcc` with no variable is accepted.** It raised `ValueError: expected a positive input`, also
  through MiniZinc, for example for `alldifferent([])`: the challenge model `crosswords` could not be solved. An
  `alldifferent` with fewer than two variables is now not posted, because it is always true. A `gcc` with no variable
  has no solution when a value must be taken. Found with a compilation of one instance of each challenge problem
  (#402).

## 22.0.1

### Fixed

- **The Golomb example prints the marks of the ruler.** With 4 marks, it printed `[1, 4, 6, 3]`: mark 0 was missing, and
  the last value was the distance between two other marks. It now prints `[0, 1, 4, 6]`. The solutions and the optimum
  were correct.

## 22.0.0

### Added

- **`ALG_CUMULATIVE_ENERGY`: energetic reasoning for a `cumulative`, as a redundant constraint.** Post it with
  `redundant=True` and the variables of the `ALG_CUMULATIVE_GENERAL` that it helps. It compares the energy that the
  tasks must use in an interval of time with the energy of the resource. When it finds nothing in some calls, it skips
  the next ones, so alone it does not check the constraint. It has its own explanation for `LcgSolver`.

### Removed

- **`ALG_CUMULATIVE` and `ALG_CUMULATIVE_VAR`, with their module `nucs.propagators.cumulative_propagator`.** Use
  `ALG_CUMULATIVE_GENERAL`, whose durations, demands and capacity are variables, and add `ALG_CUMULATIVE_ENERGY` to keep
  the energetic reasoning. The two together are at least as fast, and have short explanations for `LcgSolver`. See
  [Migrating from 21.x](#migrating-from-21x).

### Changed

- **`cumulative` and `diffn` are faster in FlatZinc.** `fzn-nucs` posts `ALG_CUMULATIVE_GENERAL` for each `cumulative`,
  and `ALG_CUMULATIVE_ENERGY` with it. With `-f`, it posts the second one only when the demands and the capacity are
  constants. Before, constant demands used `ALG_CUMULATIVE` or `ALG_CUMULATIVE_VAR`, which did the energetic reasoning
  at each call and had a long explanation. The answers do not change, but the trees do. On 103 instances of the MiniZinc
  Challenge, in 5 s, 31 are better and none is worse with `--lcg` (27 proofs, before 22), and 21 are better and none is
  worse with `BacktrackSolver`. With `-f`, 31 are better and 9 are worse (39 proofs, before 33). `diffn_packing`
  takes 35 ms (before, 160 ms). A `.fzn` file that an earlier version made with `nucs_cumulative_var` or
  `nucs_cumulative_general` must be made again from its model.
- **`SquarePlacementProblem` uses `ALG_CUMULATIVE_GENERAL` and `ALG_CUMULATIVE_ENERGY`.** Its solutions have the sizes,
  the height and the width after the coordinates, because they are bound variables now. With 21 squares, the search takes
  3 ms (before, 10 ms).

### Fixed

- **An exception in a compiled function stops the search.** When a custom propagator, heuristic or consistency algorithm
  raised an exception, for example for a division by zero, the exception was only printed, and the search continued with
  0 as the result of the function. The answers were wrong, with no error: solutions lost, or false solutions when
  `get_triggers` raised. `fzn-nucs` could print `=====UNSATISFIABLE=====` with the exit code 0. Now `solve()` and
  `optimize()` raise the exception, and `fzn-nucs` stops with the exit code 1. Without the JIT, the exception already
  stopped the search. Of the propagators of NuCS, only `ALG_RELATION` with no variable raised. It now fails, so such a
  problem still has no solution. A function that is not compiled with `njit` now gives a `TypeError` when the solver is
  made.
- **`LcgSolver` can search again after an exception in an explain function.** The marks of the conflict stayed, and the
  next search of the same solver could lose solutions.

### Migrating from 21.x

One thing can break a working 21.x program, and it fails at the import: `ALG_CUMULATIVE` and `ALG_CUMULATIVE_VAR` are no
longer there. The constants go from the parameters to bound variables, in this order: the starts, the durations, the
demands, the capacity.

```python
# 21.x
problem.add_propagator(ALG_CUMULATIVE, starts, [*durations, *demands, capacity])

# 22.0
constants = problem.add_variables([*durations, *demands, capacity])
variables = [*starts, *range(constants, constants + 2 * len(starts) + 1)]
problem.add_propagator(ALG_CUMULATIVE_GENERAL, variables)
problem.add_propagator(ALG_CUMULATIVE_ENERGY, variables, redundant=True)
```

- **From `ALG_CUMULATIVE_VAR`**, the durations are variables already: add only `[*demands, capacity]`.
- **A solution is longer**: the values of the new variables come after those of the old ones.
- **The energetic reasoning is optional.** `ALG_CUMULATIVE_GENERAL` checks the constraint. `ALG_CUMULATIVE_ENERGY` only
  adds pruning, which packing problems need most.

## 21.1.0

### Added

- **`Problem.add_propagator(..., redundant=True)`: for a constraint that follows from the other constraints and only
  adds pruning.** Its propagator waits in the last bucket of the queue, so it does not repeat the work of the others.
  `LatinSquareProblem` has the same parameter, for a subclass whose constraints imply the `alldifferent` of the rows and
  of the columns.
- **`ALG_ALLDIFFERENT_VALUES`: an `alldifferent` that also removes the values inside the domains.** The domains of NuCS
  are intervals, so the propagator filters a 0/1 variable for each value of each variable. It is domain consistent on
  them.
- **`fzn-nucs` reads the annotation `domain_propagation` (or `domain`) of `alldifferent` and `inverse`.** It adds
  `ALG_ALLDIFFERENT_VALUES`, and links the 0/1 variables to the `element` constraints whose index is one of the
  variables. With `BacktrackSolver`, a model with no such `element` does not change. The answers do not change.
  `elitserien` (MiniZinc Challenge 2014, 2016, 2018 and 2023, 20 instances) gets a solution in each run of 20 s, with a
  proof in 18 runs of 40 with `BacktrackSolver`, 36 of 40 with `--lcg` and 38 of 40 with `-f` (before, one solution in
  60 runs of 15 s). With `--lcg`, `p1f` 17 (2015) is complete in 2.0 s (before, no answer in 10 s). With `-f`, `p1f` is
  slower: 5 s in place of 2.3 s for the instance 15. Remove the annotation from a model that loses.
- **`ALG_CUMULATIVE_GENERAL`: a `cumulative` whose durations, demands and capacity are variables.** The variables are
  the starts, the durations, the demands, then the capacity. It filters all of them from the profile of the parts of
  the tasks that are certain (timetabling), and it has an explain function for `LcgSolver`. A demand of 0..1 says that
  a task runs on this resource or not.

### Changed

- **`fzn-nucs` with `LcgSolver` (`--lcg` or `-f`) learns on the values of a circuit, and of an `inverse` with tables.**
  The literals of `LcgSolver` are bounds, so no learned clause could say that the successor of a node is not v. The
  adapter now adds 0/1 variables for the values, and redundant clauses, for each `circuit` and `subcircuit`, and for
  each `inverse` that shares a variable with a table of two columns. `BacktrackSolver` does not get them, and the
  answers do not change. With `-f`, on random orders of the constraints: the 9 instances of `black-hole` (MiniZinc
  Challenge 2011, 2013 and 2025) get a solution in 0.4 to 1.9 s in 27 runs of 27 (before, 7 of 27 in 20 s). `tsptw`
  `n20w160.001` (2025) is proved in 0.4 to 1.0 s (before, no proof in 120 s). On 22 instances with a circuit, 120 s for
  each run, the result is better in 10 runs and worse in 2. With `--lcg` and the search of the model, 4 of the 9
  instances of `black-hole` get a solution (before none), and the models with a circuit do not change.
- **`fzn-nucs` with `LcgSolver` (`--lcg` or `-f`) learns on the values of a permutation:** an `alldifferent` with as
  many values as variables. The adapter adds 0/1 variables for the values, and redundant clauses. An `alldifferent`
  that needs more than 30,000 clauses for its pairs of variables (about 39 variables with all their values) gets none.
  `BacktrackSolver` does not get them, and the answers do not change. `sudoku_fixed` (MiniZinc Challenge 2023, 25 x
  25) is solved in 0.7 to 2.6 s (before, no solution in 120 s), and `multi-agent-graph-coverage` (2023) is proved in
  11 to 17 s (before, no proof in 20 s). A quasigroup of 30 with holes takes 0.5 to 0.7 s with `-f` in place of 4 to
  6.5 s. The other models with such an `alldifferent` win as often as they lose with `-f`. With `--lcg`,
  `java-routing` (2013 and 2021) gives an objective 3% to 6% worse in 60 s on 3 instances of 4. A model with many
  large permutations takes longer to start: 1.6 s more for 76 permutations of 38 variables.
- **`fzn-nucs` gives to a `table` constraint only the rows that the initial domains permit, and reads a large constant
  array faster.** A domain with holes also removes the rows on its holes. The answers do not change. `groupsplitter`
  (MiniZinc Challenge 2025, `u15g1pref2`) is complete in 12.7 s in place of 17.5 s, with the same tree. The build of a
  model with large arrays is 2 to 8 times faster, also for `element`. On `orthorio` (2026), `BacktrackSolver` explores
  1.4 to 1.7 times more nodes in the same time.
- **`fzn-nucs` solves the models with an `inverse` faster.** The adapter adds an `alldifferent` on each array of an
  `inverse`, for its pruning. They now wait in the last bucket of the queue. Before, they ran before `inverse` and did
  its work again. An array that is its own inverse gets one `alldifferent`, not two. The answers do not change, and with
  `BacktrackSolver` the trees do not change. `p1f` 17 (MiniZinc Challenge 2015) is complete in 6.1 s in place of 23.7 s,
  and `black-hole` layout 27 (2025) in 69 s in place of 88 s. With `--lcg`, `tdtsp` takes 0.82 of the time.
  `PermutationProblem`, `CircuitProblem` and `LatinSquareRCProblem` get the same change: `quasigroup(5,12)` takes 240 ms
  in place of 486 ms, and `tsp(gr17)` 0.92 of the time. With a heuristic that uses the failures (dom/wdeg), the tree of
  these problems can change.
- **`fzn-nucs` keeps `cumulative` native when a demand or the capacity is a variable.** Before, it decomposed it into
  one sum for each unit of time, or one for each task above 5,000 units. Now it is one `ALG_CUMULATIVE_GENERAL`, and
  the FlatZinc is 2 to 740 times smaller. The answers do not change. On 46 instances of the MiniZinc Challenges
  (`mrcpsp`, `carpet-cutting`, `fjsp`, `test-scheduling`, `racp`, `gfd-schedule` and 6 others), 10 s for each run, the
  result is better in 34 and worse in 3 with `-f`, 23 and 1 with `--lcg`, 20 and 0 with the search of the model. The
  runs with a proof are 27 in place of 16 with `-f`. For example, `mrcpsp` `j30_33_5` (2023) is proved in 1.1 s with
  `-f` (before, no proof in 10 s), and `fjsp` `med10` (2013) in 3 to 6 s. `ihtc-2024-marte` (2025) does not gain.

### Fixed

- **`ALG_CUMULATIVE`, `ALG_CUMULATIVE_VAR` and `ALG_DIFFN` could accept a wrong solution.** This error is in each
  release since 15.0.0. For example, for four tasks with the starts 2..3, 2, 4..6 and 2..5, the durations 2, 1, 2, 2,
  the demands 3, 1, 3, 1 and the capacity 3, there is no schedule, and the two solvers returned (3, 2, 6, 5), which
  uses 4 at the time 6. When one call fixed the last variables, it said that the constraint was entailed, but it had
  made its tests on the earlier bounds, and the solver did not call it again. Now a call says it only when all the
  variables were fixed before its tests. On small random instances, 0.1% of those with one `cumulative`, and 0.3% of
  those with one `diffn`, had a wrong solution. The tests did not find it because they checked the pruning and the
  failures, not the entailment.
- **`fzn-nucs` follows all the search annotations of the solve item.** With two searches, such as
  `solve :: int_search(x, ...) :: int_search(y, ...)`, it used only the first one, and the variables of the second got
  the default search. They are now two searches, one after the other, as in Gecode and Chuffed. MiniZinc can change the
  order of the annotations of an item: to set the order of the searches, use a `seq_search`. A `restart_*` or a
  `relax_and_reconstruct` in a `seq_search` was ignored, and is now followed.
- **`fzn-nucs -f` no longer depends on the selectors of the annotations.** The free search does not use them, but
  `occurrence`, `most_constrained` and `dom_w_deg` still kept the clauses of the model, and the clauses on the values,
  out of the store of `LcgSolver`. `build_model` and `FznModel` have a new parameter, `free_search`.
- **`fzn-nucs` prints a warning when it does not follow an annotation of the solve item.** It ignored an unknown
  annotation with no message: a model with `goal_hierarchy` lost its objectives, and its first solution looked like an
  answer. A second restart annotation, and a second `relax_and_reconstruct`, also give a warning. The value selectors
  `indomain`, `indomain_middle` and `indomain_interval` no longer give one: on intervals, they are `indomain_min`,
  `indomain_median` and `indomain_split`. Before, each was replaced by `indomain_min`.
- **`fzn-nucs` accepts a table with an impossible value that is not a 32-bit integer.** Before, it stopped with an
  `OverflowError`. A table with no variable, which MiniZinc makes false, no longer prints a `ZeroDivisionError` before
  the answer `UNSATISFIABLE`.

## 21.0.0

### Added

- **`LcgSolver(..., clauses=...)`: clauses that each solution must satisfy, in addition to the propagators of the
  problem.** A clause is a sequence of literals: `(2 * x + DOMAIN_MIN, v)` is x >= v, and `(2 * x + DOMAIN_MAX, v)` is
  x <= v. The clauses go into the store of the learned clauses, where a clause costs less than a propagator, and the
  solver never deletes them. `BacktrackSolver` has no such parameter. `fzn-nucs` uses it (see "Changed").
- **Native `connected` and `tree` propagators, `ALG_CONNECTED` and `ALG_TREE`, and their FlatZinc builtins.** The
  variables are a boolean for each node, then a boolean for each edge of a fixed undirected graph; the parameters are
  the number of nodes, then the two ends of the edges, from 0. The selected nodes and edges are connected, and `tree`
  also has no cycle. The propagators are bounds consistent in one pass over the graph, and give explanations to
  `LcgSolver`. `fzn-nucs` used the decomposition of the standard library, with a parent and a distance for each node.
  The library of NuCS now keeps `connected`, `reachable` and `tree` native; the forms for directed graphs keep the
  decomposition. In 60 s, `fzn-nucs` finds a solution with the search of the model on 7 instances of `hitori` (MiniZinc
  Challenge 2025) and `surface-based-tsp` (2026) where it found none, with and without `--lcg`. With `-f`, on 6 of them
  and 4 random orders of the constraints, it gives a better objective in 22 runs of 24, and a worse one in 1.
- **Native `arg_max` and `arg_min` propagators, `ALG_ARG_MAX` and `ALG_ARG_MIN`, and their FlatZinc builtins.** The
  variables are the x_i, then the index; the parameter is the index of x_0. The index is the first maximum (or minimum)
  of the x_i, as in MiniZinc. The propagators are bounds consistent, and give `LcgSolver` explanations of 1.3 to 3.1
  literals on average on random boxes of up to 6 variables, where the naive explanation has 2 literals for each
  variable. `fzn-nucs` used the decomposition of the standard library, with a weighted copy of each element and one
  reified comparison for each element. The library of NuCS now keeps `arg_max` and `arg_min` native, on integers and on
  booleans (`nucs_maximum_arg_int`, `nucs_minimum_arg_int`), and gives the first index of the index set to the
  propagator, as for `bin_packing_load`. Gecode, CP-SAT, Choco and Chuffed all have this global. On `tower` (MiniZinc
  Challenge 2020, 2022 and 2025), the FlatZinc has 40% fewer constraints and 30% fewer variables. On 4 instances, with a
  warm cache: in 60 s, the search of the model does 2.6 to 3.2 times more nodes per second, and finds a better objective
  on 3 of them (`tower_050_050_10_050-03`: 45 and optimal in 41 s, before 37). With `-f`, the time to the proved optimum
  goes from 0.45 s to 0.19 s, 0.51 s to 0.40 s, 5.95 s to 1.71 s and 5.99 s to 1.44 s (median of 5 runs). The propagator
  and its explanation both contribute: with the naive explanation, the same 4 instances take 0.43 s, 0.47 s, 1.91 s and
  2.86 s.
- **Guards: a propagator can tell the solver which changes of its variables need no call.** Register it with
  `register_propagator(..., guarded=True)`, and write the guards with the functions of `nucs.propagators.guards`. While
  the guard of a variable holds, the solver does not put the propagator in the queue. With `local_guards=True`, the guards
  are valid only below the node of the call that wrote them, for a propagator whose guards depend on the domain of
  another variable. `neq`, `linear_neq_c`, the reified and half-reified comparisons, and `element_l_eq` and
  `element_l_eq_c` (local guards) use them (see "Changed").
- **`register_var_heuristic(..., ignores_bound=True)`: the solver can leave out bound variables from the list that a
  custom variable heuristic scans.** Use it when the choice does not depend on the bound variables, and is -1 only when
  all of them are bound. By default, the heuristic still gets all the decision variables of its search. The variable
  heuristics of NuCS use it, except `VAR_HEURISTIC_CRITICAL_RESOURCE`, which reads the bound start times (see
  "Changed").
- **The FlatZinc library keeps `lex_less` and `lex_lesseq` on booleans native.** `fzn-nucs` used the decomposition of
  the standard library for arrays of booleans, a chain of reified constraints with one new variable for each element.
  The library now sends the two arrays to the native `fzn_lex_less_int` and `fzn_lex_lesseq_int`, so they reach the
  `lexleq` propagator. A boolean is a 0/1 integer variable in NuCS, and the adapter absorbs the `bool2int` into the
  variable of the boolean, so the arrays add no variable (see "Fixed" for arrays of different lengths). Gecode, Choco
  and Chuffed have this global. On the 3 instances of `pattern-set-mining-k2` (MiniZinc Challenge 2012), the FlatZinc
  has 44 to 49% fewer constraints and variables. With `-f`, `segment` is proved in 21.9 s instead of 33.2 s, `audiology`
  in 0.26 s instead of 0.34 s, and `german-credit` gets 426 in 60 s instead of 418. With the search of the model,
  `segment` gets 296 in 60 s instead of 295, and `german-credit` does 14% more nodes; `audiology` has the same tree, but
  its proof takes 16.7 s instead of 15.0 s: the order of the propagation queue changes, and the propagators of the sums
  make more calls.
- **`scripts/fzn_benchmark.py --lcg` and `scripts/ab_benchmark.py --lcg` solve the FlatZinc models with `LcgSolver`.**
  The two scripts used only `BacktrackSolver`, so they could not measure a change to an explain function, to the
  learned clauses or to the conflict analysis. With `--lcg`, the solver has the settings of `fzn-nucs --lcg` (the
  search of the model, last-conflict and the restart policy of `search_options`), and gives the same counters as
  `fzn-nucs --lcg` on the same FlatZinc. The Python models of `ab_benchmark.py`, the default control included, ignore
  `--lcg`.
- **The FlatZinc variable selectors `occurrence` and `most_constrained`, and the variable heuristics
  `VAR_HEURISTIC_MAX_DEGREE` and `VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE`.** `fzn-nucs` did not know the two
  selectors: it branched as `input_order` and wrote a warning. `occurrence` now chooses the variable with the largest
  degree, and `most_constrained` the variable with the smallest domain, then the largest degree. The degree of a
  variable is the number of the propagators that watch it and are not entailed, so it decreases during the search.
  Gecode reads the two selectors in the same way. No model of the MiniZinc Challenge (2008 to 2026) branches with them:
  `opt-cryptanalysis` declares a `most_constrained` search, but its solve item uses another one.
- **The benchmark runners time no JIT work, and check it.** `scripts/benchmark.py` and `scripts/fzn_benchmark.py`
  have `--warm-up`: each model is solved once before the timed solve, in the same process, and that solve is
  discarded. The first solve of a process loads the search loop from the Numba cache, also when the cache is warm
  (7.0 ms against 2.2 ms on queens 8), and compiles it when the cache is cold (1,277 ms). The new
  `scripts/jit_activity.py` counts the events of the JIT (loads and compilations) in the timed solve, and the
  runners give the count with each result; their reports mark a time that includes JIT work with JIT.
  `scripts/ab_benchmark.py` uses `--warm-up` when the runners of both commits have it (else neither, with a
  notice), stops when a timed solve has an event of the JIT, and subtracts the second pass from the wall time, which
  stays the start of the process and one pass.
  `scripts/compare_solvers.py` notes each run that compiles a function (see "Fixed").

- **Large Neighborhood Search: the MiniZinc annotation `relax_and_reconstruct(x, p)`, and the `neighborhood` parameter
  of `BacktrackSolver` and `LcgSolver` (`nucs.solvers.neighborhoods.RandomNeighborhood`).** At each restart of an
  optimization after its first solution, and after each solution in `OPTIM_RESET`, the solver fixes each variable of the
  neighborhood to its value in the best solution with a probability of p percent, and the descent searches only the
  other variables. A descent that exhausts a neighborhood restarts with a new one; with `BacktrackSolver`, only a
  descent with no fixing proves the optimum, so the search is incomplete. `fzn-nucs` ignored the annotation. Without a
  restart annotation, the search now restarts as the free search does (Luby, scale 500); `-r` sets the seed of the
  draws. On two rcpsp-wet instances of the MiniZinc Challenge 2017 with the search of the model and
  `relax_and_reconstruct(s, 80)`, the objective after 60 s went from 742 to 269 (j60_28_3) and from 1,665 to 514
  (j90_48_4), the values of Gecode with the same annotation; the Luby restarts alone gave 763 and 1,688. In `LcgSolver`,
  a fixing at the root would be a fact of level 0, and the clauses learned from it would remove solutions of the next
  neighborhoods. Thus its fixings are assumptions: at level 0, before the decisions of the heuristics, the search fixes
  them all on one choice point, so a learned clause has the negation of each fixing that it uses. A conflict at that
  level can have no UIP: its clause, the negation of the fixings that the conflict uses, then goes to the store, and the
  search restarts with a new neighborhood. The empty clause still proves the optimum. With `--lcg`, the objective after
  60 s went from 720 to 269 (j60_28_3) and from 1,658 to 526 (j90_48_4), the values of `BacktrackSolver`. One level for
  each fixing learned better clauses, but each restart then ran one fixpoint for each fixing, and it gave 273 and 589.
  `-f` ignores the annotation, as it ignores the other search annotations. `scripts/warm_cache.py` compiles the new
  jitted function, so a run with the annotation compiles nothing in its timed solve.

### Changed

- **With `LcgSolver`, the clauses of a FlatZinc model are in the clause store, not in propagators.** This is for
  `bool_clause`, `bool_clause_imp`, `bool_or_imp` and `array_bool_or_imp`, with `-f` and with `--lcg`. The answers do
  not change, but the search does. The clauses stay propagators when a search annotation has the selector `occurrence`,
  `most_constrained` or `dom_w_deg`, because these count or weigh the propagators of a variable. On the 8 instances of
  our medium list that have clauses, with 3 random orders of the constraints and 15 s for each run, `-f` is better on 12
  runs, equal on 7 and worse on 5. `sdn-chain` is proved in 3.54 s instead of 4.00 s, 0.08 s instead of 4.86 s, and 3.51
  s instead of 6.92 s; `saeling` does 23 to 36% more conflicts per second. A program that calls `build_model` for
  `LcgSolver` can get the same with `build_model(statements, lcg=True)` and `LcgSolver(model.problem,
  clauses=model.clauses)`; `build_model(statements)` keeps the clauses in propagators, as before.
- **With `LcgSolver`, the FlatZinc adapter adds redundant clauses around the tables whose columns are functions of one
  variable.** The domains of NuCS are intervals, so a table could not remove a value inside a domain, and no learned
  clause could exclude it. When some columns of a `table` constraint are functions of the same variable (`div`, `mod`,
  or a sum with a constant), the adapter now adds 0/1 variables for the values of this variable, and clauses for the
  table and for the tables, the `element` and the `all_different` constraints on the same variables. The solutions do
  not change. In the MiniZinc Challenge archive, this changes `orthorio`, and has no measurable effect on `is` and
  `code-generator`; the other models that we checked stay the same. On `orthorio/challenge_04` in 120 s, `--lcg` gives
  56 and gave no solution before, and `-f` gives 56 instead of 61. `challenge_01` is proved in 4 s with `--lcg` and in
  14 s with `-f`, and was not proved in 15 s. `BacktrackSolver` does not get these clauses.
- **`neq` and `linear_neq_c` filter more: with `BacktrackSolver`, the search makes 12 to 43% fewer choices on the five
  models of `datasets/fzn` that use them.** They woke only when a variable became bound. With one unbound variable `y`
  and its forbidden value 5 inside its domain, a later `y >= 5` woke nothing, and the search tried `y = 5`. They now see
  it. `gcc_roster` takes 4,034 ms instead of 4,750 ms (2,162,276 choices before, 1,529,326 after), `count_shifts` 1,180
  ms instead of 1,370 ms, and `count_eq_shifts` 1,002 ms instead of 1,130 ms; `nvalue_assign` has no measurable
  difference. `LcgSolver` has no measurable difference on these models, because its learned clauses already gave it most
  of this filtering. The solutions are the same, but a search that uses a disequality can find them in another order,
  and with a time limit, the best solution can be better or worse. On the 6 instances of `jp-encoding` (MiniZinc
  Challenge) that get a solution in the time limit with `-f`, it is worse: the first solution comes much earlier, but it
  is much farther from the optimum. With the search of the model, `jp-encoding` is equal or better.
- **Models with many reified comparisons are faster: up to 1.8 times more choices per second with `BacktrackSolver`.**
  `b <=> x = c`, `b -> x <= y + c` and the other reified and half-reified forms of `eq`, `neq`, `eq_c`, `neq_c` and
  `leq_c` were called at each change of a bound, and most calls found the comparison still open. The solver no longer
  makes most of these calls. On MiniZinc Challenge instances, `BacktrackSolver` makes 1.37 to 1.83 times more choices per
  second on `jp-encoding`, 1.35 on `rect-euler`, 1.34 on `sdn-chain`, 1.13 on `kitchen`, and 1.00 to 1.09 on 9 others.
  With `-f`, `LcgSolver` makes 1.13 times more on `rect-euler`, 1.08 on `sdn-chain` and `nside`, and 1.00 to 1.06 on 5
  others. The filtering is the same. With `-f`, the search can be different, because the order of the propagation queue
  changes, and with it the explanations. A search with dom/wdeg can be different too, because a half reification can find
  later that it always holds. A program that calls the `compute_domains` function of one of these
  propagators directly must give a state block of two cells for each variable (`get_state_sz`).
- **`fzn-nucs` is faster on models with a wide linear constraint: up to 1.66 times more choices per second.** A linear
  constraint of more than 100 terms is often the definition of the objective, and its propagator read all the terms at
  each call. `int_lin_eq`, `int_lin_le`, `int_lin_ge` and `bool_clause` now make about sqrt(n) partial sums of about
  sqrt(n) terms, and the sum of these. On MiniZinc Challenge instances, `BacktrackSolver` makes 1.66 times more choices
  per second on `spot5`, 1.58 on `community-detection`, 1.37 on `gbac`, 1.33 on `nside`, 1.11 on `jp-encoding`, 1.04 to
  1.11 on `sdn-chain`, and 0.99 to 1.04 on 8 others. With `-f`, `LcgSolver` learns shorter clauses, because one literal
  on a partial sum replaces the literals of its terms. In 15 s, the median objective of 4 runs goes from 9,494 to 2,467
  on `gbac` and from 284,366 to 267,322 on `spot5` (both minimize), and the optimum of `sdn-chain` is proved in 7.7 s
  instead of 14.5 s. On 16 instances, 7 are better, 7 have no clear difference and 2 are worse, both of `jp-encoding`
  (59,413 instead of 49,207, and 128,642 instead of 120,796, minimize). The solutions are the same. A problem that you
  make in Python does not change: only the FlatZinc adapter splits the sums.
- **Models with many decision variables are faster: up to 1.9 times with `fzn-nucs -f`.** At each choice, the variable
  heuristic scanned all the decision variables of its search, and most of them were bound. The search now gives it a
  shorter list, without most of the bound variables. The search tree does not change. On instances of the MiniZinc
  Challenge, the time of the same tree with `-f` goes from 4.24 to 2.24 s (`atp-stage2`, 1,452 decision variables), 1.49
  to 1.08 s (`sdn-chain`) and 3.42 to 2.56 s (`saeling`); with `BacktrackSolver`, `spot5` goes from 1.06 to 0.90 s and
  `sdn-chain` from 0.93 to 0.86 s. The other instances and the small models change little (2% slower to 7% faster).
- **The two solvers are faster: 5 to 24% with `BacktrackSolver`, 3 to 60% with `fzn-nucs -f`.** Numba counts the
  references to each array, and these counts stayed in the compiled code of the search loops and of the propagators. Now
  the two search loops, and all the propagators except `bin_packing_load`, `cumulative`, `cumulative_var` and
  `disjunctive`, are compiled without them. The search does not change. On instances of the MiniZinc Challenge, the same
  tree is found 1.05 (`nside`) to 1.24 (`rect-euler`) times faster with `BacktrackSolver`, 1.15 on average on 13
  instances, and 1.03 (`gbac`) to 1.60 (`atp-stage2`) times faster with `-f`, 1.11 on average on 12 instances.
  `count_eq_shifts` takes 625 ms instead of 1,085 ms, `gcc_roster` 3,207 instead of 3,756, and `queens_12` 877 instead
  of 1,008 (median of 5 runs). A custom propagator gets the same gain with the decorator `njit_no_refcount` of
  `nucs.numba_helper`. The two compiled `run_search_loop` now return only a status, and `build_function_ptrs` and
  `get_solution` do not exist any more: the solver copies the solution from its domains.
- **The two solvers are faster: 5 to 17% more choices per second with `BacktrackSolver`, up to 12% with `fzn-nucs -f`.**
  For each access `a[i]` with a signed index, Numba tests if `i` is negative, because `a[-1]` is the last cell in Python.
  These tests stayed in the compiled code of the engine (the queue, the triggers, the trails, the learned clauses), and
  of `alldifferent` and `gcc`. These parts now use unsigned indices. The search does not change. With `BacktrackSolver`,
  on 13 instances of the MiniZinc Challenge, the solver makes 1.05 (`nside`) to 1.17 (`tdtsp`) times more choices per
  second, 1.11 on average. With `-f`, on 9 of them, it makes 1.00 (`atp-stage2`) to 1.12 (`surface-based-tsp`) times
  more, 1.05 on average. The time of `queens_12` goes from 1,106 to 995 ms, and that of `gcc_roster` from 4,424 to
  3,682 ms (median of 6 runs).
- **Models with an `element` on an array of variables are faster: up to 1.5 times more choices per second.** `l[i] = v`
  was called at each change of a bound of each variable of `l`, but at most four of them matter while `i` is not fixed.
  The solver no longer makes the other calls. On MiniZinc Challenge instances, `BacktrackSolver` makes 1.43 times more
  choices per second on `surface-based-tsp`, 1.35 on `orthorio`, 1.17 on `tdtsp`, 1.16 on `collaborative-construction`,
  1.04 on `sdn-chain` and 1.01 on `multiple-constant-multiplication`. With `-f`, `LcgSolver` makes 1.51, 1.26, 1.17,
  1.12, 1.27 and 1.02 times more. The filtering is the same. With `-f`, or with dom/wdeg, the search can be different,
  because the order of the propagation queue changes. A program that calls `compute_domains_element_l_eq` or
  `compute_domains_element_l_eq_c` directly must give a state block with the cells of the guards (`get_state_sz`).
- **Breaking: `update_propagators` has a new first parameter, `state`, and `utrail_state_prefix` a new last one, `flags`.**
  `update_propagators` reads in `state` the new bounds of the variable and the guards of the propagators (see "Added").
  A custom consistency algorithm that calls it must give `state`, after the write of the domain. The array `triggers` of a
  problem now has two or three times the size: its other parts tell where the guard of each entry is. The slices that
  `triggers_offsets` gives do not change. `flags` is the `PROP_FLAG_*` of the algorithm of the propagator.
- **`regular` is 1.2 to 2.5 times faster.** For each position, it looked at all the states of the automaton in its two
  passes; now it looks only at the range of the states that the previous variables can reach. The filtering and the
  search are the same. The gain is large on automata with many states: on `datasets/fzn/nonogram` (a new model, 30 x 30,
  10 to 29 states), the time goes from 1,475 ms to 585 ms with `BacktrackSolver`, and from 372 ms to 178 ms with
  `LcgSolver`. On `regular_shifts` (6 states), it goes from 566 ms to 461 ms. With `-f`, the instance `hard_02` of
  `nonogram` (MiniZinc Challenge 2026) is solved in 20.4 s instead of 32.3 s. The state block of a `regular` is about
  half as large (see also "Fixed").
- **`eq_reif`, `neq_reif` and `leq_c` report the entailment earlier.** They report it in the call that makes the
  constraint always true, as the other comparison propagators do. Before, they made one more call when a variable
  changed. The domains and the search are the same, with fewer propagator calls.
- **`leq_c` and `add_c_eq` have exact explanations for `LcgSolver`.** They had the naive explanation: the four bounds of
  the two variables. One literal is sufficient for a new bound, and two for a failure. With `LcgSolver`, all the
  solutions of `LangfordProblem(3, 10)` take 381 ms instead of 496 ms, with 40% fewer learned literals, and the proof
  that `LangfordProblem(2, 9)` has no solution takes 159 ms instead of 196 ms.
- **`lexleq` is 7% faster on a model that it dominates.** Its four functions are now inlined. On a 6 x 9 matrix with
  ordered rows and columns, the solve time goes from 1,809 ms to 1,686 ms (median of 5 runs), with the same tree.
- **`fzn-nucs` uses the propagators for a constant in more cases.** `int_eq_reif(5, x, r)` and `bool_eq_reif(true, b, r)`,
  with the constant first, posted the propagator for two variables, and added a variable for the constant. They now
  post `ALG_EQ_C_REIF`, as `int_eq_reif(x, 5, r)` does. An element of an array of constants (`int_times(x, p[1], y)`) is
  now also a constant for the reified equalities, `int_times`, `int_div`, `int_mod`, the `count` builtins and
  `array_var_int_element`. The solutions are the same.
- **`array2set` and set comprehensions over variables compile much faster.** NuCS has no set variables, so the standard
  `nosets.mzn` makes each set an array of booleans. The standard `fzn_array_int_union` made a singleton set for each
  element and the union of all of them, and each step of the union was a new array of booleans over the universe. The
  library of NuCS now has `fzn_array_int_union.mzn` and `fzn_array_opt_int_union.mzn`: a value is in the set if and only
  if an element has this value, with one reified equality for each value in the domain of each element. On the 5
  instances of 2025/gt-sort (MiniZinc Challenge), the compilation took 19 s, 37 s and 115 s on three of them and did not
  end in 900 s on the two others; it now takes 0.8 s to 14 s, with 45% fewer constraints. In 60 s of `-f`, n7 is proved
  optimal in 0.38 s instead of 26.5 s, and with the search of the model, two instances that had no solution get one.
  Gecode, whose sets are native, proves the same optimum of n7 (79).
- **`scripts/differential_sweep.py` reports a NuCS search that stops at its time limit as an error, and skips a
  model with more than 10,000 solutions.** Before, a search that stopped at the limit of 60 s was a failure, the outcome
  of a wrong answer, and its report had the whole solution stream: seed 1380 with `--offset-index-sets` has 171,072
  solutions, passes alone in 54 s, and failed under the load of 8 processes with a report of 1.48 million lines. Now
  `IncompleteSearchError` gives an error with a message of one line, and the test still fails under pytest. Of 2,000
  seeds, 15 models have more than 10,000 solutions, and 63 with `--offset-index-sets`; the 60 seeds of the suite have
  at most 3,600.
- **Breaking: the propagator modules no longer define the contract functions whose body is shared.** 126 functions had
  one of seven bodies: `return EVENT_MASK_MIN_MAX` (50 `get_triggers_*`), `return n` (28 `get_complexity_*`), `return 1`
  (20), `return (0, 1)` (14 `get_state_*`), and three others. `nucs.propagators.propagators` now has seven shared
  functions, which the registrations use: `get_triggers_min_max`, `get_triggers_condition_min`,
  `get_complexity_constant`, `get_complexity_linear`, `get_complexity_quadratic`, `get_complexity_parameter_nb` and
  `get_state_change_report`. A program that imported a removed function, for example `get_triggers_sum_leq_c`, imports
  the shared function instead. The search does not change: an A/B on 5 FlatZinc models and `queens_12` gave the same
  trees and no measurable difference in solve or wall time.
- **`scripts/compare_solvers.py` uses only the solvers of the `minizinc` of the PATH.** It added the solvers of the
  MiniZinc IDE application, for Chuffed and CP-SAT. MiniZinc then also took the Gecode of the IDE (6.3.0) in place of
  its own (6.4.0). `shell.nix` now gives Chuffed, Choco and CP-SAT. Without it, set `MZN_SOLVER_PATH` to the
  directories of their `.msc` files. The default arms now have NuCS and Choco without and with lazy clause
  generation: `nucs` and `nucs_lcg`, `choco` and `choco_lcg`. The LCG of Choco needs Choco 5 or later.

### Removed

- **`get_triggers_neq` and `get_triggers_linear_neq_c`.** The two propagators now use the shared `get_triggers_min_max`
  and the `get_triggers_linear_eq_c` of `linear_eq_c`.
- **`EVENT_MASK_MIN_GROUND` and `EVENT_MASK_MAX_GROUND` in `nucs.constants`.** No propagator, heuristic or test used
  them. A program that used one of them writes `EVENT_MASK_MIN | EVENT_MASK_GROUND` or
  `EVENT_MASK_MAX | EVENT_MASK_GROUND` instead.

### Fixed

- **`BacktrackSolver` and `LcgSolver` now give a clear error for an empty sequence of searches.**
  For example, `searches=[]` caused NumPy to report that it needed an array to concatenate (#388).
  The solvers now check the sequence first and raise a `ValueError` that names `searches`.
  Omit `searches` to use the default search.
- **A solver could lose solutions with no error when its searches left out a variable.** The two solvers took a node with
  an unbound variable that no search chooses for a failure. For example, with x and y in 0..2, y <= x and
  `searches=[Search([0])]`, where 0 is x, the maximum of x was 0, and the search ended as a normal proof. A variable
  heuristic that returns -1 for an unbound variable gave the same result, for example `VAR_HEURISTIC_CRITICAL_RESOURCE`
  with a task on a negative resource. The solvers now raise a `ValueError` that names the unbound variables. A program
  that gets this error must add a last search on these variables, for example `Search()`. The searches can still leave
  out a variable that the propagation binds. `fzn-nucs` did not have this bug: it always adds a search on the other
  variables.
- **`fzn-nucs -f` stopped with `ValueError: need at least one array to concatenate` on a FlatZinc with no variables.**
  For example, `var 1..3: x; constraint x = 2; solve satisfy;`, where MiniZinc fixes `x` at compile time. Without
  `-f`, the same FlatZinc solved correctly. `free_search_heuristics` keeps only the searches that have variables, so a
  model with no variables gave no search, and `flatten_arrays` cannot concatenate zero arrays. The free search now
  keeps the default search when it has no search, as `search_heuristics` does. The bug was found during the timings
  of #325.
- **The FlatZinc selector `max_regret` gave arbitrary choices.** `fzn-nucs` used `VAR_HEURISTIC_MAX_REGRET`, which reads
  a table of costs, but an annotation gives no costs: the compiled code read memory outside an empty table, and two runs
  could give another first solution. The solutions were correct. In MiniZinc, `max_regret` is the difference between the
  two smallest values of a domain. The domains of NuCS are intervals, so this difference is always 1, and the selector
  is now the same as `input_order`. The bug was there since 12.1.0. A test of the clauses in the store (see "Changed")
  found it.
- **A heuristic with a table of parameters that is too small gave arbitrary choices.** `VAR_HEURISTIC_MAX_REGRET`,
  `VAR_HEURISTIC_CRITICAL_RESOURCE` and `DOM_HEURISTIC_MIN_COST` read a table. With no table, for example
  `Search(var_heuristic=VAR_HEURISTIC_MAX_REGRET)`, the compiled code read other memory, with no error. The solvers now
  raise a `ValueError` that gives the size that the heuristic needs. A program with a cost table smaller than the
  initial domains must add the missing columns, also when the propagation removes these values before the first choice.
  For a custom heuristic, `register_var_heuristic` and `register_dom_heuristic` have the new parameter
  `params_column_nb`; without it, there is no check.
- **`ALG_GCC` gave wrong solutions when a domain was not inside the values of the parameters.** The parameters are the
  first value, then the bounds of m consecutive values. With `Problem([(-1, 1)] * 2)` and the parameters
  `[0, 0, 0, 1, 1]` (the values 0 and 1, each at most once), the solutions `(0, 1)` and `(1, 0)` were lost, with no
  error: the propagator has no cells for the value -1, and read those of another value. `add_propagator` now raises a
  `ValueError` for such a domain. To leave a value free, include it with the bounds 0 and n, the number of variables, as
  `fzn-nucs` does. Tests of the change to unsigned indices (see "Changed") found it.
- **`regular` could lose solutions after 2^31 calls of one propagator.** Each call marks the states with the next number
  of a counter, which must start again at the end of the int32 range. The jitted code computed the next number in 64
  bits and did not see the end of the range, so one call reported a failure for a constraint that has solutions. At the
  speed of `regular_shifts`, about 1 million calls per second, this takes about 40 minutes. The counter now starts again
  before the end. A new test, which uses the same state for many calls, found it.
- **The comparison propagators gave wrong results when a bound passed an int32 limit.** With `b = 0` and
  `x = c = 2147483647`, `eq_c_reif` returned a consistent status and the domain `[-2147483648, 2147483646]`; without the
  JIT it raised an `OverflowError`. `leq_c`, `leq_c_reif` and `leq_c_imp` stored `y + c` or `x - c` before they tested
  it, so a sum outside int32 became a bound at the other limit, and so did `add_c_eq`. The explanation of `leq_c_reif`
  for `LcgSolver` could give a false literal. They now find the inconsistency first, and the results are the same with
  and without the JIT. A FlatZinc model rarely gets there: its unbounded integers are in +-2^27. Found when the filters
  of the 13 comparison propagators were put in one module, `nucs/propagators/comparisons.py`. A test now checks each of
  these propagators at the two limits.
- **`LcgSolver(debug=True)` stopped on a correct model with a variable two times in `leq_c_reif` or `leq_c_imp`.**
  With `b = 1` and `x` in `0..3`, `add_propagator(ALG_LEQ_C_REIF, [b, x, x], [-1])` gave an `AssertionError` in place of
  no solution. The propagator narrowed the two copies of `x` to different values, and the explanation of this failure
  had a literal that was not true. It is now the naive one: the bounds of all the variables. No wrong answer was found
  without the debug mode. The code review of the explanations of `leq_c` and `add_c_eq` found it (see "Changed").
- **A FlatZinc text that stops after `var` gave a `TypeError`.** The error was `cannot unpack non-iterable NoneType
  object`. It is now a `FznParseError` with the message `unexpected end of input`, as at the other places where the text
  can stop. A test now cuts a text after each token.
- **`lex_less` and `lex_lesseq` on two arrays of different lengths gave wrong solutions.** With
  `array[1..3] of var 0..1: a; array[1..2] of var 0..1: b; constraint lex_less(a, b);`, `fzn-nucs` found 26
  solutions, and Gecode 12. The builtins joined the two arrays, and the `lexleq` propagator cut the joined vector in
  two halves of the same length, so it compared the wrong elements. The builtins now compare the first m elements of
  each array, where m is the length of the shorter one; when these are equal, the lengths decide, as in MiniZinc. The
  code review of the change that keeps the boolean forms native found it (see "Added"): the boolean forms now go to
  the same builtins.
- **Without the JIT, a timeout stopped the search late.** With `NUMBA_DISABLE_JIT=1`, `find_best(..., timeout=0.1)` on
  a Large Neighborhood Search ended after 0.85 to 5.4 s, and up to 23 s under pytest. The deadline is a
  `threading.Timer`, and its thread did not get the GIL back while the Python restart loop ran: a sample of the stacks
  showed it still in its wait, after its 0.1 s. The solver now also compares the clock with the deadline each time the
  compiled search returns to Python (a solution, a restart, the growth of an array), so the search stops at its next
  node. The timer stays, for a descent that never returns to Python. With the JIT, the search loop releases the GIL,
  and nothing changes. Found because the four LNS tests took 28 s of the suite without the JIT, against 0.2 s each
  with it; that suite now takes 97 s instead of 125 s.

- **`scripts/warm_cache.py` did not warm `LcgSolver`, so the first `-f` run of a solver comparison included a
  compilation.** After it, the first `fzn-nucs -f` run compiled 27 functions (the search loop of `LcgSolver`, the
  clause store, the conflict analysis, the explain functions), and an optimization that restarts compiled
  `tighten_objective`. `scripts/compare_solvers.py` runs it before the first run, so the first NuCS `-f` instance of
  a round had seconds of JIT in its wall time. It now compiles all the explain functions, and solves small models
  in each mode of `fzn-nucs`: a pigeonhole model gives `LcgSolver` 15,000 conflicts, so the reduction of the
  learned clauses and the growth of the stores also compile. After it, 8 models of `datasets/fzn` in 4 modes
  compiled nothing. The new `tests/scripts/test_warm_cache.py` fails when an `fzn-nucs` run after it loads a
  function. `scripts/ab_benchmark.py` also compared the choice-point bytes of `benchmark.py` as a counter of the
  search (its list of ignored keys had `CHOICE_POINT_BYTES` for `CHOICEPOINT_BYTES`), so a change to the allocation
  showed "Same tree: no".
- **Each `minizinc --solver nucs` compile that included `globals.mzn` printed a warning about `strictly_decreasing`:**
  "overloads of `strictly_decreasing` that differ only in var/par or optionality disagree on parameter name(s)".
  The overload of the NuCS library (`redefinitions.mzn`) named its parameter `x`, and those of MiniZinc name it
  `xs`. It now names it `xs`. The constraint still reaches the native `strictly_increasing` propagator.
- **A propagator registered with `reports_changes=True` and no `get_state_fct` could lose solutions.** The engine
  writes the change report in the first hint cell of the state block, but the default block had no cell, so the report
  went into the state of the next propagator. With such a propagator for `x0 <= x1`, before a `count_eq_c` on 17
  variables, the search found 120 solutions in place of 121; without the JIT it raised an `IndexError`. The default
  block now has the report cell when `reports_changes` is true, so `get_state_fct=get_state_change_report` is no
  longer necessary. When the `get_state_fct` that is given reserves no hint cell, the init of the problem now raises a
  `ValueError`. The index of the cell is the new constant `STATE_REPORT` of `nucs.constants`, for a block with no
  trailed cell. No propagator of NuCS was affected: each one gave its `get_state_fct`. Found when the registrations
  were simplified.
- **`minizinc --solvers` showed "NuCS 14.1.0" for each release since 14.1.0 when `MZN_SOLVER_PATH` gave the `share`
  directory of the package.** The file `nucs/fzn/share/nucs.msc` has a copy of the version, and only
  `scripts/bash/build.sh` updated it, which the publication to PyPI does not run. The release now updates the file, and a
  test compares it with the version of the package. Only the label was wrong, and `fzn-nucs --register` always wrote the
  correct version.
- **`scripts/compare_solvers.py` reports the crash of a solver as `ERROR`.** For a crash of Choco, MiniZinc prints
  `=====UNKNOWN=====` and gives the exit code 0, as for a run that reaches the cap. The script then reported `UNKNOWN`
  with no note, so the crash looked like a search with no result. A round on 16 instances showed it: Choco 6.0.5 with
  `-lcg` stopped after 0.5 s on `gbac` ("Power constraint is not supported in LCG mode"). A solver with no complete
  answer runs until the cap, so the script now reports a run that stops before it with no answer as `ERROR`, with the
  last error line in the note. A run that fails after a solution keeps `SAT`, and gets a note.

## 20.2.0

### Added

- **`fzn-nucs -s` prints the statistics that the FlatZinc specification names, before its own counters.** The
  tools of MiniZinc (the IDE, minizinc-python, benchmark scripts) read `solutions`, `nodes`, `failures`,
  `restarts`, `peakDepth`, `propagations`, `variables`, `propagators`, `initTime` and `solveTime` for each solver,
  and NuCS printed none of them. `nodes` are the choices, `failures` are the conflicts of `LcgSolver` or the failed
  propagator calls of `BacktrackSolver`, and the times are in seconds. The counters of NuCS follow with their names.
- **`fzn-nucs -r SEED` sets the seed of `indomain_random`.** `-r` was accepted and ignored, and the solver
  configuration did not declare it, so MiniZinc did not pass it. `seed_random`
  (`nucs.heuristics.domain.random_value_dom_heuristic`) seeds the generator of the jitted code, which `random.seed`
  in Python does not. The seed is from 0 to `RANDOM_SEED_MAX` (2^32 - 1): the generator of Numba takes a larger or
  a negative one modulo 2^32, so `fzn-nucs` refuses it with a usage error. `run` (`nucs.fzn.runner`) takes
  `random_seed` and `start_time` (for `initTime`).
- **`fzn-nucs` follows the `warm_start` annotations.** They were ignored. Their values, on the solve item and inside
  `seq_search` and `warm_start_array`, become the first saved values of the solver (`warm_start_values` in
  `nucs.fzn.search_annotations`). With `-f`, `LcgSolver` tries them through `DOM_HEURISTIC_SAVED_VALUE`. In a fixed
  search and with `-f --no-lcg`, a `warm_start` is a search over its variables with that heuristic. Inside a
  `seq_search` it keeps its place. On the solve item it is a hint: the search annotation keeps its variables and its
  selectors, and the warm start takes the variables that no search annotation lists. In each mode the first
  solution of `solve :: warm_start(x, [9, 7, 5, 3, 1]) satisfy` with `x` all different and summing to 25 is the warm
  assignment. The search stays complete: the differential test now adds a random warm start to a third of its models.
- **The solver configuration has the tag `lcg`**, as those of Chuffed and OR-Tools CP-SAT: `minizinc --solvers`
  lists NuCS as `(org.nucs.nucs, cp, lcg, int)`. Run `fzn-nucs --register` again to update a registered
  configuration.

## 20.1.3

### Fixed

- **A MiniZinc model with `pow(x, y)` on a variable exponent `y`, or with `xorall`, stopped with `=====ERROR=====`.**
  `int_pow` and `array_bool_xor` are FlatZinc builtins (`flatzinc_builtins.mzn`), so MiniZinc never decomposes
  them, and NuCS had no handler for them: `fzn-nucs` said "constraint 'int_pow' is not supported". The NuCS
  library (`redefinitions.mzn`) now defines both with constraints that NuCS supports. `array_bool_xor` is the sum of
  the Booleans equal to `2 * k + 1`. `int_pow` is an `element` over the values of `y`, whose entry for each value is
  the power with that constant exponent, as in the library of Gecode, with three changes: it excludes `x = 0` with
  `y < 0` itself (a direct call of `int_pow(0, -1, z)` gave a solution in Gecode); no entry makes a product larger
  than the bounds of `z` (with Gecode, `x` in `0..2` and `y` in `0..40` give a product out of int32); and an entry
  that `y` can not take has a value that `z` can not take, so no Boolean stays free and an enumeration finds each
  solution once. The array has one entry for each value between the bounds of `y`, so `y` needs a small domain. A
  `pow(x, y)` whose powers can pass int32 still stops: MiniZinc's `pow` gives its result the bounds of the powers
  before it calls `int_pow`. A constant exponent did not change: MiniZinc writes it as a product. The two builtins were found by a comparison of `flatzinc_builtins.mzn`
  with the builtins of NuCS. The generator of the differential test now also makes `pow` and `xorall`.

## 20.1.2

### Changed

- **The conflict analysis of `LcgSolver` is compiled without the reference-counting runtime of Numba, as the
  propagation loops are.** Its inline helpers counted a reference to each array that they took, at each literal
  of each explanation: on `community-detection` `-f`, these calls took 27% of the time. With `fzn-nucs -f` (30 s, the
  median of 3 runs), the conflicts per second go from 6,253 to 11,166 on community-detection (1.79 times), from
  11,009 to 14,584 on gbac (1.32 times) and from 33,324 to 36,267 on tdtsp (1.09 times); multiple-constant-
  multiplication does not change. The search does not change.
- **`leq_c_imp` (`b -> x <= y + c`) wakes on the rise of `x` and the fall of `y` only.** It woke on both bounds of
  `x` and `y`, but its rules read only the lower bound of `x` and the upper bound of `y`: the other two events could
  only entail it. The pruning does not change. FlatZinc posts it for `int_lin_le_imp` and for the half-reified
  orders (`int_le_imp`, `int_lt_imp`, `int_ge_imp`, `int_gt_imp` and their `bool_` forms). With `fzn-nucs -f` (30 s, the median of 3 runs), the conflicts per second go from 22,057
  to 27,033 on rect-euler (1.23 times) and from 18,521 to 19,791 on kitchen (1.07 times); with `-f --no-lcg`, the
  choices per second go from 56,287 to 79,279 on rect-euler (1.41 times) and from 23,990 to 27,069 on saeling (1.13
  times). The other medium instances that post it do not change.
- **`relation` keeps the bounds of its valid tuples in its state block.** It made a new array at each call. On spot5,
  where `relation` makes 86% of the calls, the choices per second with `-f --no-lcg` (30 s, the median of 3 runs)
  go from 22,372 to 24,334 (1.09 times), with the same solutions in the same order. With `-f`, the conflicts per
  second go from 11,371 to 12,319 (1.08 times).
- **The energetic reasoning of `cumulative` and `cumulative_var` skips the intervals where no task can move.** A task
  moves on an interval only when its energy there is more than the slack of the interval, and that energy is at most
  `h * p`: the loop over the tasks is skipped on each interval whose slack is at least the largest `h * p`. The
  pruning does not change. `diffn_packing` solves in 167 ms against 180 ms (0.925 times, the same tree). On nside,
  where energetic reasoning takes half of the time and never prunes (30 s, the median of 3 runs), the choices per
  second with `-f --no-lcg` go from 1,273 to 1,351 (1.06 times), and the conflicts per second with `-f` from 187 to
  399 (2.13 times), with the same solutions in the same order.

## 20.1.1

### Fixed

- **A MiniZinc model with `x div y` on a variable divisor `y` stopped with `=====ERROR=====`.** `int_div` is a
  FlatZinc builtin, so MiniZinc never decomposes it, and NuCS supported only a constant divisor. Now a variable
  divisor gets a decomposition: `x = p + r` with `p = q * y`, `abs(x) = abs(p) + abs(r)` (so `r` has the sign of `x`
  and the quotient rounds toward zero), `abs(r) <= abs(y) - 1` (so `q` is the quotient, and `y = 0` is forbidden),
  and the redundant `abs(p) = abs(q) * abs(y)`, which bounds `q` also when `y` can change sign. Each new domain is
  inside the bounds of `x` or `y`, so no product of bounds can go past int32. On the models of the pull request, the
  tree has about the size of the tree of Gecode's native propagator. A constant divisor keeps `ALG_DIV_C_EQ`. The
  generator of the differential test now also makes `div` and `mod` on a variable divisor.

## 20.1.0

### Added

- **`scripts/differential_sweep.py` runs the differential test of NuCS on many seeds.** The test
  (`tests/fzn/test_differential.py`) solves small random MiniZinc models with Gecode and Chuffed, and with NuCS with
  and without `--lcg`, and compares the answers. The suite runs 60 seeds; the script runs a range of seeds in
  parallel (2,000 seeds in 4 to 6 minutes with 8 processes) and gives the model of each seed where NuCS does not
  agree. With `--offset-index-sets`, the models put their globals on arrays whose index sets start at -1, 0 or 2, as
  the new test `test_solve_random_model_on_offset_index_sets` does. Set `MZN_SOLVER_PATH` when `minizinc` does not
  list Chuffed.

### Fixed

- **`bin_packing_load` accepted an item on a value that is not a bin.** With `array[1..2] of var 0..5: load` and
  `array[1..3] of var 0..3: bin`, NuCS also gave the solutions where an item is in bin 0 or 3, and counted that item
  in no load: 64 solutions instead of 8. MiniZinc requires `bin[i] in index_set(load)`. The propagator
  now limits each item to the bins at its first call, and the explanation of `LcgSolver` gives no row for a bound
  that only puts an item in the bins. The offset sweep of `scripts/differential_sweep.py` found it (74 of 2,000
  seeds, with the generator of #275).
- **`count_eq_c`, `count_leq_c` and `count_geq_c` accepted a constant count outside `0..n`.** With fewer than 16
  variables, `count(x, 2) = -1` gave the solutions of `count(x, 2) = 0`, and `count(x, 2) = 4` on 3 variables gave
  those of `count(x, 2) = 3`; `count_leq_c` with `c < 0` and `count_geq_c` with `c > n` were the same. Only the path
  with a live set (16 variables or more) tested the counts before its scan. The path with no live set now makes
  the same test. MiniZinc posts a negative count when the compilation fixes it, as it did for a
  `global_cardinality` of the offset sweep of #275.
- **`count(x, v) <= k` and `count(x, v) >= k` gave wrong solutions in MiniZinc models.** MiniZinc defines
  `count_leq(x, y, c)` as `c <= count(x, y)`, and posts `count(x, v) <= k` as `fzn_count_geq(x, v, k)`. The
  FlatZinc builtins read the two names the other way round: `count(x, 1) <= 1` on 3 variables in `0..1` gave the 7
  assignments with at least one 1, instead of the 4 with at most one. The NuCS files of `at_most` and `at_least` used
  the same reversed names, so these two globals were correct. Now `count_leq` posts `ALG_COUNT_GEQ_C`, `count_geq`
  posts `ALG_COUNT_LEQ_C`, and the files of `at_most` and `at_least` call the other name. **Compile each stored
  `.fzn` file again**: a FlatZinc that an earlier NuCS compiled from `at_most` or `at_least` now has the opposite
  meaning. Found when the fixes above were tested; the generator of the differential test now also makes these
  forms.
- **A MiniZinc model with `count` on a variable count or a variable value stopped with `=====ERROR=====`.** For
  example `count(x, 1) <= n` with a variable `n`, or `count(x, v) = 2` with a variable `v`. The globals library of
  NuCS keeps `count_eq`, `count_leq` and `count_geq` native for each kind of argument, but the FlatZinc builtins
  accepted only a constant value, and also a constant count for `count_leq` and `count_geq`. Now a variable count
  gets a new count variable (`count_eq`) and a comparison (`ALG_LEQ_C`), and a variable value gets one reified
  equality for each `x_i` (`ALG_EQ_REIF`) and their sum (`ALG_SUM_EQ`). The constant forms keep their propagators.
- **`scripts/fzn_benchmark.py` kept a FlatZinc that the globals library of NuCS made out of date.** It compiled a
  model again only when the model or its data was newer. Now a newer file in `nucs/fzn/share/minizinc/nucs` also
  makes it compile again: after the fix above, the cached `count_shifts.fzn` still had the old names of `at_most`
  and `at_least`.

## 20.0.0

### Added

- **A solver `LcgSolver` (`nucs.solvers.lcg.lcg_solver`), for lazy clause generation.** At each failure, it learns
  a clause from the explanations of the propagators (1UIP analysis), adds it to a store that propagates the clauses
  with two watched literals, and jumps back to the highest decision that the clause needs. It takes the searches, the
  restart policy and last-conflict of `BacktrackSolver`, and finds the same solutions and optima, with another tree.
  Its propagation is always bound consistency. `ARCHITECTURE.md` ("The solve loop of `LcgSolver`") and
  `design/proposals/lcg.md` describe it; `fzn-nucs -f` and `fzn-nucs --lcg` use it (see below).
- **An optional `explain_fct` parameter of `register_propagator`.** An explain function tells why a call of the
  propagator set a bound, or failed, with the signature `SIGN_EXPLAIN` (`nucs.propagators.propagators`). Only
  `LcgSolver` (lazy clause generation) uses it. The default, `explain_naive`
  (`nucs.propagators.explanations`), is correct for each sound propagator, so a propagator that is registered with
  no explain function does not change. The reified and half-reified comparisons (`eq_c_reif`, `eq_c_imp`,
  `neq_c_reif`, `neq_c_imp`, `eq_reif`, `eq_imp`, `neq_reif`, `neq_imp`, `leq_c_reif`, `leq_c_imp`) have exact
  explanations, of one to five literals. The linear propagators (`linear_leq_c`, `linear_geq_c`, `linear_eq_c`,
  `sum_leq_c`, `sum_geq_c`, `sum_eq_c`, `sum_eq`) explain a bound with one bound of each other term, except when the
  loop inside a call of `linear_eq_c` used a bound that the call changed: then the explanation has all the bounds.
  The element propagators (`element_l_eq`, `element_l_eq_c`, `element_eq`) explain a bound of the index by the
  indices that are cut, and a bound of the value by the elements that the index can still take.
  The global cardinality constraint (`gcc`) explains a bound by one interval of values that the other variables
  fill, or that too few other variables can reach; a failure keeps the naive explanation.
  `max_eq` and `min_eq` explain a bound of the extremum by the bounds of the terms, and a bound of a term by the
  extremum and the other terms.
  `mul_eq` explains by deletion: of the bounds that the call read, it keeps only those without which the propagator
  no longer forces the bound.
  `alldifferent` explains a bound by a Hall interval, which the other variables fill, and a failure by an interval
  with more variables inside than values.
  `regular` explains a bound, or a failure, by the edges of the layered graph that the bounds cut: it follows the
  dead states away from the cut layer, and writes a bound only where an edge from a dead state reaches a live one.
  `bin_packing_load` explains a literal by one bin, which proves it by exact subset-sum reasoning, or by the total
  weight of the items.
  `disjunctive` explains a failure by an overload, and a bound by the edge finding, the detectable precedences or
  the not-first with the fewest tasks; a literal that only the chain of these rules in one call gives is explained by
  deletion, with the propagator as the test.
  `count_eq` explains a bound of the counter by enough x fixed to the value, or enough x that exclude it, and a bound
  of an x by the bound of the counter and the other x.
  `circuit_chains` explains a bound by the fixed successors that rule out each label it skips (a fixed predecessor,
  or a fixed chain that would close too early), and a failure by a self-loop, a shared successor, a short fixed
  cycle or a node with no possible successor; a literal that a later pass of its loop in one call gives is explained
  by deletion. On tsp gr17 and gr21, `LcgSolver` is 3.5 and 3.7 times faster, with 3 times fewer choices.
- **The options `--lcg` and `--no-lcg` of `fzn-nucs`, and a parameter `lcg` of `nucs.fzn.runner.run`.** With
  `--lcg`, `LcgSolver`, which learns a clause from each failure and backjumps, solves the model instead of
  `BacktrackSolver`, also when the search follows the annotations of the model: the search of the model and the
  restart options do not change. `LcgSolver` is the default of `-f` (see "Changed"), and `--no-lcg` keeps
  `BacktrackSolver`. With `-f`, `LcgSolver` uses `VAR_HEURISTIC_ACTIVITY` for the variables and
  `DOM_HEURISTIC_SAVED_VALUE` for their values, instead of dom/wdeg and the smallest value; last-conflict and Luby
  restarts (scale 500) stay the defaults. The solver configuration declares the two options to MiniZinc
  (`minizinc --solver nucs --lcg model.mzn`): run `fzn-nucs --register` again after the upgrade.
  The propagation of the learned clauses visits only the watches of the literals that a bound change makes false: on
  atp-stage2 and tdtsp (MiniZinc challenge), the mode makes 3.2 and 2.8 times more choices per second than before,
  and proves the optimum of atp-stage2 in 93 s instead of about 480 s. The conflict analysis finds the row of a
  literal by a search in O(log n) on the changes of its bound, with jump pointers: tdtsp makes 2.3 times more choices
  per second again, and atp-stage2 is proved in 81 s. The reduction of the clause store deletes first the clauses
  that the search did not use since the last reduction, and keeps a clause of LBD 2 or less only when the search used
  it: tdtsp `-f` makes 1.37 times more choices per second, and atp-stage2 is proved in 68 s instead of 81 s.
- **A variable heuristic `VAR_HEURISTIC_ACTIVITY`, and a parameter `activity_decay` of `LcgSolver`.** The heuristic
  chooses the unbound variable with the highest activity (VSIDS), then the smallest domain, then the first variable.
  The conflict analysis of `LcgSolver` raises the activity of each variable of a conflict, once, and then multiplies
  the increment by `1 / activity_decay` (0.95 by default), so that the recent conflicts count more. The nogood of the
  decisions, which only blocks a path, raises nothing. The activities
  have the layout of the failure weights (`nucs.solvers.weights`), which also gives `weights_add` and `weights_grow`,
  the two steps of `weights_bump`. With `BacktrackSolver`, the activities stay equal, and the heuristic chooses as
  `VAR_HEURISTIC_SMALLEST_DOMAIN`.
- **A domain heuristic `DOM_HEURISTIC_SAVED_VALUE`: phase saving, adapted to bounds.** Each solver keeps a saved
  value for each variable (`saved_values`, `SAVED_VALUE_NONE` before the first one): its value in the last solution
  and, in `LcgSolver`, its value when a backjump or a restart last unbound it. The heuristic decides x = the saved
  value inside the domain, x = the nearest bound outside it, and splits the domain at the middle when the variable
  has no saved value. With `BacktrackSolver`, it is solution-based phase saving (the `--sbps` of Chuffed).
- **Three options for the examples: `--last-conflict`, `--restart` and `--time-limit`.**
  - `--last-conflict` / `--no-last-conflict` turns last-conflict reasoning on or off. Without it, each example keeps
    its own default: on for `alphanumeric`, `cryptarithmetic`, `employee_scheduling`, `magic_sequence`,
    `sports_tournament_scheduling` and `tsp`, off for the others.
  - `--restart POLICY[,SCALE[,BASE]]` sets the restart policy, with the syntax of `fzn-nucs --restart`, e.g.
    `--restart luby,100`. Without it, each example keeps its own policy: Luby with a scale of 100 for
    `magic_square`, no restarts for the others.
  - `--time-limit MS` stops the search after a number of milliseconds, as `fzn-nucs -t` does. An optimization
    returns the best solution that it found. `timeout_from_args` gives the budget in seconds, for an example that
    calls the solver itself.
- **`scripts/ab_benchmark.py` compares the speed of two commits.** It applies the protocol of
  `design/benchmarking.md`: one git worktree and one new Numba cache for each commit, a warm-up run, a control model,
  the two orders of the runs, an environment variable of random length for each run, and the median. It tells if
  the difference is a result, and if the two commits search the same tree.
- **`scripts/compare_solvers.py` compares NuCS with other MiniZinc solvers.** It runs each arm (a solver and its
  flags) on each instance of a list, writes one CSV and one JSON of statistics for each round, and gives the tally of
  each arm against a reference arm. It also reports each proof that another arm contradicts. It prevents the errors of
  earlier rounds: the computer sleeps, CP-SAT gives nothing at the cap without `-i`, MiniZinc runs another copy of
  NuCS, and Choco prints an objective with no solution.

### Removed

- **`TYPE_DOM_HEURISTIC`, `TYPE_VAR_HEURISTIC` and `TYPE_CONSISTENCY_ALG`.** Nothing used these Numba function types,
  and no document gave them. The signatures `SIGN_DOM_HEURISTIC`, `SIGN_VAR_HEURISTIC` and `SIGN_CONSISTENCY_ALG`
  stay.
- **The module `nucs.examples.tsp.total_cost_propagator`.** Nothing imported it; the only reference was code
  commented out in `tsp_problem.py`, which goes too.
- **`Problem.algorithms`, `Problem.priorities` and `Problem.init_priorities`.** `Problem.propagator_infos` replaces
  the two arrays (see "Changed"): use `problem.propagator_infos[:, INFO_ALGORITHM]` and
  `problem.propagator_infos[:, INFO_PRIORITY]`. `Problem.init_propagator_infos` replaces `Problem.init_priorities`.

### Changed

- **`fzn-nucs -f` solves the model with `LcgSolver`.** On the 16 medium instances of the MiniZinc challenge 2026
  (120 s), the free search of `LcgSolver` finds a better result than the free search of `BacktrackSolver` on 11, and a
  worse one on 3 (nside, spot5, and tdtsp, where `BacktrackSolver` proves the optimum in 82 s); on four of them
  (nonogram, orthorio, sdn-chain, surface-based-tsp), only `LcgSolver` finds a solution. To get the free search of
  before, give `-f --no-lcg` (`lcg=False` for `nucs.fzn.runner.run`). The annotated search keeps `BacktrackSolver`.
  `search_options` (`nucs.fzn.search_annotations`) takes the `lcg` of the command line, and returns the resolved one
  after the restart policy.
- **Breaking: a domain heuristic takes the argument `saved_values`, after `variable`.** `SIGN_DOM_HEURISTIC` has the
  new int64 array: the saved value of each variable, or `SAVED_VALUE_NONE` (`nucs.constants`). A custom domain
  heuristic must add the parameter; `docs/source/heuristics.rst` gives the signature. As for the activities, the
  saved values have an argument of their own.
- **Breaking: a variable heuristic takes the argument `variable_activity`, after `propagator_weights`.**
  `SIGN_VAR_HEURISTIC` has the new float64 array: the activity of each variable, then the increment and its growth.
  A custom variable heuristic must add the parameter; `docs/source/heuristics.rst` gives the signature. The
  activities have an argument of their own, not cells in `propagator_weights`, so that each array keeps one meaning
  and an old heuristic fails at compile time instead of reading the wrong cells (design/proposals/lcg.md, 8.2,
  question 2).
- **Breaking: the arrays `algorithms` and `priorities` became one array, `propagator_infos`.** It has one row of
  uint8 cells for each propagator, with the columns `INFO_ALGORITHM`, `INFO_PRIORITY` and `INFO_COPIES` of
  `nucs.problems.problem`. `INFO_COPIES` is 1 for a propagator that has a variable more than once (see the fix of
  the copies under "Fixed"). These changes follow:
  - `SIGN_CONSISTENCY_ALG`, `run_search_loop`, `backtrack` and `update_propagators` take `propagator_infos` where they
    took `priorities` (and `algorithms`). A custom consistency algorithm must change its signature;
    `docs/source/consistency.rst` says how.
  - `Problem.algorithms`, `Problem.priorities` and `Problem.init_priorities` are removed (see "Removed").
  - `buckets_add` takes the bucket of the element, not an array of priorities, and `buckets_empty` takes the number
    of elements.
  - `offsets` keeps its four columns (`OFFSETS_WIDTH` is 4).

- **`count_eq_c` reports the calls that change no domain**, as `count_eq`, `count_leq_c` and `count_geq_c` already do.
  The engine then skips the write-back scan for these calls. On the new dataset model `count_eq_shifts`, a 120-long
  roster with exact quotas (2.8M calls, 83% of them with no change), the solve is 1.087× faster (1,116 ms to 1,027 ms,
  7 runs in each order). The sports example, which posts `count_eq_c` at arity 4 to 6, does not change (1.002×). All
  statistics are the same. The state block of `count_eq_c` now starts its hint suffix with the report cell, as the
  state blocks of its siblings do.
- **Last-conflict is on by default in four more examples.** A sweep of all the examples, with and without
  last-conflict, found smaller trees and the same answers in `alphanumeric` (112 choices instead of 3,071),
  `cryptarithmetic` (399 instead of 737 on donald), `employee_scheduling` (405 instead of 1,245, for the same
  optimum) and `sports_tournament_scheduling` (477 instead of 965 at n=8, and 7,193 instead of 10,490 at n=10). For
  `alphanumeric` and `cryptarithmetic`, the gain stays with `--find-all`. A new test of each of these four examples
  runs its `__main__` and checks the count with last-conflict. Last-conflict stays off in the other examples: it makes
  `square` 30 times slower and `quasigroup` 3 times slower at n=12, `golomb`, `queens`, `langford` and `bacp` explore
  more nodes, and in `bibd` and `magic_square` the result depends on the instance and the mode (for `bibd`, with
  `--find-all` on (8,14,7,4,3), 1,084 choices instead of 712). `--last-conflict` turns it on for one run.
- **Four examples use other heuristics by default.** A sweep of all the examples over the pairs of variable and domain
  heuristics (2,477 runs on 43 instances), then 3 timed runs of each candidate on more instances, found:
  - `magic_sequence` splits the domains and tries the upper half first (`SPLIT_HIGH`): 9 ms instead of 105 ms at
    n=100, 134 ms instead of 5,850 ms at n=300, and 0.6 s at n=500, where `MIN_VALUE` does not finish in 20 s.
  - `sports_tournament_scheduling` selects the variable of smallest min (`MIN_EARLIEST_START`), with last-conflict:
    81 choices instead of 477 at n=8, 23 ms instead of 262 ms at n=10, and 0.5 s at n=12 and 1.5 s at n=14, where
    dom/wdeg does not finish in 20 s.
  - `langford` uses `MIN_EARLIEST_START` and `MIN_VALUE`, which fill the sequence from the left: 264 ms instead of
    735 ms at k=3, n=12, 103 ms instead of 2,075 ms at k=3, n=18, and 20 choices instead of 634 at k=2, n=20.
  - `JobShopProblem.recommended_searches`, the search of `jobshop`, uses `MIN_EARLIEST_START` instead of
    `CRITICAL_RESOURCE`: this is the Set Times scheme. In the mode of the example, it proves the optimum of la01 in
    6 ms, where `CRITICAL_RESOURCE` does not in 10 s, and it finds a schedule of la31 in 300 choices, where
    `CRITICAL_RESOURCE` finds none in 30 s. In 10 s it finds better schedules of mt20 (1186 against 1395) and la02,
    but a worse one of mt10 (1089 against 1032). The search keeps the parameters of `CRITICAL_RESOURCE`, so that
    `--var-heuristic CRITICAL_RESOURCE` selects it.

  The tests of these examples check the new counts. `--var-heuristic` and `--dom-heuristic` select the previous
  heuristics. The other examples keep theirs: the sweep found no gain that holds over their instances, or only gains
  of a few milliseconds.
- **The commands for BIBD(8,14,7,4,3) have `--find-all`**, in the README, the reference of the examples and the
  comment of `bibd/__main__.py`, so that they compute the 92 solutions that the README gives, not only the first.
- **`parse_restart` moves from `nucs.fzn.search_annotations` to `nucs.solvers.restart_policies`**, next to
  `RestartPolicy`, so that the examples can use it without the FlatZinc package. Replace
  `from nucs.fzn.search_annotations import parse_restart` with
  `from nucs.solvers.restart_policies import parse_restart`.
- **`Restarts` is now `RestartPolicy`.** The class gives one policy and its parameters, not a set of restarts.
  Replace `Restarts(...)` with `RestartPolicy(...)`.
- **The `restarts` parameter of `BacktrackSolver` is now `restart_policy`.** It takes a `RestartPolicy`, and the
  attribute `BacktrackSolver.restarts` is now `BacktrackSolver.restart_policy` too. Replace
  `BacktrackSolver(..., restarts=...)` with `BacktrackSolver(..., restart_policy=...)`.
- **The module `nucs.solvers.restarts` is now `nucs.solvers.restart_policies`.** Replace
  `from nucs.solvers.restarts import ...` with `from nucs.solvers.restart_policies import ...`.
- **`RESTART_NONE` is now `RESTART_NEVER`, and `NO_RESTARTS` is now `RESTART_POLICY_NEVER`.** The first is the name of
  the policy, the second the policy object that `BacktrackSolver` uses by default. The value of `RESTART_NEVER` stays
  `"none"`, so `fzn-nucs --restart none` does not change.
- **The modules of `BacktrackSolver` move to the subpackage `nucs.solvers.backtrack`**: `backtrack_solver`,
  `consistency_algorithms` and `bc_algorithm`. Replace
  `from nucs.solvers.backtrack_solver import BacktrackSolver` with
  `from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver`, and `nucs.solvers.consistency_algorithms`
  with `nucs.solvers.backtrack.consistency_algorithms`. `BacktrackSolver` is now a subclass of `TreeSearchSolver`
  (`nucs.solvers.tree_search_solver`), which holds the part of the search that does not depend on the propagation.
  The steps of one propagator call that `bc_algorithm` inlines (`gather_domains`, `utrail_state_prefix`,
  `record_entailment`, `count_no_change` and `update_domains`) move to `nucs.solvers.propagation_steps`. The log
  lines of the solver now come from the loggers `nucs.solvers.tree_search_solver` and
  `nucs.solvers.backtrack.backtrack_solver`.
- **The propagation queue moves to the solvers.** `nucs.buckets` is now `nucs.solvers.buckets`, and
  `update_propagators` moves from `nucs.propagators.propagators` to `nucs.solvers.propagation_steps`: a custom
  consistency algorithm imports it from there. `compute_priority`, `BUCKET_NB` and `BUCKET_FACTOR` move to
  `nucs.problems.problem`, which computes the priorities when the problem is built. Thus the problems and the
  propagators import no module of the solvers.
- **The heuristics move to two subpackages: `nucs.heuristics.variable` and `nucs.heuristics.domain`.** Replace, for
  example, `from nucs.heuristics.max_regret_var_heuristic import regret` with
  `from nucs.heuristics.variable.max_regret_var_heuristic import regret`, and
  `nucs.heuristics.min_value_dom_heuristic` with `nucs.heuristics.domain.min_value_dom_heuristic`. The registry,
  `nucs.heuristics.heuristics`, does not move: the `VAR_HEURISTIC_*` and `DOM_HEURISTIC_*` ids keep their import.
- **The module `nucs.solvers.search_arrays` merges into `nucs.solvers.tree_search_solver`**, the only module that
  uses it. `allocate_search_arrays`, `allocate_domain_buffer`, `double_rows` and `STEP_TIGHTENING_NB` keep their
  names: replace `nucs.solvers.search_arrays` with `nucs.solvers.tree_search_solver` in their imports.
- **`solve_one_step` is now `run_search_loop`**, in `nucs.solvers.backtrack.backtrack_solver`. A
  call runs the compiled loop until it must return to Python, which can be many nodes, not one step. The `SOLVER_*`
  statuses and the `SEARCH_CONTROL_*` cells are in `nucs.solvers.tree_search_solver`.
- **The module `nucs.solvers.search` is now `nucs.solvers.searches`.** Replace
  `from nucs.solvers.search import Search` with `from nucs.solvers.searches import Search`.
- **`DEFAULT_SEARCHES` is now `SEARCHES_DEFAULT`**, in `nucs.solvers.searches`, and `FREE_SEARCH_RESTART` is now
  `RESTART_POLICY_FREE_SEARCH`, in `nucs.fzn.search_annotations`. Like `RESTART_POLICY_NEVER`, the names give the kind
  of value first, then which one.
- **`OBJECTIVE_VARIABLE`, `OBJECTIVE_BOUND`, `OBJECTIVE_VALUE` and `OBJECTIVE_WIDTH` are now `BB_VARIABLE`,
  `BB_BOUND`, `BB_VALUE` and `BB_WIDTH`**, in `nucs.constants`. They index the branch-and-bound bound, which
  is now the attribute `BacktrackSolver.bb` (it was `BacktrackSolver.objective`) and the parameter `bb` of
  `backtrack` and `run_search_loop` (it was `objective`).
- **`Interruption` is now `Interrupter`, in the module `nucs.solvers.interrupter`** (it was
  `nucs.solvers.interruption`), and the attribute `BacktrackSolver.interruption` is now `BacktrackSolver.interrupter`.
  The object asks the search to stop.
- **An `Interrupter` holds two cells, one for each writer**: `Interrupter.cell` is now `Interrupter.cells`, two
  `bool` flags indexed by `INTERRUPTION_EXTERNAL` and `INTERRUPTION_DEADLINE`, and `run_search_loop` stops
  when either flag is set. The clearing of a deadline writes only its own cell, so it cannot erase an `interrupt()`,
  and the flag `Interrupter.interrupted` and the value `INTERRUPTION_NONE` are gone. The clearing waits for the timer to
  end before it writes, so the lock `Interrupter.deadline_lock` is gone too.
- **`get_domain_buffer` is now `allocate_domain_buffer`**, in `nucs.solvers.tree_search_solver`. Like
  `allocate_search_arrays`, it allocates a new array on each call.
- **`get_solution` moves from `nucs.solvers.solver` to `nucs.solvers.tree_search_solver`**, with the statuses and
  the cells of the search control that the compiled search loops share.
- **The `problem` of `Solver.__init__` is required.** It was `Problem | None`, but no solver passed `None`, and a
  solver without a problem had no `problem` attribute.
- **The trail is now the undo trail, and its names start with `utrail`.** `LcgSolver` adds a second trail, the
  implication trail, whose names start with `itrail`, so the name "trail" alone is no longer clear. Replace:
  - `trail_log`, `trail_indices`, `trail_top` and `trail_headroom` with `utrail_log`, `utrail_indices`, `utrail_top`
    and `utrail_headroom`, also as attributes of the solver;
  - `trail_push`, `trail_set` and `trail_undo` (`nucs.solvers.state`) with `utrail_push`, `utrail_set` and
    `utrail_undo`, and `trail_state_prefix` (`nucs.solvers.propagation_steps`) with `utrail_state_prefix`;
  - `CHOICE_POINT_TRAIL_MARK` with `CHOICEPOINT_UTRAIL_MARK`, `TIGHTENING_TRAIL_ENTRY_NB` with
    `TIGHTENING_UTRAIL_ENTRY_NB`, and `SOLVER_TRAIL_FULL` with `SOLVER_UTRAIL_FULL`.

  The parameter `trail` of `run_search_loop` is now `utrail_log`. A custom consistency algorithm keeps its signature:
  only the names of its parameters change. The values of the constants do not change. The log line of the solver now
  says "The undo trail starts at ...".
- **The stack of choice points has a fifth column, `CHOICEPOINT_ITRAIL_MARK`** (`nucs.solvers.choicepoints`), and
  `CHOICEPOINT_WIDTH` is now 5. `LcgSolver` writes there the size of the implication trail when a choice point
  branches, as `branch` writes the size of the undo trail in `CHOICEPOINT_UTRAIL_MARK`. `BacktrackSolver` does not use
  it. Code that allocates its own stack of choice points must use `CHOICEPOINT_WIDTH`.
- **"Choice point" is one word in the names: `choicepoint`.** Replace:
  - the module `nucs.solvers.choice_points` with `nucs.solvers.choicepoints`;
  - `choice_point_stk`, `choice_point_top` and `choice_point_init` with `choicepoints`, `choicepoint_top` and
    `choicepoint_init`, also as attributes of the solver and as parameters of the compiled functions;
  - `CHOICE_POINT_TRAIL_MARK`, `CHOICE_POINT_VARIABLE`, `CHOICE_POINT_BOUND`, `CHOICE_POINT_VALUE` and
    `CHOICE_POINT_WIDTH` with `CHOICEPOINT_UTRAIL_MARK`, `CHOICEPOINT_VARIABLE`, `CHOICEPOINT_BOUND`,
    `CHOICEPOINT_VALUE` and `CHOICEPOINT_WIDTH`, and `SOLVER_CHOICE_POINTS_FULL` with `SOLVER_CHOICEPOINTS_FULL`.

  The values of the constants do not change. In the output of `scripts/benchmark.py`, the label `CHOICE_POINT_BYTES`
  is now `CHOICEPOINT_BYTES`.
- **The names that end with `_size` now end with `_sz`.** The parameter `utrail_size` of `utrail_push`, `utrail_set`
  and `tighten_at` (`nucs.solvers.state`), and of `utrail_state_prefix`, `record_entailment` and `update_domains`
  (`nucs.solvers.propagation_steps`), is now `utrail_sz`. The parameter and the attribute `group_size` of
  `SocialGolfersProblem` are now `group_sz`. Code that gives these parameters by position does not change.

### Fixed

- **`x != y` and `x != c` could accept two equal values at an int32 limit.** When the propagator removed the value
  from a domain that held only this value, it stepped a bound past the int32 limit, and the bound wrapped around.
  For example, with x and y both fixed to 2147483647, `neq` gave the solution [2147483647, 2147483647]. With both
  fixed to -2147483648, `neq_imp` changed the domain of y to -2147483647..2147483647. Now a domain that holds only
  the removed value is an inconsistency. The fix is in `neq`, `neq_imp`, `neq_reif`, `eq_reif`, `neq_c_imp` and
  `neq_c_reif`.
- **A model with no variable stopped with a Numba typing error.** `Problem.initial_domains` had the shape `(0,)`
  instead of `(0, 2)`. A FlatZinc model has no variable when the compilation fixes them all, for example
  `[-3, 1, 1, 1][x2] = x1` with x2 in -3..1. Now the one solution, which is empty, is found. The differential tests of
  the LCG work found it in 1 of 5,000 random models.
- **`value_precede` could accept a solution where t comes first.** The propagator declared the constraint entailed
  when it found s fixed, although a position before it could still be t: an interval domain cannot remove a value
  inside it. The propagator was then never called again. For example, `value_precede(0, 3, [x3, x2, x1, x4])` over
  0..4 gave 393 solutions instead of 353, among them x3 = 3, x2 = 0. Now a fixed s entails the constraint only when
  no position before it can be t. The tests of the propagator did not find it: their search fixed the positions in
  order, and t was always the largest value. The differential tests of the LCG work (Gecode and Chuffed against
  NuCS on random small MiniZinc models) found it in 7 of 2,000 models.
- **A propagator with a variable more than once could give a wrong solution.** The propagator sees each copy of the
  variable as a variable of its own, so it can narrow the copies to different bounds, even to bounds with no common
  value, and still not fail. The write-back wrote the copies one after the other: a later copy could undo the
  narrowing of an earlier one, and a copy that fixed the variable hid the later copies. With an idempotent propagator,
  nothing called the propagator again. For example, with `count_eq` on `[x0, x1, x2, x1]` (x1 is the number of 1 in
  `[x0, x1, x2]`), x0 = 0, x1 in [0, 1] and x2 = 1, there is no solution, but `BacktrackSolver` gave `[0, 0, 1]`. On
  300 random small models with a variable twice, 14 gave wrong solutions: 10 with `linear_eq_c` and 4 with
  `count_eq`.
  `Problem.init` now marks these propagators in the `INFO_COPIES` column of `propagator_infos`. For them only,
  `bc_algorithm` uses `update_domains_of_copies`: each copy is intersected with the current bounds, an empty
  intersection is a failure, and the propagator is called again after its own writes. The other propagators
  do not change. The magic_sequence example has such propagators: with `-n 100`, it makes 19 choices instead of 20,
  and 3% fewer propagator calls. A custom consistency algorithm that writes the domains of a propagator with
  `tighten_at` must read `INFO_COPIES` too.
  The triggers also registered only the watcher of the first copy: a copy with a wider watcher (another sign, or a
  zero coefficient on the first copy of a linear constraint) never woke the propagator. A variable now gets the union
  of the watchers of its copies (`variable_trigger` in `nucs.problems.problem`). And the write-back of copies calls an
  idempotent propagator again only when a copy is wider than the final bounds. On 600 random small models with a
  variable twice in `count_eq`, `linear_eq_c`, `linear_leq_c`, `linear_geq_c` or `alldifferent`, 27 gave wrong
  solutions before these fixes, 2 with the write-back of copies alone, and none now.

- **The Golomb consistency algorithm could lose the optimum, or return a ruler that is not a Golomb ruler.** It
  computes a lower bound for the distances after the first unbound mark from the distances that are already used. To
  find these, it read a range of row-major indices, which also holds the distances to marks that are not yet bound,
  and it counted their lower bounds as used. The bound was then too high. With `--dom-heuristic MAX_VALUE`, n=8 gave
  35 instead of 34. With `--var-heuristic SMALLEST_DOMAIN --dom-heuristic SPLIT_LOW`, n=10 gave a ruler of length 50,
  with 18 - 1 = 25 - 8: the bound emptied a domain, and nothing reported the failure. The algorithm now reads the
  used distances from the bound marks, and fails when a bound empties a domain. With all the pairs of heuristics that
  need no parameters, n=5 to 8 now give the known optimum. The default search finds the same optima with 0.1% to
  0.9% more choices (11,241 instead of 11,142 at n=10, 217,287 instead of 216,725 at n=11).
- **`inverse` could make a domain larger instead of failing.** When `prev[j]` was fixed to `i`, it set `next[i]` to
  `j` without testing that `j` was in the domain of `next[i]`. When it was not, the constraint had no solution, but
  the propagator gave back the values that another propagator had removed, and reported no failure. The answers stay
  correct, because the other propagators run again on the larger domain and fail. But the failure comes later: the
  tsp example finds the same optimum with fewer choices (35,269 instead of 45,208 on gr17 with the default search),
  and the quasigroup example also changes (301 choices instead of 201 at its default arguments).
  `PermutationProblem` (thus `CircuitProblem`), `LatinSquareRCProblem`, the dual model of `QueensProblem` and the
  FlatZinc builtin `inverse` post this propagator. The
  brute-force test of the propagators now also checks that no propagator makes a domain larger. Only `inverse` did.

## 19.0.0

### Removed

- **`nucs.solvers.state.tighten`.** It was `tighten_at` with the trail size loaded from `trail_top` before and
  stored back after, kept for the callers off the propagation loop. Those callers now do the load and the store
  themselves, so there is one write barrier. A custom consistency algorithm that called `tighten` calls `tighten_at`
  as `docs/source/consistency.rst` shows.

### Changed

- **`Solver.timed_out` is now `Solver.interrupted`.** A timeout and `interrupt()` both set it, so the old name said
  less than the attribute means: the search was cut, and what it found is not proven. Replace `solver.timed_out` with
  `solver.interrupted`.
- **`update_propagators` takes a propagator not to wake, `skip_prop_idx`, as its last argument.** The propagation loop
  had its own two copies of the trigger walk, one that skipped the idempotent propagator whose writes it was
  scheduling and one that did not; it now calls `update_propagators` with that propagator or -1. A custom consistency
  algorithm passes -1.
- **The solver logs its settings by name.** At INFO, the problem gives its unbound variables and its propagators by
  type, and the solver gives each search with its variables as runs (`0..33`) and its heuristics by name, the
  consistency algorithm by name, the restarts, last-conflict, the weight decay, and, when a search starts, the
  objective, the optimization mode and the timeout. `str(FlatSearches)` changes with it;
  `FlatSearches.searches_as_printable()` gives one line for each search.
- **The search annotations of the FlatZinc adapter have their own module, `nucs.fzn.search_annotations`.**
  `restart_policy_of`, `parse_restart`, `search_options`, `search_heuristics`, `free_search_heuristics` and
  `FREE_SEARCH_RESTART` move there from `nucs.fzn.runner`, which keeps the solve and the printing. The tests of
  `tests/fzn/test_builtins.py` that were about other modules move to `test_model.py`, `test_runner.py`,
  `test_main.py`, `test_search_annotations.py` and `test_output.py`.
- **The compiled search loop has its own module, `nucs.solvers.search_loop`.** `solve_one_step`, the `SOLVER_*`
  statuses and the `SEARCH_CONTROL_*` cells move there from `nucs.solvers.backtrack_solver`, which keeps the
  Python driver, `BacktrackSolver`. `get_domain_buffer` moves to `nucs.solvers.search_arrays`. The old import of
  `solve_one_step` from `nucs.solvers.backtrack_solver` still works.

### Fixed

- **A second search on a solver that had optimized started from a stale root.** `OPTIM_RESET` tightens the
  objective at the root, and backtracking never undoes that. A `solve()` or `optimize()` after an optimization that
  ran to its proof searched under the old bound and could find nothing. Each search now starts with the same reset to
  the root that a restart does, keeping the propagator weights.

## 18.0.0

### Fixed

- **`--var-heuristic` and `--dom-heuristic` did nothing in the `square` and `jobshop` examples.** These examples give
  their own searches, and the solver ignored the heuristics when it had searches. The heuristics of the command line
  now replace those of every search of the example.
- **`timed_out` was set for a search that had finished.** Between two solutions, the solver checked the clock before
  it moved on from the solution. So when the consumer kept the last solution past the budget, an enumeration that
  had found every solution, or an optimization whose optimum was one step from its proof, was reported as cut short.
  For `fzn-nucs` this could drop the `==========` line. Now the timer of the timeout is the only check of the budget: it
  stops the next call of the compiled search at its first node, so a search that has nothing left ends normally.

### Removed

- **The `decision_variables`, `var_heuristic`, `var_heuristic_params`, `dom_heuristic` and `dom_heuristic_params`
  parameters of `BacktrackSolver`.** They said the same thing as `searches`, and when a call gave both, the solver
  used `searches` and ignored the others. Give a list of `Search` in their place:

  ```python
  # 17.x
  solver = BacktrackSolver(problem, var_heuristic=VAR_HEURISTIC_DOM_WDEG, dom_heuristic=DOM_HEURISTIC_MAX_VALUE)
  # now
  solver = BacktrackSolver(
      problem, searches=[Search(var_heuristic=VAR_HEURISTIC_DOM_WDEG, dom_heuristic=DOM_HEURISTIC_MAX_VALUE)]
  )
  ```

  Without `searches`, the solver makes one search on every variable with the default heuristics, as before. This
  default is now `DEFAULT_SEARCHES` from `nucs/solvers/search.py`, not `None`.
- **The `restart_policy`, `restart_scale` and `restart_base` parameters of `BacktrackSolver`.** They are now one
  `restarts` parameter, a frozen `Restarts` from `nucs/solvers/restarts.py`. It checks its values when it is made,
  and its default, `NO_RESTARTS`, is no restart:

  ```python
  # 17.x
  solver = BacktrackSolver(problem, restart_policy=RESTART_LUBY, restart_scale=100)
  # now
  solver = BacktrackSolver(problem, restarts=Restarts(RESTART_LUBY, scale=100))
  ```

  In `nucs/fzn/runner.py`, `restart_policy_of`, `parse_restart`, `search_options` and `FREE_SEARCH_RESTART` give a
  `Restarts` too, not a `(policy, scale, base)` tuple.
- **The `choice_point_max_height` and `trail_max_size` parameters of `BacktrackSolver`.** Since 16.0.0 they were only
  start sizes: the solver grows the stack and the trail when they fill up, and the default sizes come from the
  problem. No benchmark model grows either array even once, so these parameters only reserved memory that nothing
  used. A call that passes one of them now raises a `TypeError`: remove the argument.

### Changed

- **The interruption and the deadline of a search are a class of their own**, `Interruption` in
  `nucs/solvers/interruption.py`. `BacktrackSolver.interruption` is now an `Interruption`: the one-cell array is
  `interruption.cell`, and `interrupted` and `deadline_lock` are attributes of the `Interruption`, not of the solver.
  `BacktrackSolver.interrupt()` does not change.
- **The flattening of the searches is a function of its own**, `flatten_searches` in `nucs/solvers/search.py`. It
  returns a `FlatSearches`, which `BacktrackSolver` keeps as `flat_searches`: `decision_variables`,
  `variable_searches` and the arrays of the heuristic parameters are attributes of it, not of the solver.
- **The layout of the state and the start sizes of the trail and the stack are a function of their own**,
  `allocate_search_arrays` in `nucs/solvers/search_arrays.py`. `STEP_TIGHTENING_NB` moved there from
  `nucs/solvers/backtrack_solver.py`, and `TIGHTENING_TRAIL_ENTRY_NB` moved to `nucs/solvers/state.py`, next to the
  `tighten` whose writes it counts. The attributes of `BacktrackSolver` do not change.
- **`Search` is frozen.** A tuple of frozen searches, `DEFAULT_SEARCHES`, can then be the default of
  `BacktrackSolver` and of `solver_kwargs_from_args`, as `NO_RESTARTS` is for the restarts. To change a search, make a
  new one with `dataclasses.replace`. `searches` is now a `Sequence[Search]`, so a tuple is correct too.
  `search_heuristics` in `nucs/fzn/runner.py` returns `DEFAULT_SEARCHES`, not `None`, for a model without a search
  annotation.
- **The `quasigroup` and `sports_tournament_scheduling` examples branch with dom/wdeg** (`VAR_HEURISTIC_DOM_WDEG`),
  not on the first unbound variable. On quasigroup 5, the search is 14 times faster for n=10 and 30 times faster for
  n=12. On sports tournament scheduling, it is 190 times faster for n=8, and it finds a solution for n=10 in 0.4 s,
  where the old order found none in 300 s. `--var-heuristic` still overrides it.
- **The `magic_square` example branches with dom/wdeg on random values, and restarts on the Luby policy with a scale
  of 100.** Its default size is now 6, not 4. It solves n=6 to n=8 in less than 35 ms, where the old search found no
  solution in 30 s. The values are random, so the solution and the statistics change from one run to the next.
- **The `magic_sequence` and `tsp` examples use last-conflict reasoning**, with their own heuristics. magic_sequence
  is 23 times faster for n=100 and 44 times faster for n=150, and it solves n=300 in 6 s, where the old search found
  no solution in 30 s. tsp is 1.9 to 3.5 times faster on gr17, gr21 and gr24, and it finds the same optimal costs.
- **`fzn-nucs` formats a solution 3 to 6 times faster.** The model resolves the terms of its output items once, to
  NuCS variables or constants (`FznModel.output_plan`), so a solution is one NumPy gather and one join for each array,
  not one lookup in the symbol table for each term. The output does not change. `FznModel.value_of` and
  `FznModel.elements_of`, which only the formatter used, are removed.
- **NuCS supports Python 3.15.** The CI tests 3.12 to 3.15. NuCS now requires `numba==0.68.0`, the release, not the
  release candidate 0.68.0rc1.

## 17.1.0

### Added

- **A free search, `fzn-nucs -f`.** Before, `-f` was accepted and ignored. Now NuCS keeps only which variables the
  search annotations name: dom/wdeg on them, then on the other variables, with last-conflict and Luby restarts at
  scale 500. On 41 challenge instances in 60 s, it did better than the models' own searches on 11 and worse on 5,
  where a hand-tuned annotation knows the model better. On spot5 it finds 184313 where the annotated search finds
  285509, and on community-detection 204163 instead of 83456; Gecode confirms both solutions. Last-conflict won 9
  and lost 0 inside the free search; the restarts won 10 and lost 3, the three being proofs that got slower.
- **`--restart POLICY[,SCALE[,BASE]]`**, which sets the restart policy from the command line (e.g. `luby,500`) and
  replaces the model's restart annotation, and **`--no-last-conflict`**, which turns off the last-conflict default of
  `-f`. The solver configuration declares `-f`, `--restart` and `--no-last-conflict` to MiniZinc.

### Fixed

- **An `interrupt()` from a signal handler could be lost when a search with a timeout stopped.** The clearing of the
  deadline tested the interruption cell and then cleared it. A handler that ran between these two steps wrote an
  external interruption that the clear then erased, so the next search did not stop. Now `interrupt()` sets a flag
  that is never cleared, and the clearing of the deadline restores the external interruption from it.
  `interrupt()` takes no lock now, and `BacktrackSolver.interruption_lock` became `deadline_lock`.

## 17.0.0

The headline is a search that learns from failures: the dom/wdeg variable heuristic, restarts and last-conflict.
Last-conflict gives the largest gain: on MiniZinc challenge models, it proves or solves 4 instances that NuCS did
not solve in 60 s before, and proves a fifth one 200 times faster. Two extension points changed, so this is a major release.

### Migrating from 16.x

Two things can break a working 16.x program, and both fail at compile time.

#### 1. A variable heuristic takes six more arguments

They describe the constraint network and the failure weights, and come between `domains` and `params`. A heuristic
that does not need them ignores them.

```python
# 16.x
def my_var_heuristic(decision_variables, domains, params) -> int:
    ...

# 17.0
def my_var_heuristic(
    decision_variables, domains, entailed, offsets, propagator_variables, triggers, triggers_offsets,
    propagator_weights, params,
) -> int:
    ...
```

#### 2. A consistency algorithm takes `propagator_weights` after `statistics`

Pass it on unchanged to `bc_algorithm`, which records the failures in it.

```python
# 16.x
def my_consistency_algorithm(statistics, algorithm_flags, ...) -> int:
    return bc_algorithm(statistics, algorithm_flags, ...)

# 17.0
def my_consistency_algorithm(statistics, propagator_weights, algorithm_flags, ...) -> int:
    return bc_algorithm(statistics, propagator_weights, algorithm_flags, ...)
```

### Added

- **The dom/wdeg variable heuristic, `VAR_HEURISTIC_DOM_WDEG`** (Choco's `domOverWDeg`). It chooses the unbound
  variable with the smallest ratio of domain size to weighted degree: the sum of the failure weights of its live
  propagators, those that are not entailed and have another unbound variable. The weights are global and are never
  backtracked, so an `OPTIM_RESET` restart keeps them. The FlatZinc selector `dom_w_deg` now uses it: before, it
  fell back to `input_order`. On an unsatisfiable core behind 6 easy variables it makes 28 choices, where
  `first_fail` makes 395.
- **`BacktrackSolver(weight_decay=...)`**: below 1, the recent failures count more than the old ones, as in
  Gecode's AFC. The default of 1 is plain dom/wdeg.
- **`watchers(triggers_offsets, variable)`** in `nucs.propagators.propagators`: the slice of the trigger table that
  lists every propagator that watches a variable.
- **Restarts**: `BacktrackSolver(restart_policy=..., restart_scale=..., restart_base=...)` with the MiniZinc
  policies (Luby, geometric, linear, constant, none), which count failures. The weights of dom/wdeg stay across a
  restart. When optimizing, the best solution is applied again at the root; when enumerating, the restarts stop at
  the first solution. The FlatZinc runner follows the `restart_*` annotations of the solve item. A new statistic,
  `SOLVER_RESTART_NB`, counts them.
- **Last-conflict**: `BacktrackSolver(last_conflict=True)`, or `fzn-nucs --last-conflict` (also declared to
  MiniZinc). After a decision leads to a failure, the search branches on its variable first, as long as it is
  unbound. On an unsatisfiable core behind 8 easy variables with input order, it makes 234 choices instead of 1340.

### Fixed

- **A second solver on the same `Problem` found no solution.** `Problem.init` added to the count of unbound variables
  instead of counting them again, so the second solver never saw every variable bound.
- **A model with `restart_geometric` was rejected**, because its base is a float and the FlatZinc tokenizer refused
  every float literal. A float is now accepted in the arguments of an annotation, and still rejected everywhere else.

## 16.1.0

### Fixed

- **test-scheduling and yumi-dynamic flatten again.** NuCS's `fzn_cumulative` falls back to a decomposition when
  demands are variables, and that fallback was always time-indexed: one sum over the tasks per time unit of the
  whole horizon. The standard library switches to the task-indexed decomposition beyond a horizon of 5000, and the
  override had dropped that guard. test-scheduling (0/1 demands per machine) and yumi-dynamic did not flatten in
  600 s, where Gecode and Choco take 0.3 and 1.4 s; they now take 3-8 s.

- **`count_eq` could return a wrong solution.** It only compared the count's reachable range with the counter when
  a variable left the range, so a counter out of reach from the start -- x ∈ [0, 3] with a = 1 and a counter fixed
  to 2 -- was emptied without failing, and the search returned [1, 2]. Both bounds are now checked once the scan
  is done, in the live-set and the plain version.
- **`element_eq` hung the search on an index with no position left in l**, as the `element_l_eq` propagators did
  below: `find_all` on i = 4 over a list of 4 never returned. It now fails.
- **`gcc` hung the search on values of capacity 0, and was not idempotent on them.** Quimper's Hall-interval
  pointers only link an interval of values once a variable fills it; one of capacity 0 was driven below zero
  instead, which passed the Hall test and closed a cycle in the pointers that `path_set` walked forever. Such
  intervals now start out linked as full, in both upper-bound passes. The passes could also leave a bound on a
  value of capacity 0, which only another call moved off; a call now moves it and runs the passes again, which
  never happens without a capacity of 0.
- **`gcc` never reported that it wrote nothing.** Its change reporting raised the cell at each write but never
  cleared it on entry, so the engine always ran the write-back scan. It now clears it.
- **`element_l_eq_alldifferent` claimed an idempotence it did not have.** Only a fixed v lets it pin i to the l[idx]
  fixed to v, and when a call fixed v itself that rule waited for a second call the engine never makes: about 0.25%
  of random small inputs narrowed further on a second call. A pass that fixes v is now followed by one more.
- **The four `element_l_eq` propagators accepted an index with no position left in l.** An i entirely outside l's
  indices was trimmed to an empty domain and the propagator went on: `element_l_eq` and
  `element_l_eq_alldifferent` then narrowed v to the hull of no element, a `sys.maxsize` sentinel that wraps to
  arbitrary int32 bounds under the JIT, and all four returned consistency on the empty domain. They now fail.
- **`subcircuit` claimed an idempotence it did not have.** It was registered idempotent, so the engine never woke
  it on its own changes, but a second call narrowed further on about 1.5% of random small inputs — the class of
  bug behind the diffn soundness fix. It now repeats its rules until a pass fixes no successor and commits no node,
  and takes the fixed-successor rules of `circuit_chains`, adapted to self-loops: a label is ruled out when its
  node's predecessor is fixed to another node or to itself, which also takes a node's own label once another node
  is fixed to it; a chain's end cannot close it while a committed node lies outside it, and this is checked
  whenever a bound moves, not only when a successor is fixed; a fixed cycle makes every other node a self-loop.
  Each pass is O(n) with no allocation, where the old one was O(n²) with a fresh array per call. Alongside an
  alldifferent it enumerates every sub-circuit without a single failure (n = 7 to 9), with 10–20% fewer
  propagator calls. On a prize-collecting TSP (n = 15 to 30, 45 s) the objectives are unchanged, the n = 15 proof
  takes 2–3% longer with a 0.3% smaller tree, and the search rate is within 3% of the old one. It keeps its n²
  priority: at n it was queued ahead of the propagators that narrow the successors and called 2.8–3.4× as often.

### Changed

- **`seq_precede_chain` and fixed-count `global_cardinality` reach native propagators from MiniZinc.**
  `seq_precede_chain(x)` is `value_precede_chain` over `1..ub(x)`, so the NuCS globals library now redirects it
  there instead of letting MiniZinc post a running maximum of about 2n constraints: on community-detection-2021,
  100 `int_max` and 98 `int_lin_le` become one chain. `global_cardinality` with fixed counts -- the usual case, and
  the one `global_cardinality_closed` reaches -- is `global_cardinality_low_up` with equal bounds and now uses the
  native GCC instead of one `count` per value; variable counts keep the standard decomposition. Neither changes a
  60 s result on the challenge models that use them (community-detection-2021, elitserien).

- **`gcc` recognises when it is entailed.** Every assignment within the domains satisfies it once, for every
  value, the variables that can take it fit its upper capacity and those fixed to it meet its lower one; it now
  says so, and the engine stops calling it for the rest of the subtree. On gbac, whose gcc caps each period at 6
  courses, its calls fall from 10.8M to 153 in 30 s -- 10,834,329 of the 10,834,337 had narrowed nothing -- and
  the same search makes 23% more decisions. A read-only pass skips the test when the domains' total width exceeds
  the summed capacities, so a gcc whose capacities add up to its arity, as on gcc-benchmark, pays about 3%.

- **`disjunctive` prunes as Gecode does, in O(n log n).** Its not-last rule took, for each task t, the tasks
  completing no later than t; Gecode's, after Vilím, takes the tasks whose latest start is below t's latest
  completion, and also tests each task it inserts on the way. It catches much that NuCS's missed, and running both
  gave the same trees as Gecode's alone: with the same input-order search, la05 at makespan 593 and la01 at 666 went from no solution in
  60 s to Gecode's exact trees, 52 and 83 failures, and minimising la05 now proves 593 in 12 ms. Edge finding,
  detectable precedences and not-first/not-last now run on Vilím's Theta- and Theta-Lambda trees instead of
  O(n³) and O(n²) scans, with one allocation per call and sorts warm-started from permutations kept in the state
  block: per call on recorded jobshop inputs, 2.08 → 1.48 µs at 10 tasks, 8.5 → 3.7 µs at 20 and 34.7 → 6.5 µs at
  30. In 60 s of minimisation it gets through 22–127% more choices, and la02 reaches Gecode's 679 where it stopped at
  693.

- **The propagation loop is 1.23–1.36× faster: it is compiled without Numba's reference-counting runtime.** With
  the runtime on, every array an `inline="always"` helper takes is increfed on entry and decrefed on exit, and on
  `bc_algorithm` those calls survived into the machine code as real calls — three of each for every bound
  `trail_set` writes, more around every slice handed to a propagator and every queue operation. `bc_algorithm`
  now compiles with `_nrt=False`, which the address dispatch below is what made possible, and
  `buckets_add`/`buckets_pop` are `inline="always"`, since a helper compiled on its own was inlined with the
  refcounts of whichever context first put it in the cache. The search is unchanged: all 27 benchmark models
  and all 7 FlatZinc models report identical statistics. Median solve time, interleaved, against `2dae120`:

  | model | before | after | |
  |---|---|---|---|
  | golomb(10) | 167 ms | 127.5 ms | 1.31× |
  | golomb(11) | 4,692 ms | 3,561 ms | 1.32× |
  | magic_square(4) | 124 ms | 101 ms | 1.23× |
  | all_interval(12) | 235 ms | 174.5 ms | 1.35× |
  | magic_sequence(400) | 99 ms | 73 ms | 1.36× |
  | queens(12) | 1,116 ms | 1,039 ms | 1.07× |

  The address dispatch accounts for 1.01–1.03× of that and the runtime for the rest. Queens gains least because
  `alldifferent`'s own work, not the loop around it, dominates its calls. Startup is unchanged. Code inlined into
  `bc_algorithm` may no longer allocate an array or index a typed list — it fails to compile — and every jitted
  function it calls must be `inline="always"`; `tests/solvers/test_bc_algorithm.py` checks both.
- **A consistency algorithm calls a propagator through its compiled address, not through a typed list.**
  `SIGN_CONSISTENCY_ALG`'s `compute_domains_fcts`, a Numba typed list of functions, is now
  `compute_domains_addrs`: an `int64[::1]` array holding the compiled address of each algorithm's
  `compute_domains`, which `bc_algorithm` calls through `call_compute_domains` in
  `nucs/propagators/propagators.py`. Indexing a typed list needs Numba's reference-counting runtime on every
  propagator call; an address does not, and that is what lets the propagation loop be compiled without the
  runtime at all. Under `NUMBA_DISABLE_JIT` the array is a placeholder and the registered function is called.

  Custom consistency algorithms are a documented extension point, so this is a breaking change. One that
  forwards the argument to `bc_algorithm`, as golomb's does, only renames and retypes it:

  ```python
  # was
  from nucs.numba_helper import ComputeDomainsFunctions

  def my_consistency_algorithm(..., compute_domains_fcts: ComputeDomainsFunctions, domain_buffer: NDArray) -> int:
      return bc_algorithm(..., compute_domains_fcts, domain_buffer)

  # now
  def my_consistency_algorithm(..., compute_domains_addrs: NDArray, domain_buffer: NDArray) -> int:
      return bc_algorithm(..., compute_domains_addrs, domain_buffer)
  ```
- **A propagator can tell the solver it changed nothing, and skip a pass over its variables.** A call costs three
  passes: the solver gathers the propagator's domains, the propagator filters, and the solver writes back — walking
  the variables again to find what moved and wake whoever watches them. That third pass is the expensive one, and
  most calls give it nothing to find (96% of `sum_leq_c`'s calls on schur_lemma, 93.7% of `count_eq`'s on
  magic_sequence, 31.6% of `alldifferent`'s on queens). A propagator that declares `reports_changes=True` answers, in
  the first cell of its state block's hint suffix, whether it wrote any domain; a `0` lets the solver skip the write
  back entirely. Twenty-one propagators do: `linear_eq_c`/`leq_c`/`geq_c`/`neq_c`,
  `sum_eq`/`eq_c`/`leq_c`/`geq_c`, `count_eq`/`leq_c`/`geq_c`, `alldifferent`, `gcc`, `lexleq`, `inverse`,
  `regular`, `relation`, and the four `element_l_eq` variants — all of them n-ary, since a propagator holding two variables has at most two
  write-back iterations to skip and pays the report on every call to do it.

  The search is unchanged — every statistic of the benchmark models is identical, counter for counter. Measured,
  median of five: magic_sequence(200) 48 → 16 ms, magic_sequence(100) 6 → 2 ms, magic_square(4) 121 → 111 ms,
  golomb(10) 169 → 160 ms, queens(12) 1052 → 1035 ms, and — from `element_l_eq_alldifferent` and `inverse`, which
  between them make three quarters of quasigroup's propagator calls and change nothing on 90.9% and 69.8% of them
  — quasigroup(5,12) 756 → 608 ms, (5,11) 93 → 76 ms, (5,10) 12 → 10 ms, (3,8) 57 → 49 ms. The win wants a long
  constraint *and* a high no-change rate:
  the saving is the rate times the arity, so a short constraint has next to nothing to skip however often it
  changes nothing.

  Writing a custom propagator that opts in means reserving that cell in `get_state_*` and setting it to `0` on the
  `PROP_CONSISTENCY` paths that wrote nothing. The solver pre-sets it to `1`, so forgetting is merely slow — but
  reporting `0` after narrowing a domain silently drops that pruning, and `PropagatorTest` checks every reporting
  propagator against it.

- **`bin_packing_load` stops rebuilding a subset-sum for every item, and is 4.6× faster.** Its item rule
  asks whether the candidates *other than* this one can still fill a bin, and was answering by rebuilding
  the whole reachability without that candidate — `O(nc²·total)` per bin, 1.67 billion inner iterations on
  a 54-item instance. Reachability without a candidate is the subsets before it combined with those after,
  so one pass from the right records every suffix and a running prefix covers the left, which makes each
  question a lookup against the suffix's running count and the rule `O(nc·total)`. Measured **1,847 ms →
  399 ms**, filtering identical counter for counter. The obvious first move — putting the buffer in the
  state block and stamping it, as `regular` now does — was tried and made it **38% slower**: the
  allocations turned out to be worth nothing against that much arithmetic, and a 0/1 array tested against
  zero vectorises where a stamped one does not.

- **`regular` stops allocating its layered graph on every call, and stops recomputing what it already
  knows.** It needs two reachability tables — which automaton states are reachable at each position, and
  from which states acceptance is still reachable — and was building both with `np.zeros` per call, with no
  state block beyond the change-report cell. They now live in the block and are *stamped* rather than
  cleared: each call marks with the next stamp, and a cell holding any other stamp reads as unreachable,
  which removes the clearing as well as the allocation. Separately, its pruning pass is gone: a symbol is
  supported exactly when some forward-reachable state reads it into a state that still accepts, which is
  the pair the backward sweep already visits, so the supported range is recorded as it goes and pruning
  becomes a bound assignment per variable. Measured on a 45-day rostering automaton making 544,220 calls:
  **901 ms → 776 ms**, with the filtering identical counter for counter.

- **`nvalue` stops rebuilding its two sort orders from scratch on every call, and is 2× faster for it.** It
  bounds the count variable between the largest set of pairwise-disjoint domains and the size of their
  union, which needs the variables sorted by upper bound and by lower bound — and it was doing that with two
  `np.argsort` calls per call, two allocations and two sorts seeded from nothing. It now keeps both
  permutations in its state block and warm-starts them the way `alldifferent` and `gcc` have since
  `prop_state` landed; `nvalue` was simply left out of that pass. It also reports its changes now, and
  detects entailment when its two bounds meet. Measured on a 30-variable, 10-value assignment making
  725,713 `nvalue` calls: 751 ms → 417 ms from the permutations alone, → **374 ms** with reporting, the
  search identical counter for counter. Entailment is sound but fired 7 times out of 725,713, so it is kept
  for the models where the count collapses early rather than claimed here.

- **`regular` reports whether it changed anything**, so the solver can skip its write-back on the calls that
  changed nothing — which is 87–90% of them.

- **`relation` stops re-testing tuples it has already ruled out.** A tuple that no longer fits inside the
  domains can never fit again, so the propagator keeps the still-possible ones in its state block and scans
  those instead of the whole table — simple tabular reduction. The filtering is unchanged. Measured on the
  propagator, for a table of 1024 tuples over 4 columns: 1.56× once half the table is ruled out, 4.05× at
  92%, 6.23× at 99%; over 8 columns, 7.32× at 99%. Small tables gain little, so this is for the long
  `table` constraints a FlatZinc model brings.

- **`count_eq` stops re-examining the variables it has already settled.** A variable that has lost the
  counted value can never regain it, and one that has ground onto it can never leave it, so the set worth
  looking at only shrinks as the search descends. The propagator now keeps that set — and the two counts it
  feeds — in its state block, and all three of its passes cost the variables still undecided rather than the
  whole array. The filtering is unchanged, counter for counter. Measured: magic_sequence(200) 1.35×, (400)
  1.30×, (600) 1.39×; models posting no wide `count_eq` are unaffected. The win needs a long constraint
  *and* a set that really collapses: `count_eq` is down to **4% of its variables** on magic_sequence, which
  is why it pays here when the same idea has repeatedly failed on `sum_*`/`linear_*`, whose unbound sets
  measure 46–75% at arities of 2 to 12.5.

- **A constraint over two or three variables costs almost nothing to *filter* and almost everything to
  *call*, which is a modelling fact worth knowing.** `sum_eq` makes more calls than any other propagator in
  the benchmark set — 31.5 million, 26.7 million of them in `golomb(11)` alone, 72% of every propagator call
  that model makes. It is also the last place worth optimising. Golomb posts it as
  `d(0,i) + d(i,j) = d(0,j)`, forty-five of them at **arity 3**, so its two loops run two iterations each:
  priced by duplication, the whole body is **under 12%** of the model it dominates. `golomb(11)` spends
  4,530 ms on 37.3 million calls — **121 ns each, of which roughly 110 ns is not the propagator**: gathering
  three domains out of the state array, the dispatch, and walking three variables back with their trigger
  slices.

  That 110 ns was then attacked directly and **has no single owner**. Devirtualising the dispatch — sound,
  because real models use very few algorithms, `golomb(11)` three and `queens(12)` one — is worth 2.5%.
  Removing the per-call statistics counters entirely is worth 1.4%. What remains is not removable overhead
  but what propagating a constraint costs at all. `ARCHITECTURE.md` carries both measurements and the stop
  rule they were tested against.

  **So the lever on a model built from many tiny constraints is the model.** Posting fewer and wider
  constraints is what pays: the propagators that gained this cycle gained at arity 61 (`bin_packing_load`,
  4.6×), 120 (`count_leq_c`, 1.18×) and 201 (`count_eq`, 1.39×), while everything tried at arity 3 measured
  nothing or went backwards.

- **There is a FlatZinc benchmark set now, and a coverage report saying which propagators nothing calls.**
  `datasets/fzn` holds small MiniZinc models, each declaring the propagator it exists for, and
  `scripts/fzn_benchmark.py` compiles them through NuCS's own globals library and reports per model the
  target propagator's calls, no-change rate and arity — plus, with `--coverage`, every propagator that went
  uncalled. This closes a gap that had been deciding propagator work by default rather than on evidence:
  most globals are reachable only through FlatZinc, so `nucs/examples` left `value_precede`,
  `bin_packing_load`, a wide `count_leq_c`, `regular`, `nvalue` and `diffn` at zero calls, and a propagator
  nothing posts cannot be measured. Four of the seven models are hot enough to A/B a change against —
  `count_shifts` (2.9M `count_leq_c` calls at arity 120, with 2.1M `count_geq_c` beside it), `gcc_roster`
  (3.7M `gcc`), `regular_shifts` (544,220 `regular`), `diffn_packing` (64,452 `diffn`) and `nvalue_assign`
  (19,233 `nvalue`) and `bin_packing_load` (13,473 calls at arity 61, where the propagator is most of the
  runtime because its cost is quadratic in that arity). The seventh, `value_precede`, turns out not to be
  makeable hot at all: it entails as soon as the earliest position that can hold its first value is ground
  to it, which any search does at shallow depth, and across five model shapes — including an all-solutions
  enumeration to 945,937 nodes — it is called at most 12 times. That is a result rather than a gap: there
  is nothing in that propagator to optimise. Two knobs do
  that work: `% nucs-solve: all` enumerates every solution rather than stopping at the first, which turns a
  model the solver satisfies greedily into one whose search depth follows its size, and pre-assigning part
  of the problem fixes the propagators' arity independently of how much search is left, so a model can be
  wide without its enumeration exploding. The report also catches a model that has stopped exercising what it was written for, which is not
  hypothetical: `global_cardinality_low_up` collapses entirely when its low and up bounds are equal, and
  `gcc_roster` posted none of its target until they were separated.

- **Every propagator was checked for a monotone set worth carrying in its state block, and four of them
  now carry one.** The shape that pays — park what has left past the end of a live prefix, trail the prefix
  size and nothing else — was already behind `relation`'s live tuples, and had already failed on
  `sum_*`/`linear_*`. What separates the two is not the constraint but **how far its candidate set
  collapses**, and that is worth stating because it is cheap to measure and the wrong guess is expensive:
  the speedup on the scan is about `n / (live × (1 + indirection))`, so a set that falls to 4% pays twelve
  times over while one that stops at half pays nothing at all. Measured on the models that post them:

  | propagator | monotone set | measured | outcome |
  |---|---|---|---|
  | `count_eq` | x_i still undetermined | **4.0% / 2.3%** of n | landed, 1.35–1.39× |
  | `element_l_eq_alldifferent` | indices still meeting `v` | 94% live | no — `i`'s bounds already keep the scan at 7.5 |
  | `alldifferent`, `gcc` | ground variables | 27–56% | no — a ground variable is a singleton Hall interval, the most constraining kind there is |
  | `sum_*`, `linear_*` | unbound variables | 46–75%, arity 2–12.5 | no — hostile on both counts |
  | `count_leq_c`, `count_geq_c`, `count_eq_c` | x_i still undetermined | 17% at arity 120 | landed above an arity, 1.18× — see below |
  | `diffn` | pairs not yet definitely separated | 62–82% live | no — the invariant holds, the set does not collapse |
  | `value_precede`, `increasing`, `strictly_increasing` | a settled prefix to resume past | only the *ground* prefix | no — a walked-past position can start pruning again; and nothing here posts them |

  The three `count_*` siblings are what sharpened that into a rule with two terms rather than one.
  `count_leq_c`, `count_geq_c` and `count_eq_c` count the same predicate over the same shrinking set, so
  the code is `count_eq`'s almost line for line. But what a live set *costs* — two trailed cells the solver
  copies on every call — does not shrink with the constraint while what it saves does, so at arity 3 the
  same change made `employee_scheduling` 5–8% slower. Below `LIVE_SET_MIN_ARITY` the three therefore
  reserve no live set and take the plain scan, kept as an inlined helper because at those arities the call
  itself measured against it. Above it they are **1.18×** on a 120-long roster posting 2.9M `count_leq_c`
  calls at 87% no-change.

  So a **custom propagator** weighing a live set has two things to check, not one. Probe the candidate-set
  fraction with a counter in its own state block — under about a fifth it is worth building, over about two
  fifths it cannot pay whatever the per-element work is — and check the **arity**, because the saving is
  `n × (1 − live fraction) × per-element work` while the cost is flat per call. The `cx = 1` propagators
  are out of scope on the second count alone: a constraint over two or three variables has nothing to
  amortise a carried set over, however far its set collapses.

  Worth knowing how that second term was found, since it is the kind a propagator benchmark hides: timing
  `compute_domains_*` directly leaves out the trailing the engine does around it, so the propagator-level
  table above reads 1.00–1.02× at arity 16 where the solver reads 5–8% *slower*. A change that adds trailed
  state has to be confirmed in the solver, not on the propagator.

- **`lexleq` resumes its scan instead of restarting it**, in both of the two states where that is sound. Its four mutually recursive states are the Frisch et
  al. lexicographic algorithm, which is designed to carry its pointers across calls; NuCS restarted it at state
  1, index 0 every time. It now keeps, in its state block, the length of the prefix over which `x_i = y_i` has
  already been enforced, and resumes past it. The filtering is unchanged — the skipped prefix is ground on both
  sides, so walking it tested a condition that still held and applied two tightenings that were no-ops. Measured
  on the propagator with a 99% equal prefix: 1.6× at 128 variables, 3.2× at 512, 9.4× at 2048, with the resumed
  call flat at ~220 ns whatever the prefix.

- **A propagator is still not told *which* of its variables changed, and the measurement for that is now
  written down.** Gecode, Choco and CP-SAT all keep the set of modified variables and hand it to the
  propagator (CP-SAT's `IncrementalPropagate`); NuCS coalesces the call like they do but drops the set. The
  mechanism was built and measured on the best case NuCS has for it — `count_eq` on magic_sequence, the widest
  propagators and the highest no-change rate — and it is **0.75–0.80×**, with every statistic identical. The
  scan it shortens is worth 34–38% of the solve, but recording the changes costs 31–40% and the shorter scan
  gives back only 5–6%: a propagator here is called just **1.63 times per filtering**, so 61.2% of calls have
  no delta to use and the rest cannot amortise what recording cost. Reporting *after the fact*, above, is the
  cheaper half of the same idea and has already taken the slack — it works by removing calls, which are
  exactly what a delta needs to amortise against. `ARCHITECTURE.md` carries the decomposition and enough of the
  design to rebuild it. **Nothing in the API changed**, and a custom propagator's
  `compute_domains_*` keeps the three arguments it has.

- **`IDEMPOTENCIES` is now `ALGORITHM_FLAGS`, a packed word per algorithm.** It carries `PROP_FLAG_IDEMPOTENT` and
  `PROP_FLAG_REPORTS_CHANGES` instead of a bare boolean, so that a new per-algorithm property does not mean a new
  parameter through `SIGN_CONSISTENCY_ALG`. A **custom consistency algorithm** keeps the shape it had; its second
  parameter is the same array in the same slot, now `uint8` and read through the flags:

  ```python
  # was
  is_idempotent = idempotencies[algorithm]
  # now
  is_idempotent = algorithm_flags[algorithm] & PROP_FLAG_IDEMPOTENT
  ```

- **`compute_domains_*` takes a third argument, `prop_state`.** Every propagator now receives its own slice
  of one solver-owned `int32` array: a trailed prefix the solver saves and restores like a domain bound,
  followed by an untrailed hint suffix that keeps whatever the previous call left in it. A propagator says
  how wide it wants each half with an optional `get_state_*` function, registered through the new
  `get_state_fct` parameter of `register_propagator`; the default is a zero-width block, so a propagator
  wanting none only had to take the extra argument. Twenty-four of the sixty-one declare one today.

  Beyond backtracking, the trailed half is also **cleared whenever the search restarts from the root** —
  which `find_best` does in `OPTIM_RESET` mode. That restart drops the trail rather than unwinding it, so
  nothing would otherwise restore the block, and the restarted search would begin holding the invariant of
  the node the previous one stopped at. Zero is the block's root value
  by construction, so a propagator that reads an all-zero block as cold needs nothing further; one wanting
  a different root value has to seed it on the cold call. The untrailed half is deliberately left alone
  across a restart, since that is where the warm sort permutations below live.

  This replaces the per-call `np.empty`/`np.zeros` that `alldifferent` and `gcc` were paying at every
  fixpoint — including the two `partial_sum` tables `gcc` rebuilt from its capacities on every call, which
  are now built once — and lets both warm-start their sort permutations from the previous call instead of
  re-seeding identity order — sound because a stale permutation is still a permutation, which is the
  property the untrailed suffix requires of anything stored in it.

  **Three propagators paying the same per-call allocation were missed by that conversion**, and what they
  were worth once converted says when the conversion is the point and when it is not. `nvalue` rebuilt two
  `np.argsort` orders per call and gained **2.01×**. `regular` allocated and cleared two reachability
  tables per call and gained **1.16×**. `bin_packing_load` allocated ~98 subset-sum buffers per call — by
  far the most of the three — and gained **nothing**, because those allocations sat against 124,000 DP
  iterations per call, where `nvalue`'s two sat against a couple of hundred operations. **What an
  allocation costs is not its count but its share of the work it accompanies**, and only measuring the
  second tells you which. Nothing recorded which propagators had been converted, which is why the one with
  the most to gain kept allocating; the FlatZinc coverage report added above is what made them visible.

  Above `SORT_MAX_N`, where `alldifferent` used to fall straight through to `np.argsort`, the warm sort now
  runs on a shift budget and falls back only once it blows it. The hard fallback paid `np.argsort`'s fixed
  cost on every call to insure against the permutation being decorrelated, which it is only just after a
  jump; a budget makes that self-tuning. A node that moved one bound re-sorts 4× faster at `n=128`, 17× at
  `n=512` and 44× at `n=8192`; a decorrelated permutation costs +31%/+8%/+4% at those sizes.

  A custom **consistency algorithm** is unaffected: the per-propagator trailed width is a fourth column of
  `offsets` (`OFFSETS_STATE_HINT`), which the algorithm already receives and forwards, rather than an array
  of its own, so `SIGN_CONSISTENCY_ALG` keeps the shape it had.

  Both the propagator signature and `register_propagator` are documented extension points, so this is a
  breaking change for custom propagators:

  ```python
  # was
  @njit(cache=True)
  def compute_domains_xxx(domains: NDArray, parameters: NDArray) -> int: ...

  ALG_XXX = register_propagator(get_triggers_xxx, get_complexity_xxx, compute_domains_xxx)

  # now
  @njit(cache=True)
  def compute_domains_xxx(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int: ...

  ALG_XXX = register_propagator(
      get_triggers_xxx, get_complexity_xxx, compute_domains_xxx, get_state_fct=get_state_xxx
  )
  ```
- **The statistics live in `nucs/statistics.py`.** The array's layout (`STATS_MAX`, `STATS_IDX_*`,
  `STATS_ALG_*`), the labels it is reported under (`STATS_LBL_*`), and the two functions that allocate and
  read it back (`statistics_init`, `statistics_as_dictionary`) were spread across `nucs/constants.py` and
  `BacktrackSolver`. `get_statistics_as_array` and `get_statistics_as_dictionary` are unchanged; the
  solver now delegates to the module rather than building the dictionary itself.

  It is a leaf module: it takes the algorithm count and the algorithm names as arguments instead of
  importing the propagator registry, so a jitted module can import a counter index without pulling the
  registry in behind it. `get_algorithm_names()` on `nucs.propagators.propagators` supplies the names.

  ```python
  # was
  from nucs.constants import STATS_LBL_SOLUTION_NB

  # now
  from nucs.statistics import STATS_LBL_SOLUTION_NB
  ```
- **`nucs/constants.py` keeps only what several layers share; the rest moved to the module that owns it.**
  `CHOICE_POINT_*` is in `nucs/solvers/choice_points.py`, `OFFSETS_*` and `PROBLEM_*` in
  `nucs/problems/problem.py`, `SOLVER_*` in `nucs/solvers/backtrack_solver.py`, `OPTIM_*` in
  `nucs/solvers/solver.py`, `NUMBA_DISABLE_JIT` in `nucs/numba_helper.py`, and each `SIGN_*` / `TYPE_*`
  Numba signature with the registry that compiles against it. What stays is the protocols a propagator
  (`PROP_*`, `EVENT_MASK_*`), a domain heuristic (`DECISION_*`) and the solver (`DOMAIN_*`, `OBJECTIVE_*`)
  are written against, plus the logging and statistics indices — those are imported by leaf modules that
  the owning registries themselves import, so they cannot live with the registry without a cycle.

  The only one of these a model is likely to import is the optimization mode:

  ```python
  # was
  from nucs.constants import OPTIM_PRUNE

  # now
  from nucs.solvers.solver import OPTIM_PRUNE
  ```
- **Every index constant is now prefixed with the array it indexes.** `MIN` / `MAX` / `GROUND` are
  `DOMAIN_MIN` / `DOMAIN_MAX` / `DOMAIN_GROUND`, `VARIABLE` / `PARAM` are `OFFSETS_VARIABLE` /
  `OFFSETS_PARAM`, and `OBJ_VARIABLE` / `OBJ_BOUND` / `OBJ_VALUE` / `OBJ_WIDTH` are `OBJECTIVE_*`. A bare
  `MIN` is a module-level name general enough to collide with anything, imported into propagator files that
  are nothing but bounds arithmetic, and `VARIABLE` named one column of one array in a solver where a
  variable is a domain index. The prefix says which array the number indexes, so a reader never has to trace
  a constant back to find out.

  Two of these are extension points the docs cover — the bound `find_best` takes, and the column a custom
  heuristic or propagator reads a domain with — so this is a breaking change:

  ```python
  # 16.0
  from nucs.constants import MIN, MAX

  solver.find_best(problem.total_cost, MIN)
  if domains[variable, MIN] < domains[variable, MAX]:

  # now
  from nucs.constants import DOMAIN_MAX, DOMAIN_MIN

  solver.find_best(problem.total_cost, DOMAIN_MIN)
  if domains[variable, DOMAIN_MIN] < domains[variable, DOMAIN_MAX]:
  ```

  `OFFSETS_*` and `OBJECTIVE_*` name internal layouts, so they only matter to a custom consistency
  algorithm that slices `offsets` itself.
- **`solve_one` is now `solve_one_step`.** The jitted search returns `None` both when the search is over
  and when the trail or the choice point stack runs out of room — both are caller-allocated and neither can
  grow inside `@njit`, so it stops, says which one filled up, and `BacktrackSolver` grows that array and
  calls it again. One step is what it does; the old name promised an outcome it cannot always deliver, and
  hid the reason the loop around it exists. It is not one of the extension points the docs cover, so the
  rename is not a major on its own, but the symbol is importable, so an import of it by name now fails:

  ```python
  from nucs.solvers.backtrack_solver import solve_one_step  # was solve_one
  ```

### Added

- **Every reified propagator has its half-reified twin, and the FlatZinc adapter uses them.** `ALG_NEQ_C_IMP`
  (b → x ≠ c) and `ALG_MEMBER_IMP` (b → x ∈ S) join the existing `_imp` propagators. The NuCS MiniZinc library
  now declares 22 half-reified builtins instead of 5 — `int_lt/ge/gt_imp`, `int_lin_ne_imp`, the `bool_*_imp`
  comparisons, `bool_xor/and/or_imp`, `bool_clause_imp`, `array_bool_and/or_imp`, `set_in_imp` and
  `fzn_member_int_imp` — so MiniZinc emits `r → C` wherever r is only used positively. The boolean connectives
  need no new propagator: r → (a ∧ b) is r ≤ a, r ≤ b and r → (a ∨ b) is the clause a ∨ b ∨ ¬r. `int_eq_imp` and
  `int_ne_imp` also use the constant-operand propagators when either side is a constant. On a paired 60 s A/B over
  42 instances of the 2025–2026 MiniZinc Challenge problems whose translation changes (13 of 40), no outcome changed
  and node rates stayed within 0.99–1.01× (one instance 1.12×): the gain is parity with Gecode and Choco, not speed.

### Removed

- **`ALG_SCC` and `ALG_NO_SUB_CYCLE`.** Nothing posted either one any more: `CircuitProblem` and the FlatZinc
  `circuit` use `ALG_CIRCUIT_CHAINS`, which rules out every successor `no_sub_cycle` did and wakes on more
  events, and `scc` had been commented out of `CircuitProblem` as not worth its cost.

## 16.0.0

### Fixed

- **A propagator registered after import could not be solved with.** `IDEMPOTENCIES` was a Numpy array
  and `register_propagator` grew it with `np.append`, which returns a new array — so registering rebound
  the name, and the solver, which had imported it by value at module load, kept an array one entry short of
  every algorithm registered since. The new algorithm's id indexed past its end: an `IndexError` under
  `NUMBA_DISABLE_JIT=1`, and under the JIT a read past the array with `boundscheck` off, deciding
  idempotence from whatever followed it — whose wrong answer is the unsound one, leaving a non-idempotent
  propagator unrescheduled. `IDEMPOTENCIES` is now a `list[bool]` appended to in place, like the four
  registries beside it, and `Problem.init` builds the boolean array the consistency algorithm needs.

### Removed

- **`Problem.split`.** It partitioned a variable's domain into sub-problems for `MultiprocessingSolver`,
  which 15.0.0 removed; nothing has called it since, and splitting a problem is only useful when something
  then solves the parts independently.

### Changed

- **A consistency algorithm's `idempotent` parameter is now `idempotencies`, and moves to second place**,
  right after `statistics`. The plural matches what it is — one flag per algorithm, indexed by algorithm
  rather than by propagator. The module-level `IDEMPOTENT` is `IDEMPOTENCIES` to match, and is read through
  `get_idempotencies()`.
- **A consistency algorithm no longer takes `propagator_nb`**, and neither does `update_propagators`. The
  number was redundant with four of the arrays passed beside it — `len(priorities)`, `len(entailed)`,
  `len(algorithms)` and `len(offsets) - 1` — and `buckets_init` / `buckets_empty` already derived it
  rather than taking it. It is now derived from `priorities` at the one place that needs it, the
  `membership_offset` each queue operation is given.

  Migrating a custom consistency algorithm is deleting the first parameter, and a call to
  `update_propagators` is deleting the sixth argument:

  ```python
  # 15.0
  def my_consistency_algorithm(propagator_nb, statistics, algorithms, priorities, ...):
      update_propagators(triggered_propagators, entailed, triggers, triggers_offsets,
                         priorities, propagator_nb, variable, events)

  # now
  def my_consistency_algorithm(statistics, algorithms, priorities, ...):
      update_propagators(triggered_propagators, entailed, triggers, triggers_offsets,
                         priorities, variable, events)
  ```

  `Problem.propagator_nb` is unaffected: the attribute stays, it is only the threading of it through the
  jitted call chain that goes.

## 15.0.0

The headline is that backtrackable state is now **trailed rather than copied**, which removes the hard
ceiling on model size. Along the way both heuristic extension points and the consistency-algorithm
contract changed, so this is a major release.

### Migrating from 14.x

Four things can break a working 14.x program. The first three are compile-time failures; the fourth is
not, which is why it is worth reading.

#### 1. Domain heuristics are now pure decision functions

A domain heuristic used to perform the branching itself: push a choice point, write the explored branch
into one stack level and the parked alternative into another, and maintain the unbound-variable count
for both. It now only says *where* to split -- returning a kind and a value, mutating nothing -- and the solver
does the rest.

```python
# 14.x
def my_dom_heuristic(domains_stk, domain_update_stk, unbound_variable_nb_stk, stks_top, variable, params):
    ...  # mutate the stacks, return the events of the branch explored now

# 15.0
def my_dom_heuristic(domains: NDArray, variable: int, params: NDArray) -> tuple[int, int]:
    return DECISION_LE, (domains[variable, MIN] + domains[variable, MAX]) >> 1
```

Return one of three kinds; the solver turns it into an explored branch and one or two parked
alternatives, resumed in the order listed:

| kind | explored now | parked (deepest first) |
|------|--------------|------------------------|
| `DECISION_LE` at `v` | `[min, v]` | `[v + 1, max]` |
| `DECISION_GT` at `v` | `[v + 1, max]` | `[min, v]` |
| `DECISION_EQ` at `v` | `[v, v]` | `[min, v - 1]` then `[v + 1, max]` |

`value_dom_heuristic` is deleted: it was the `DECISION_EQ` case, which the solver now handles.

#### 2. Variable heuristics receive the domains, not the stack

```python
# 14.x
def my_var_heuristic(decision_variables, domains_stk, top, params): ...
# 15.0
def my_var_heuristic(decision_variables: NDArray, domains: NDArray, params: NDArray) -> int: ...
```

`domains` is a `(domain_nb, 2)` array indexed by variable then `MIN` / `MAX`. Mechanical: replace
`domains_stk[top, variable]` with `domains[variable]`.

#### 3. Consistency algorithms receive one set of domains, behind a write barrier

`SIGN_CONSISTENCY_ALG` no longer hands out a stack of domains. **This is a semantic change, not only a
shape change**, and it is the one that can fail quietly.

A custom consistency algorithm must write domains through
`nucs.solvers.choice_points.tighten` (or `tighten_at` in a loop). Assigning a domain directly still
compiles and still looks right, but the write is not recorded on the trail: it is never undone, and it
survives the backtrack into sibling subtrees. There is no error to point at.

```python
events = tighten(state, trail_log, trail_top, trail_indices, mark, variable, new_min, new_max)
if events:
    update_propagators(triggered_propagators, entailed, triggers, triggers_offsets,
                       priorities, propagator_nb, variable, events)
```

where `mark` is `choice_point_stk[choice_point_top[0], CHOICE_POINT_TRAIL_MARK]`. `tighten` also owns
the groundness test and the unbound-variable count, so routing through it is what keeps the solver's
"is this problem solved?" test correct. `nucs/examples/golomb/golomb_problem.py` is the in-tree example.

Propagators are unaffected: `SIGN_COMPUTE_DOMAINS` is unchanged, and a `compute_domains_*` function
still receives a gathered copy of only its own variables' domains.

#### 4. Custom propagators must be idempotent, or say they are not

A propagator is expected to reach its own fixpoint in a single call. One that does not must be
registered as such: the engine never reschedules a propagator onto its own prunes, so one that stops
short of its own fixpoint is never re-run and can accept an assignment it would itself reject.

```python
ALG_MINE = register_propagator(get_triggers_mine, get_complexity_mine, compute_domains_mine,
                               idempotent=False)
```

This is not a compile-time failure. A non-idempotent propagator registered as idempotent produces wrong
answers, not errors.

### Removed

- `BacktrackSolver.minimize` and `.maximize` — use `find_best(variable, MIN, mode)` / `find_best(variable, MAX, mode)`,
  or iterate `optimize(...)`.
- `MultiprocessingSolver` and `QueueSolver`.
- The `--processors` and `--cp-max-height` options of the examples' command line. `--processors` had
  nothing left to drive once the multiprocessing solvers went; `--cp-max-height` set a ceiling that is now
  a starting size the solver grows on its own, so raising it only reserved rows nothing ever touched.
  `BacktrackSolver(choice_point_max_height=...)` is unchanged for the rare caller who wants it.
- The `ALG_MAX_LEQ` and `ALG_MIN_GEQ` propagators.
- `split_random_dom_heuristic` and `DOM_HEURISTIC_SPLIT_RANDOM` — replaced by `random_value_dom_heuristic`
  / `DOM_HEURISTIC_RANDOM_VALUE`, which draws a value rather than a half and so is FlatZinc's
  `indomain_random`. The old one answered no annotation and was reachable from nothing.
- `value_dom_heuristic` (see above).
- Python 3.11: 3.12 or later is required.

### Changed

- **`BacktrackSolver.__init__`**: `stks_max_height` is now `choice_point_max_height`, and a
  `trail_max_size` was added. Both are starting sizes rather than ceilings — the solver grows either
  array and resumes rather than overrunning it, which also closes two missing overflow guards where
  exceeding the height used to write out of bounds under JIT. Both now default to `None`, which sizes
  them from the model: no benchmark model reaches even the flat floor, so growth only ever concerns
  models of a few thousand variables and up, which is where the model-derived floor takes over.
- **`Solver`** is a real abstract base class, and `solve`, `solve_all`, `find_all`, `optimize`,
  `optimize_all` and `find_best` all take an optional `timeout` in seconds. Under a timeout the search
  keeps its best result and sets `solver.timed_out`.
- **`get_statistics_as_dictionary()`** additionally breaks the two filtering counters down per
  propagator algorithm, for the algorithms that ran at least once.
- **`min_cost_dom_heuristic`** falls back to the domain's minimum when no value in the domain has a
  positive cost. It previously wrote an out-of-domain value and widened the alternative.
- **Memory and time.** Choice points no longer preallocate `stks_max_height × domain_nb × 8` bytes:
  `bibd(10,15,6,4,2)` goes from 51.7 MB to 0.6 MB and `magic_sequence(200)` from 12.6 MB to 0.6 MB.
  The search is unchanged — solutions, backtracks, BC calls, propagator calls and entailments are
  identical to 14.1.0 on all 27 benchmark models — and throughput costs about 6% overall, worst
  measured 12%. `ARCHITECTURE.md` records why that trade was taken.

### Added

- Native propagators: `ALG_REGULAR` (DFA), `ALG_BIN_PACKING_LOAD` with subset-sum filtering,
  `ALG_CUMULATIVE_VAR` (cumulative with variable durations), `ALG_IF_THEN_ELSE`, `ALG_DIV_C_EQ`,
  `ALG_NEQ_C_REIF`, `ALG_MEMBER_REIF`, and the half-reified `ALG_EQ_IMP`, `ALG_EQ_C_IMP`,
  `ALG_LEQ_C_IMP` and `ALG_NEQ_IMP`.
- FlatZinc: `indomain_random` is translated (to the new `random_value_dom_heuristic`), and a variable or
  value selector NuCS does not implement — `dom_w_deg`, `occurrence`, `outdomain_min`, … — now logs a
  warning naming what it was replaced with, instead of being silently solved as `input_order` /
  `indomain_min`.
- FlatZinc: those globals stay native instead of falling back to a decomposition — variable-duration
  `cumulative` alone replaced 249 decomposed constraints on one model. Also `int_lin_le_imp`, cheaper
  propagators for common shapes, always-equal variables collapsed to a single NuCS variable, and the
  solver owns the time limit.
- `scripts/benchmark.py` reports, per model, the bytes preallocated for backtrackable state and the
  peak RSS of the process that solved it.

### Fixed

- `OPTIM_PRUNE` with a three-way domain heuristic and `MIN` hung the solver. The branch-and-bound bound
  is solver state rather than choice-point state, and is re-applied to each choice point as the search
  resumes it instead of being written into all of them up front. Reachable from the FlatZinc runner,
  which uses `OPTIM_PRUNE` and maps `indomain_median` to `DOM_HEURISTIC_MID_VALUE`.
- `diffn` could report overlapping solutions: the pairwise pass now iterates to a fixpoint.
- Two globals silently returned UNSAT for non-1-based index sets.
- Several FlatZinc interface violations, an alias-domain bug, and unsupported floats now reported as a
  type error rather than an unexpected character.
