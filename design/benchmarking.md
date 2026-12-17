# Benchmarking NuCS

How to measure a change to the speed or to the pruning of NuCS, and how to know that the number is correct. Each
rule below comes from a measurement that gave a wrong number at least once.

## The tools

| script | what it does |
|---|---|
| `scripts/benchmark.py` | runs the Python examples and gives a report; `--only <name>` selects some, `--json` writes the results, `--warm-up` removes the JIT from the times |
| `scripts/fzn_benchmark.py` | runs the FlatZinc models of `datasets/fzn` and tells which propagators each one uses; `--coverage`; `--lcg` solves with `LcgSolver`; `--warm-up` removes the JIT from the times |
| `scripts/diagnose_fzn.py` | for one slow MiniZinc model: the flattening time, which globals stay native, the propagator mix |
| `scripts/ab_benchmark.py` | compares two commits on some models with the protocol below, and tells if the difference is a result; `--lcg` for a change to `LcgSolver` |
| `scripts/compare_solvers.py` | runs NuCS and other MiniZinc solvers on a list of instances, and compares their results |
| `scripts/warm_cache.py` | compiles all the jitted code into the Numba cache, also the paths of `LcgSolver` and those that only an event reaches, so that no compilation occurs in a timed run; `tests/scripts/test_warm_cache.py` checks that it covers the modes of `fzn-nucs` |
| `scripts/jit_activity.py` | counts the events of the Numba JIT (loads from the cache and compilations) during a timed region; the runners give the count with each result |

Run them with `NUMBA_CACHE_DIR=.numba/cache`, which is also what the nix shell sets.

## Two metrics, two causes

Measure the solve time (`SOLVER_ELAPSED_TIME_MS`) and the wall time of the process separately. They change for
different reasons:

- The solve time is the search: propagation, heuristics, the trail.
- The wall time also has the start of the process. Numba loads each cached function at its first call, so a new
  `@njit(cache=True)` helper that a propagator calls can add about 0.2 s of wall time and nothing to the solve time.
  Give such helpers `inline="always"`.
- The first call of the search loop is in the timed part of `solve()`. So the first solve of a process also loads the
  search loop from the cache, and compiles it when the cache is cold (see rule 3).

A difference in wall time that stays the same at a very small problem size (for example `-n 8`) is a start cost,
not a solver cost. Profile it with `python -m cProfile`: a `compile_extra` frame is a real compilation, so a cache
miss.

## The protocol for an A/B comparison

`scripts/ab_benchmark.py` applies the rules below. Use it, and read the rules to know what its table means.

1. **Commit before the A/B.** `git checkout <branch>` takes the changes that are not committed to the other branch.
   Then the two sides run the same code and give the same numbers.
2. **Run each side in its own `git worktree`, with `PYTHONPATH=<worktree>`, and print `nucs.__file__`.** Python puts
   the directory of the script on `sys.path`, not the current directory. Without `PYTHONPATH`, the two sides import
   the installed copy, and `git bisect run` measures the same code at each step.
3. **Time no JIT work: warm the Numba cache, then warm the process.** Numba compiles or loads a function at its
   first call, and the first call of the search loop is in the timed part of `solve()`.
   - **The cache.** For each build, make one run that you discard. Cold, two builds gave 1,731 / 4,120 / 3,561 /
     4,059 ms; warm, the same builds gave 1,739 / 2,052 / 1,735 / 2,009 ms. On `tower` with `-f`, a cold cache gave
     16.3 s for a search of 0.43 s.
   - **The process.** A warm cache is not enough: the first solve of each process still loads the search loop. On
     queens 8, the first solve took 7.0 ms and the next ones 2.2 ms (cold: 1,277 ms). A function that only an event
     calls from Python, such as a restart that applies the objective at the root or the reduction of the learned
     clauses, loads when the search first reaches it. So solve the model once in the process, discard that solve,
     and time a second solve on a new solver (`--warm-up` of the runners). The search is deterministic, so the second
     solve reaches only loaded functions.
   - **Check it, do not assume it.** Numba takes its compiler lock for each compilation and for each load. The
     runners count these events in the timed solve (`scripts/jit_activity.py`): 0 means that the time has no JIT
     work. `ab_benchmark.py` stops when a timed solve has one, and the reports of the runners mark such a time with
     JIT.
4. **Clear the cache when you change a constant that another module uses** (`rm -rf .numba/cache`). Numba compares
   only the date of the file of the function. A change to `STATS_MAX` in `statistics.py` left the cached
   `bc_algorithm` with the old value.
5. **Always run a control model that the change cannot affect**, in the same command. `queens` posts only
   `alldifferent`, so a change to another propagator must not move it. `nvalue_assign` and `regular_shifts` are
   also good controls. For a change to the engine, no model is safe: use two subjects of different shapes, and
   predict how the ratio between them moves.
6. **Nothing under 5% is a result.** On the reference machine, the time changes by 1–4% with the order of the runs:
   the build that runs second reads slower, and the opposite order reverses each sign. Run both orders, and
   discard the comparison when the control moves as much as the subjects.
7. **Compare all the statistics, not only the answer.** Use each counter of all the FlatZinc and Python models,
   and the number of calls of each propagator. A change to the engine that changes the order of the propagation
   shows only there. When the trees are the same (`SOLVER_CHOICE_NB`), a time difference is a cost per node.
8. **Change the memory layout of the process at each run.** The environment and the arguments are at the top of the
   stack, so their size moves the stack of the solver, and some stack positions make the same code much slower.
   v12.4.9 solved `bibd(10,15,6,4,2)` in 67 ms or in 98 ms, with the same code, cache and data: one empty
   environment variable more or less changed it. Of 32 padding lengths from 0 to 248 bytes, 2 were slow. In the slow
   process, a few memory instructions of the jitted loop cost 5 to 8 times more. A path of a different length (a
   worktree, a cache directory, the current directory) is enough, so the two sides of an A/B have different layouts
   even when nothing else differs. Repetitions with the same environment repeat the same layout and cannot show
   this. Give each run an environment variable of random length (for example 0 to 4,088 bytes, in steps of 8), and
   use the median of at least five runs. This is the setup randomization of Mytkowicz et al., *Producing Wrong Data
   Without Doing Anything Obviously Wrong!*, ASPLOS 2009.

## A comparison with other solvers

`scripts/compare_solvers.py` compares wall times under a cap, as the MiniZinc Challenge does: each run is a new
process, so the time includes the start of the process and the loads from the Numba cache, as for the other
solvers. It must not include a compilation. The script runs `scripts/warm_cache.py` before the first run, and notes
each run that adds a function to the cache. Until December 2026, `warm_cache.py` warmed only `BacktrackSolver`: the
first `-f` run after it compiled 27 functions of `LcgSolver`.

## Probes by duplication

To price one part of a propagator, run it two times in each call and measure the increase.

- **The node count must not change.** If the duplicated part is not idempotent, the search changes and the time
  has no meaning. Duplicating the full body of `sum_eq` changed 20,584 nodes to 375,343.
- **Duplication gives a price that is too high for a part that is made of calls**, because it also doubles the
  cost of the calls. It priced the pruning loop of `regular` at 64% of the model; the removal of the loop gave 8%.
  Inline the callee first, then measure again.

## A change to the pruning

The gate is the node count, not the time. A change that makes the propagation stronger must decrease the number of
nodes on its target model. If the node count does not change, the change does not do what it claims. Check the node
count on the other models too: stronger propagation that costs more for each call can lose on all of them.
