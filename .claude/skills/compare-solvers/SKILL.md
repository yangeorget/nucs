---
name: compare-solvers
description: How to compare NuCS with other MiniZinc solvers (Gecode, Choco, CP-SAT, Chuffed) on MiniZinc Challenge instances with scripts/compare_solvers.py — the instance list, the arms and their flags, the cap, how to read the tally, and how to check a surprising result before you report it. Use when comparing NuCS with another solver, when running a benchmark round on challenge instances, when judging a NuCS change on real models, or when explaining why NuCS loses on a problem.
---

# Compare solvers

`scripts/compare_solvers.py` runs each arm on each instance through MiniZinc, and writes one CSV and one JSON of
statistics for each round. Its docstring lists the errors of earlier rounds that it prevents. To compare two commits
of NuCS on the speed, use `measure-speed`, not this skill.

## 1. Prepare

- **The instances.** A list file has one instance on each line: the model, then its data file, relative to the list
  file. `~/dev/mzn-challenge/2026/medium.txt` has the 16 medium instances of the 2026 rounds. The problem is the
  name of the directory of the model.
- **Commit the change.** The name of the output files has the NuCS commit, with `-dirty` when the tree has changes
  that are not committed.
- **NuCS in MiniZinc.** MiniZinc runs the `fzn-nucs` of its registration. The script stops when that `fzn-nucs`
  does not import this checkout: then run `fzn-nucs --register` here. The development venv installs NuCS in editable
  mode, so a run uses the working tree.
- **The other solvers.** The script uses the `minizinc` of the PATH and adds no solver to it: `minizinc --solvers`
  lists what it can run. `shell.nix` gives MiniZinc with Gecode, and adds Chuffed, Choco and CP-SAT with
  `MZN_SOLVER_PATH`. The first run of a solver after an update can be slow, because macOS checks the new files: solve
  a small model with each solver before a round.
- **The computer.** Connect the power, and do not run another heavy job at the same time. The script keeps the
  computer awake, but another job makes the times of some arms longer.

## 2. Choose the arms and the cap

An arm is `LABEL=SOLVER[,FLAG...]`. With no `--arm`, the script runs these arms, when MiniZinc finds their solvers:

| without clause learning | with clause learning |
|---|---|
| `nucs` (`BacktrackSolver`) | `nucs_lcg=nucs,--lcg` (`LcgSolver`) |
| `choco` | `choco_lcg=choco,-lcg` |
| `gecode` | `cp-sat`, `chuffed` |

The first arm is the reference of the tally (`--reference` changes it). Compare `BacktrackSolver` with the solvers of
the first column, and `LcgSolver` with those of the second, with `--reference nucs_lcg`.

```bash
python scripts/compare_solvers.py ~/dev/mzn-challenge/2026/medium.txt
python scripts/compare_solvers.py medium.txt --arm nucs_f=nucs,-f --arm nucs_bt_f=nucs,-f,--no-lcg --arm chuffed_f=chuffed,-f
python scripts/compare_solvers.py medium.txt --time-limit 20 --only kitchen --only tdtsp
```

- `-f` lets a solver use its own search. For NuCS, it is `LcgSolver` with the activities, the saved values,
  last-conflict and Luby restarts; `-f --no-lcg` is `BacktrackSolver` with dom/wdeg (the `-f` of NuCS before step
  26 of `design/proposals/lcg.md`). Without `-f`, each solver follows the search annotations of the model. Compare
  arms with the same choice.
- The cap of the medium rounds is 120 s. A full round with seven arms takes up to 16 x 7 x 120 s, about 3.7 hours.
  Test a change first with `--only` and a cap of 10 to 20 s.
- After a crash, run the same command again. The script skips the runs that are done (same instance, arm and
  flags), and runs again those that failed (`ERROR`, `KILLED`). The name of the CSV has the commit and the cap, so
  a new commit or a new cap starts a new file. Use `--tag` to give a round a name, for example `step19_s500`.

## 3. Read the results

- **Status**: `OPT` or `UNSAT` is a proof; `SAT` is a solution with no proof; `UNKNOWN` is nothing in the cap.
  `ERROR` and `KILLED` are failures of the run: read the note. A run that the hard timeout killed keeps the
  solutions that it printed before.
- **An `ERROR` is not a lost search.** The solver crashed, or it does not support the model: for example, Choco 6.0.5
  with `-lcg` has no power constraint (gbac). The tally still counts it as a run with no answer, so give the tally
  also without these instances. MiniZinc can give `UNKNOWN` and the exit code 0 for a crash, so the script reports
  each run that stops before the cap with no answer as `ERROR`. The same command runs it again, and a limit of the
  solver fails again.
- **The tally** compares each arm with the reference, one instance at a time: first the completeness, then the
  objective, then the wall time when the two runs are complete. A faster arm wins only when the other is 1.5 times
  slower and slower by 1 s or more.
- **One run for each instance.** Trust the direction of a difference, not its size.
- **The wall time includes the flattening and the start of the process.** NuCS starts Python and loads its Numba
  cache, which costs about 0.5 to 1 s. A time difference under a few seconds is not a result.
- **The wall time must not include a compilation.** The script runs `scripts/warm_cache.py` before the first run.
  A run that still adds a function to the cache gets the note "compiled N functions": its time includes the JIT,
  and a second run of the same instance would be faster. Run it again (delete its row from the CSV), and make
  `warm_cache.py` cover that path: `tests/scripts/test_warm_cache.py` checks the modes of `fzn-nucs`.
- **The notes**: "wall over the cap" means a sleep or a long flattening; run the instance again. "no statistics"
  means that the solver printed no statistics, so the JSON has nothing to explain the run. "stopped before the cap
  with no proof" on a `SAT` means that the solver failed after its last solution: the solution counts, but a complete
  run can be better.

## 4. Check a surprising result before you report it

- **A conflict is a possible soundness bug.** The script reports a proof that another arm contradicts: an optimum
  that another arm beats, or an UNSAT where another arm found a solution. Fix the assignment of the solution, and
  solve it with a third solver. A round found the `diffn` bug in this way.
- **The win of another solver can be wrong.** Check its solution in the model. Choco 4.10.18 branched only on the
  output variables (`-ocs OUTPUT`), and gave an assignment that is not a solution on surface-based-tsp. In Choco
  6.0.5, the default is `-ocs ALL`.
- **Compare the trees with Gecode only with `-c-d 1`**
  (`--arm gecode_cd1=gecode,--fzn-flags,-c-d 1`). With recomputation, Gecode counts the nodes of branch and bound
  differently.
- **Find the cause of a loss** in the statistics of the JSON before you guess. Compare the nodes per second, the
  propagator calls per node (the `PROPAGATOR_FILTER_NB_*` counters of NuCS), and the tree size. The usual causes are
  a weaker filtering (bounds and not domains), a global that NuCS decomposes, a different flattening, the search,
  and the speed of each node. `scripts/diagnose_fzn.py` gives the flattening and the propagators of one model.
- **To test whether a native global is the cause**, flatten with a copy of `nucs/fzn/share/minizinc/nucs` that does
  not have the file of that global: `minizinc -c -G <copy>`. `-I` does not replace the library of the solver.

## 5. Report

Give the commit, the cap, the arms with their flags, the tally of each arm against the reference, each conflict and
what the check found, and the path of the CSV. Say that each instance ran one time.
