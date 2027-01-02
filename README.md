![NucS logo](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/nucs.png)

![pypi version](https://img.shields.io/pypi/v/nucs?color=blue&label=pypi%20version&logo=pypi&logoColor=white)
![pypi downloads](https://img.shields.io/pypi/dm/NUCS)

![python version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fyangeorget%2Fnucs%2Fmain%2Fpyproject.toml)
![numba version](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Fyangeorget%2Fnucs%2Fmain%2Fpyproject.toml&search=numba%3D%3D%28%5B%5E%22%5D%2B%29&replace=v%241&label=numba&color=blue)
![numpy version](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Fyangeorget%2Fnucs%2Fmain%2Fpyproject.toml&search=numpy%3D%3D%28%5B%5E%22%5D%2B%29&replace=v%241&label=numpy&color=blue)

![tests](https://github.com/yangeorget/nucs/actions/workflows/test.yml/badge.svg)
![coverage](https://coveralls.io/repos/github/yangeorget/nucs/badge.svg?branch=main)
![doc](https://img.shields.io/readthedocs/nucs)
![license](https://img.shields.io/github/license/yangeorget/nucs)

NuCS is a constraint solver written 100% in Python, for Constraint Satisfaction Problems (CSP) and Constraint
Optimization Problems (COP).

- **Simple**: `pip install nucs`, then a few lines of Python for a model. There is no C++ or Java to install.
- **Fast**: [Numba](https://numba.pydata.org/) compiles the propagators, the heuristics and the search to machine code, on
  [NumPy](https://numpy.org/) arrays. NuCS is [competitive](#how-fast-is-it) with state-of-the-art solvers.
- **Full-featured**: more than 60 [propagators](#propagators), a solver that [learns from its
  failures](#lazy-clause-generation), restarts, large neighborhood search, and a [MiniZinc](#minizinc) adapter.
- **Open**: you can write your own propagators, heuristics and consistency algorithms in Python. Numba compiles them in
  the same way as those of NuCS.

## Installation

```bash
pip install nucs
```

NuCS needs Python 3.12 or later. The first run of a model also compiles the code that it uses, which takes some seconds.
Numba keeps the result on the disk for the next runs.

## A first model

Put 8 queens on a chessboard, so that no queen attacks another one:

```python
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_ALLDIFFERENT
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver

n = 8
problem = Problem([(0, n - 1)] * n)  # one variable for each row: the column of its queen
problem.add_propagator(ALG_ALLDIFFERENT, range(n))  # the columns
problem.add_propagator(ALG_ALLDIFFERENT, range(n), range(n))  # the diagonals in one direction, with offsets
problem.add_propagator(ALG_ALLDIFFERENT, range(n), range(0, -n, -1))  # and in the other direction

solver = BacktrackSolver(problem)
print(next(solver.solve()))  # the first solution
print(len(solver.find_all()))  # the number of solutions: 92
```

For an optimization, `solver.find_best(variable, DOMAIN_MIN)` gives the solution with the smallest value of a variable.

## NuCS in action

NuCS comes with more than 20 [examples](https://github.com/yangeorget/nucs/tree/main/nucs/examples). The times below are
those of the solver, on an Apple M4.

### Solve the [12-queens problem](https://www.csplib.org/Problems/prob054/) in 3 ms

```bash
python -m nucs.examples.queens -n 12 --log-level WARNING
```

![queens](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/queens.gif)

With `--find-all --no-display-solutions`, it finds the 14,200 solutions in 0.8 s.

### Find the best schedule of a [job shop](https://en.wikipedia.org/wiki/Job-shop_scheduling) in 5 ms

The instance `la01` has 10 jobs and 5 machines. NuCS finds 9 better and better schedules, and proves that the last one is
optimal. Run this example from a clone of this repository, which has the datasets.

```bash
python -m nucs.examples.jobshop --dataset datasets/examples/jobshop/la01.json --log-level WARNING
```

![jobshop](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/jobshop.gif)

### Prove that the optimal [Golomb ruler](https://www.csplib.org/Problems/prob006/) with 10 marks has length 55 in 0.1 s

```bash
python -m nucs.examples.golomb -n 10 --log-level WARNING
```

![golomb](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/golomb.gif)

## How fast is it?

We compared NuCS, with its `LcgSolver`, with other solvers on 39 instances of the
[MiniZinc Challenge](https://www.minizinc.org/challenge/) 2023 and 2024. The table gives the number of instances where
NuCS is better, equal or worse:

| NuCS against | learns clauses | better | equal | worse |
|---|---|---|---|---|
| Choco 6.0.5 | no | 17 | 15 | 6 |
| Gecode 6.4.0 | no | 14 | 17 | 8 |
| Choco 6.0.5 with `-lcg` | yes | 8 | 19 | 8 |
| CP-SAT 9.15 | yes | 9 | 11 | 19 |
| Chuffed 0.14.0 | yes | 7 | 12 | 19 |

So NuCS is ahead of Gecode and Choco, at the level of Choco when Choco also learns clauses, and behind CP-SAT and
Chuffed. The `BacktrackSolver` of NuCS, which learns no clauses, is at the level of Choco (8, 22, 8) and a little behind
Gecode (5, 24, 10).

The instances, one for each problem, were drawn at random before the first run. Each solver had 120 s and one thread on an
Apple M4, and followed the search annotations of the model. A solver is better when only it completes the search, when it
finds a better objective, or when the two complete the search and it is clearly faster. The runs where the other solver
crashed are not counted. This comparison is of January 1, 2027, with NuCS at commit `4b0d3431`, just before 21.1.0. The
script is [compare_solvers.py](https://github.com/yangeorget/nucs/blob/main/scripts/compare_solvers.py).

## Propagators

A propagator removes from the domains the values that cannot satisfy its constraint. These are the main ones:

| Family | Propagators |
|---|---|
| Arithmetic | linear equations, inequalities and disequations, sum, product, division, modulo, absolute value, minimum, maximum |
| Logic | reified and half-reified comparisons, conjunction, if-then-else |
| Counting | `alldifferent`, `gcc` (global cardinality), `count`, `nvalue` |
| Arrays and tables | `element`, `member`, `inverse`, `arg_min`, `arg_max`, `relation` (table), `regular` (automaton) |
| Order | `increasing`, `lexleq`, `value_precede` |
| Scheduling and packing | `cumulative`, `disjunctive`, `diffn`, `bin_packing_load` |
| Graphs | `circuit`, `subcircuit`, `connected`, `tree` |

The [reference](https://nucs.readthedocs.io/en/latest/reference/reference_propagators.html) has the full list, and the
[documentation](https://nucs.readthedocs.io/en/latest/propagators.html) tells how to write a propagator.

## Lazy clause generation

`BacktrackSolver` forgets a failure when it goes back. `LcgSolver` learns from it: it finds the decisions that cause the
failure, and keeps the reason as a clause, which prunes the rest of the search. It takes the same problems. This
technique, lazy clause generation (LCG), is also the one of Chuffed and CP-SAT.

For example, the job shop `mt10` (10 jobs and 10 machines) was published in 1963, and its optimum was proved only in 1989.
`LcgSolver` proves it in about 25 s. After 30 s, the `BacktrackSolver` of the example is still at 1089.

```python
import json

from nucs.constants import DOMAIN_MIN
from nucs.examples.jobshop.jobshop_problem import JobShopProblem
from nucs.heuristics.heuristics import DOM_HEURISTIC_SAVED_VALUE, VAR_HEURISTIC_ACTIVITY
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy
from nucs.solvers.searches import Search
from nucs.solvers.solver import OPTIM_PRUNE

with open("datasets/examples/jobshop/mt10.json") as file:
    problem = JobShopProblem(json.load(file)["jobs"])
solver = LcgSolver(
    problem,
    searches=[Search(var_heuristic=VAR_HEURISTIC_ACTIVITY, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)],
    restart_policy=RestartPolicy(RESTART_LUBY, scale=500),
    last_conflict=True,
)
solution = solver.find_best(problem.makespan, DOMAIN_MIN, mode=OPTIM_PRUNE)
print(solution[problem.makespan])  # 930
```

## MiniZinc

[MiniZinc](https://www.minizinc.org/) is a modeling language that many solvers can read. NuCS has an adapter for FlatZinc,
the format that MiniZinc gives to the solvers. Register NuCS one time, then solve your models with it:

```bash
fzn-nucs --register
minizinc --solver nucs model.mzn         # the search of the model
minizinc --solver nucs --lcg model.mzn   # the same search, with LcgSolver
minizinc --solver nucs -f model.mzn      # a free search, with LcgSolver
```

The adapter supports integer, Boolean and set variables, but no float variables. It gives the main global constraints of
MiniZinc directly to the propagators above, with no decomposition. The
[documentation](https://nucs.readthedocs.io/en/latest/minizinc.html) has the options and the annotations.

## Documentation

- The [documentation](https://nucs.readthedocs.io/) tells how to use NuCS.
- [ARCHITECTURE.md](https://github.com/yangeorget/nucs/blob/main/ARCHITECTURE.md) and the
  [design documents](https://github.com/yangeorget/nucs/blob/main/design/README.md) tell how it works.
- [CONTRIBUTING.md](https://github.com/yangeorget/nucs/blob/main/CONTRIBUTING.md) is for the developers.
- [CHANGELOG.md](https://github.com/yangeorget/nucs/blob/main/CHANGELOG.md) tells what changed between releases, including
  the 15.0.0, 16.0.0, 17.0.0 and 22.0.0 migration notes.

NuCS has the [MIT license](https://github.com/yangeorget/nucs/blob/main/LICENSE.md).
