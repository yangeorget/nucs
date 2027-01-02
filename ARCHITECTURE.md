# NuCS architecture

NuCS is a **Constraint Satisfaction Problem solver**. It is written in pure Python and compiled at run time by
**Numba**, a just-in-time (JIT) compiler for numeric Python. All the state of the solver lives in flat NumPy arrays that
are allocated before the search starts. This is what lets the hot path (the code that runs at every node of the search)
run in Numba's *nopython* mode, where no Python object exists and the code runs as machine code.

This document gives the shape of the code: its parts, the two solve loops, and the important decisions, each with a link
to the document that explains it. It is the place to start. The documents for the contributors are in `design/`:
[design/README.md](design/README.md) is their index, and [design/experiments.md](design/experiments.md) has the
measurements behind the decisions, with the ideas that did not pay. The user documentation is in `docs/`.

## Repository structure

- **`nucs/problems/`** — a `Problem` has `domains` (one `(min, max)` pair per variable; a variable is *bound* when
  `min == max`) and a list of propagators. A propagator is added with
  `add_propagator(ALG_*, *variable_index_iterables, parameters=...)`. `Problem.init()` flattens all of this into the
  arrays that the solver reads ([The arrays of the problem](design/data-layout.md#the-arrays-of-the-problem)).
- **`nucs/propagators/`** — one file per constraint, and `propagators.py`, which registers each constraint under a
  numeric `ALG_*` id. A propagator is the code that enforces one constraint: it reads the domains of its variables and
  removes the values that cannot be part of a solution. Each propagator is three required functions: `compute_domains_*`
  (the filtering; returns `PROP_INCONSISTENCY`, `PROP_CONSISTENCY` or `PROP_ENTAILMENT`), `get_triggers_*` (which
  changes of which variables must wake the propagator again) and `get_complexity_*` (its rank in the
  [propagation queue](design/propagators.md#the-queue)). Two more functions are optional and have defaults in
  `register_propagator`: `get_state_*` (the size of the propagator's
  [state block](design/propagators.md#the-state-block)) and `is_vacuous_*` (whether the parameters and the initial
  domains make the constraint impossible to violate, in which case it is not posted). A
  module defines `get_triggers_*`, `get_complexity_*` and `get_state_*` only when their body is its own; else the
  registration uses a shared function of `propagators.py` (`get_triggers_min_max`, `get_complexity_linear`, ...). See
  `nucs/propagators/abs_eq_propagator.py` for the minimal template.
- **`nucs/solvers/`** — the solvers. Two subpackages hold one solver each, and the modules at the top are shared. No
  shared module imports a subpackage, and no subpackage imports the other one. `backtrack/` holds `BacktrackSolver`
  (`backtrack_solver.py`), which does the search (backtracking) and the propagation. The propagation to a fixpoint is
  `bc_algorithm` (`bc_algorithm.py`), registered as `CONSISTENCY_ALG_BC` in `consistency_algorithms.py`. The search
  driver is `run_search_loop`, the compiled loop that `BacktrackSolver` calls, in the same module. `lcg/` holds
  `LcgSolver`, for lazy clause generation ([design/lcg.md](design/lcg.md)), with its own `run_search_loop` in the same
  module (`lcg_solver.py`), its own propagation (`lcg_algorithm.py`), and the parts of the learning: `literals.py`,
  `implication_trail.py`, `decisions.py`, `explanations.py`, `conflict_analysis.py` and `clause_store.py` (see [The
  solve loop of `LcgSolver`](#the-solve-loop-of-lcgsolver)). The base class of both solvers, `TreeSearchSolver`
  (`tree_search_solver.py`), holds the Python part of the search: the state, the restarts, the optimization modes and
  the growth of the arrays; a subclass gives only its compiled loop, in `_run_search_loop`. The same module holds what
  the two loops share: the statuses that say why a loop returned and the cells of the search control. The two loops also
  share `search_steps.py` (the steps of one node of the search: the stop checks, the choice of the variable, and what
  the search records after a failure and after a decision), `propagation_steps.py` (the steps of one propagator call,
  with `update_propagators`, which schedules the propagators that a change wakes) and `buckets.py` (the propagation
  queue, a priority queue in a flat array). The priority of a propagator, its bucket, comes from `compute_priority` in
  `nucs/problems/problem.py`, which computes it when the problem is built. The backtrackable state and its undo trail
  live in `state.py`; `tighten_at` is the only permitted way to write a domain. The stack of choice points, built on
  them, lives in `choicepoints.py`. `allocate_search_arrays` (`tree_search_solver.py`) lays out the state and sizes the
  undo trail and the stack for a problem. `Interrupter` (`interrupter.py`) holds the two cells that stop the compiled
  search at its next node, one for each of its two writers: `interrupt()` and the timer of a timeout. Each of the other
  modules has one part of the search: `searches.py` (the searches of a solver: the decision variables and the heuristics
  of each one), `weights.py` (the failure weights and the activities), `live_lists.py` (the lists that the variable
  heuristics read), `restart_policies.py` and `neighborhoods.py` (Large Neighborhood Search). To iterate over the
  solutions, call `solver.solve()`. To optimize, call `solver.find_best(var, DOMAIN_MIN)` or
  `solver.find_best(var, DOMAIN_MAX)`.
- **`nucs/heuristics/`** — a variable heuristic picks the next unbound decision variable; a domain heuristic picks how
  to split its domain. Both are compiled by Numba against the fixed signatures `SIGN_VAR_HEURISTIC` and
  `SIGN_DOM_HEURISTIC` in `nucs/heuristics/heuristics.py`, and called by id. The variable heuristics are in the
  subpackage `variable/` and the domain heuristics in `domain/`, one module each; `heuristics.py` registers both kinds.
- **`nucs/fzn/`** — the **FlatZinc adapter**. You write a model in MiniZinc and solve it with NuCS through `minizinc
  --solver nucs`. The pipeline is: `parser.py` (FlatZinc text → an intermediate representation) → `model.py` (`FznModel`
  builds a `Problem`) → `builtins.py` (the `BUILTINS` dispatch table, from a FlatZinc builtin name to `add_propagator`
  calls) → `value_clauses.py` (redundant clauses on the values of some variables, for `LcgSolver` only) →
  `value_filters.py` (domain-consistent filters, for the constraints with the annotation `domain`) →
  `search_annotations.py` (the search annotations and the search options → the searches, the restarts and last-conflict)
  → `runner.py` (the solve) → `output.py` (the stream of FlatZinc solutions). `fzn-nucs` is the console script that
  MiniZinc runs; `fzn-nucs --register` writes the solver configuration into `~/.minizinc/solvers`.
  `share/minizinc/nucs/` is the globals library: it keeps selected global constraints (alldifferent, gcc, lex, table)
  native, where MiniZinc would otherwise decompose them into many small constraints. To support one more builtin, add
  one entry to `BUILTINS` and, for a global that must stay native, one predicate file under `share/minizinc/nucs/`. See
  the `/add-propagator` skill, step 7.

### The solve loop

`run_search_loop`, in `backtrack_solver.py`, drives the search for one solution. It loops over two phases:

1. **Propagate to a fixpoint** (`bc_algorithm`). A *fixpoint* is the state where no propagator can remove a value
   any more. To reach it, the loop pops the cheapest triggered propagator from the queue, gathers the domains of its
   variables into `domain_buffer`, calls its `compute_domains_*`, writes the bounds it tightened back into the state,
   and puts into the queue the propagators that these changes trigger. It repeats this until the queue is empty or a
   domain becomes empty (a *wipe-out*).
2. **React to the status of the fixpoint**:

   | status | meaning | action |
   |--------|---------|--------|
   | `PROBLEM_BOUND` | the fixpoint is reached and all the variables are bound | emit the solution |
   | `PROBLEM_INCONSISTENT` | a domain wiped out | `backtrack`: pop a choice point, replay the undo log back to its mark, and schedule the propagators of the refuted decision. When optimizing, it keeps popping while the objective bound wipes out the choice point it resumes |
   | `PROBLEM_UNBOUND` | the fixpoint is reached but some variables are unbound | `branch`: the first search that still has an unbound decision variable picks one (variable heuristic) and says where to split its domain (domain heuristic). The branch that is explored is written into the state; the alternatives are parked on the choice points below it |

Between two calls of `run_search_loop` the queue is *not* filled again from the start. `backtrack` schedules
only the propagators that the parked alternative affects, or that the objective bound affects when it is applied again
to the choice point that the search resumes.

A **descent** is the search from one start at the root to the next restart. Without restarts, the whole search is one
descent. A descent is not one call of `run_search_loop`: a call also returns at each solution and each time an
array must grow, so one descent can take many calls.

### The solve loop of `LcgSolver`

`LcgSolver` (lazy clause generation) has the same two phases, and learns a clause from each failure. Its parts are in
`nucs/solvers/lcg/`, and the docstring of each module gives its rules. [design/lcg.md](design/lcg.md) explains the
concepts, then how each part works and why:

- **Literals** (`literals.py`). A literal is a fact about one bound: `[x >= v]` or `[x <= v]`, the pair
  `(var_side, value)` with `var_side = (variable << 1) | side`. The domains are intervals, so these two kinds are
  sufficient, and no Boolean variable is created for a literal.
- **The implication trail** (`implication_trail.py`). Each bound change of the path is one row, with its choice point
  (its level) and its reason: a decision, a propagator call (`REASON_PROPAGATOR`, with the first row of the call: the
  bounds that the call read), or a clause (`REASON_CLAUSE`). The rows of one bound make a chain, with skew-binary jump
  pointers, so that the analysis finds the row of a literal in O(log n) steps (`first_row`, `bound_at`). The undo trail
  still restores the state; the implication trail only records.
- **The propagation** (`lcg_algorithm`) is `bc_algorithm` with two more steps: the write-back records each change that a
  propagator makes on the implication trail, and the learned clauses propagate before each propagator call
  (`propagate_clauses`), the cheaper step first. It is compiled [without reference
  counts](design/compilation.md#no-reference-counts), as `bc_algorithm` is.
- **Decisions** (`decisions.py`). Each decision is one literal on its own choice point. The domain heuristics stay as
  they are, and their result maps to one or two literals.
- **Explanations** (`explanations.py`, and the `explain_*` functions of the propagators). To explain a row that a
  propagator wrote, the solver rebuilds the bounds that the call read, from the chains of the trail, and calls the
  `explain_fct` that the propagator registered (see the `add-propagator` skill). The default, `explain_naive`, gives
  all the bounds of the call: it is correct for each sound propagator, only long.
- **The conflict analysis** (`conflict_analysis.py`) is the first unique implication point (1UIP): from the nogood of
  the failure, it replaces the literals of the level of the conflict with their explanations, down the trail, until one
  is left. The learned clause asserts its negation at the assertion level, the highest level of the other literals. The
  activities of the variables of the conflict go up (`VAR_HEURISTIC_ACTIVITY`).
- **Learn and backjump** (`learn_and_backjump`, in `lcg_solver.py`). The clause goes into the store, the search jumps
  back to the assertion level, and the clause sets its literal there. No alternative is parked on a choice point: the
  learned clause gives the next branch. After a solution, the nogood of the solution is a conflict too: the bound of
  the objective, or the decisions of the path. `LcgSolver._backtrack` only writes it as the pending conflict, and the
  search loop analyzes it when it starts again.
- **The clause store** (`clause_store.py`). It holds the clauses of the problem, which the FlatZinc adapter gives, and
  the learned clauses. The literals of all the clauses are in flat arrays, CSR style, and each clause has two watched
  literals. The watches of a bound are in nodes, one for each value, in the order in which the values become false, so
  a bound change visits only the watches that it makes false. The implication trail is the queue of the propagation of
  the clauses: `clause_head` is its first row that the walk has not visited.
- **The reduction** (`reduce_clause_store`). After a number of conflicts that grows at each reduction, the store
  deletes half of the clauses that it can delete: the clauses that the search did not use since the last reduction
  first, then the highest LBD. It keeps the reasons of the rows of the trail, the clauses of the problem, the nogoods
  of the decisions and the glue clauses (LBD of at most 2) that the search used.

`fzn-nucs -f` uses `LcgSolver` (`--no-lcg` keeps `BacktrackSolver`, and `--lcg` uses `LcgSolver` without `-f`).
It chooses the variables by activity (`VAR_HEURISTIC_ACTIVITY`) and their values by phase saving
(`DOM_HEURISTIC_SAVED_VALUE`), with last-conflict and Luby restarts. The debug mode of `LcgSolver` replays the
implication trail at each node, and checks each explanation and each learned clause: the tests use it.

## Important decisions

Each paragraph gives a decision in short. The document that it links to tells how it works, and why.

### The data

- **The domains are intervals.** A domain is one `(min, max)` pair, with no holes: a propagator can only raise the min
  or lower the max (*bound consistency*). The filtering is weaker than with sparse domains, but all the domains are one
  flat array, and a change of a domain is a change of one or two cells ([Interval
  domains](design/data-layout.md#interval-domains)).
- **All the state is in flat arrays that are allocated before the search.** The compiled functions get them as
  positional parameters, and no Python object exists in the search. The data of the propagators is in the CSR style: one
  array for all of them, and an array of offsets. The same document has the tables of the arrays, the events, the result
  codes and the statistics, and tells in which module a constant is ([design/data-layout.md](design/data-layout.md)).

### The state of the search

- **The backtrackable state is trailed, not copied.** All that a backtrack restores is in one array, `state`: the
  domains, the entailment flags, a part of the data of the propagators, and the count of the unbound variables. An *undo
  trail* records the old value of each cell before a write, and one loop restores all of them. A choice point is a
  position in this trail and the alternative to apply later. This is a little slower than copies of the domains, but the
  size of a model has no limit ([design/choicepoints.md](design/choicepoints.md)).
- **One function writes the domains**, `tighten_at`. The trail, the test for a bound variable and the count of the
  unbound variables thus always agree ([The write barrier](design/choicepoints.md#the-write-barrier)).

### The propagators

- **A propagator is a pure function on a copy of its domains.** The engine compares the copy with the state, writes the
  changes and finds the propagators to wake. So a propagator cannot damage the state, and has nothing to restore ([A
  pure function on a copy](design/propagators.md#a-pure-function-on-a-copy)).
- **A propagator says if it is idempotent**, that is, if one call reaches its own fixpoint. The engine does not wake
  such a propagator for its own changes. A propagator that says it by mistake can make the solver give a wrong solution
  ([Idempotence](design/propagators.md#idempotence)).
- **The solver owns the data of a propagator.** A propagator can ask for a block of cells in `state`: *trailed* cells,
  which describe the current node, and *hint* cells, which stay from one call to the next at any node ([The state
  block](design/propagators.md#the-state-block)).
- **A propagator can make its calls cheaper, or remove them.** A *change report* tells the engine that a call changed
  nothing, so that it does not read the domains again. A *guard* tells which changes of a variable need no call ([Change
  reports](design/propagators.md#change-reports), [Guards](design/propagators.md#guards)).

### The search

- **What the search learns is global.** The failure weights of the propagators, the activities and the saved values of
  the variables are not trailed, and a restart keeps them ([Failure weights](design/search.md#failure-weights)).
- **The restarts, last-conflict and the objective bound are the state of the solver**, not that of a choice point. No
  undo trail records them ([Restarts](design/search.md#restarts), [Last-conflict](design/search.md#last-conflict),
  [Optimization](design/choicepoints.md#optimization)).
- **A variable heuristic does not read all the bound variables.** The search gives it a *live list*, which becomes
  shorter deeper in the tree. The choice is the same ([Live lists](design/search.md#live-lists)).

### The compiled code

- **The search does not count the references to its arrays**, as Numba does by default. So its functions cannot make an
  array, but for a few that are marked, and each function that they call is inlined or has a special decorator ([No
  reference counts](design/compilation.md#no-reference-counts)).
- **The engine reads its arrays with unsigned indices**, so that Numba adds no test for a negative index ([Unsigned
  indices](design/compilation.md#unsigned-indices)).
- **The functions are values.** The search calls the propagators, the heuristics and the consistency algorithms through
  the addresses of the compiled functions. To add one is to add an entry to a table ([Functions are
  values](design/compilation.md#functions-are-values)).
- **Everything must also run with no compiler**, under `NUMBA_DISABLE_JIT=1`, for the debugger and the coverage
  ([Without the JIT](design/compilation.md#without-the-jit)).
