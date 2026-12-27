# NuCS architecture

NuCS is a **Constraint Satisfaction Problem solver**. It is written in pure Python and compiled at run time by
**Numba**, a just-in-time (JIT) compiler for numeric Python. All the state of the solver lives in flat NumPy arrays that
are allocated before the search starts. This is what lets the hot path (the code that runs at every node of the search)
run in Numba's *nopython* mode, where no Python object exists and the code runs as machine code.

This document gives the shape of the code and the decisions behind it. It is the place to start. The design documents
for contributors are in `design/`, and [design/experiments.md](design/experiments.md) has the measurements behind the
decisions, with the ideas that did not pay. The user documentation is in `docs/`.

## Repository structure

- **`nucs/problems/`** — a `Problem` has `domains` (one `(min, max)` pair per variable; a variable is *bound* when
  `min == max`) and a list of propagators. A propagator is added with
  `add_propagator(ALG_*, *variable_index_iterables, parameters=...)`. `Problem.init()` flattens all of this into the
  arrays that the solver reads (see
  [Data-oriented state](#data-oriented-state--all-solver-state-lives-in-preallocated-numpy-arrays)).
- **`nucs/propagators/`** — one file per constraint, and `propagators.py`, which registers each constraint under a
  numeric `ALG_*` id. A propagator is the code that enforces one constraint: it reads the domains of its variables and
  removes the values that cannot be part of a solution. Each propagator is three required functions:
  `compute_domains_*` (the filtering; returns `PROP_INCONSISTENCY`, `PROP_CONSISTENCY` or `PROP_ENTAILMENT`),
  `get_triggers_*` (which changes of which variables must wake the propagator again) and `get_complexity_*` (the
  cost of a call, which orders the propagation queue). Two more functions are optional and have defaults in
  `register_propagator`: `get_state_*` (the size of the propagator's state block, see
  [Propagator state](#propagator-state-a-solver-owned-block-per-propagator)) and
  `is_vacuous_*` (whether the parameters and the initial domains make the constraint impossible to violate, in which
  case it is not posted). A module defines `get_triggers_*`, `get_complexity_*` and `get_state_*` only when their
  body is its own; else the registration uses a shared function of `propagators.py` (`get_triggers_min_max`,
  `get_complexity_linear`, ...). See `nucs/propagators/abs_eq_propagator.py` for the minimal template.
- **`nucs/solvers/`** — the solvers. Two subpackages hold one solver each, and the modules at the top are shared. No
  shared module imports a subpackage, and no subpackage imports the other one. `backtrack/` holds `BacktrackSolver`
  (`backtrack_solver.py`), which does the search (backtracking) and the propagation. The propagation to a fixpoint is
  `bc_algorithm` (`bc_algorithm.py`), registered as `CONSISTENCY_ALG_BC` in `consistency_algorithms.py`. The search
  driver is `run_search_loop`, the compiled loop that `BacktrackSolver` calls, in the same module. `lcg/` holds
  `LcgSolver`, for lazy clause generation ([design/lcg.md](design/lcg.md)), with its own `run_search_loop` in the same
  module (`lcg_solver.py`), its own propagation (`lcg_algorithm.py`), and the parts of the learning: `literals.py`,
  `implication_trail.py`, `decisions.py`, `explanations.py`, `conflict_analysis.py` and `clause_store.py` (see
  [The solve loop of `LcgSolver`](#the-solve-loop-of-lcgsolver)). The base class of both solvers, `TreeSearchSolver`
  (`tree_search_solver.py`), holds the Python part of the search: the state, the restarts, the optimization modes and
  the growth of the arrays; a subclass gives only its compiled loop, in `_run_search_loop`. The same module holds what
  the two loops share: the statuses that say why a loop returned and the cells of the search control.
  The two loops also share `search_steps.py` (the steps of one node of the search: the stop checks, the choice of the
  variable, and what the search records after a failure and after a decision), `propagation_steps.py` (the steps of one
  propagator call, with `update_propagators`, which schedules the propagators that a change wakes) and `buckets.py` (the
  propagation queue, a priority queue in a flat array). The priority of a propagator, its bucket, comes from
  `compute_priority` in `nucs/problems/problem.py`, which computes it when the problem is built. The backtrackable state
  and its undo trail live in `state.py`; `tighten_at` is the only permitted way to write a domain. The stack of choice
  points, built on them, lives in `choicepoints.py`. `allocate_search_arrays` (`tree_search_solver.py`) lays out the
  state and sizes the undo trail and the stack for a problem. `Interrupter` (`interrupter.py`) holds the two cells that
  stop the compiled search at its next node, one for each of its two writers: `interrupt()` and the timer of a timeout.
  To iterate over the solutions, call `solver.solve()`. To optimize, call `solver.find_best(var, DOMAIN_MIN)` or
  `solver.find_best(var, DOMAIN_MAX)`.
- **`nucs/heuristics/`** — a variable heuristic picks the next unbound decision variable; a domain heuristic picks how
  to split its domain. Both are compiled by Numba against the fixed signatures `SIGN_VAR_HEURISTIC` and
  `SIGN_DOM_HEURISTIC` in `nucs/heuristics/heuristics.py`, and called by id. The variable heuristics are in the
  subpackage `variable/` and the domain heuristics in `domain/`, one module each; `heuristics.py` registers both kinds.
- **`nucs/fzn/`** — the **FlatZinc adapter**. You write a model in MiniZinc and solve it with NuCS through
  `minizinc --solver nucs`. The pipeline is: `parser.py` (FlatZinc text → an intermediate representation) → `model.py`
  (`FznModel` builds a `Problem`) → `builtins.py` (the `BUILTINS` dispatch table, from a FlatZinc builtin name to
  `add_propagator` calls) → `search_annotations.py` (the search annotations and the search options → the searches,
  the restarts and last-conflict) → `runner.py` (the solve) → `output.py` (the stream of FlatZinc solutions).
  `fzn-nucs` is the console script that MiniZinc runs; `fzn-nucs --register` writes the solver configuration into `~/.minizinc/solvers`.
  `share/minizinc/nucs/` is the globals library: it keeps selected global constraints (alldifferent, gcc, lex, table)
  native, where MiniZinc would otherwise decompose them into many small constraints. To support one more builtin, add
  one entry to `BUILTINS` and, for a global that must stay native, one predicate file under `share/minizinc/nucs/`.
  See the `/add-propagator` skill, step 7.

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
  (its level) and its reason: a decision, a propagator call (`REASON_PROPAGATOR`, with the first row of the call:
  the bounds that the call read), or a clause (`REASON_CLAUSE`). The rows of one bound make a chain, with skew-binary jump
  pointers, so that the analysis finds the row of a literal in O(log n) steps (`first_row`, `bound_at`). The undo
  trail still restores the state; the implication trail only records.
- **The propagation** (`lcg_algorithm`) is `bc_algorithm` with two more steps: the write-back records each change
  that a propagator makes on the implication trail, and the learned clauses propagate before each propagator call
  (`propagate_clauses`), the cheaper step first. It is compiled without the reference-counting runtime, as
  `bc_algorithm` is (see [The search is compiled without the reference-counting
  runtime](#the-search-is-compiled-without-the-reference-counting-runtime)).
- **Decisions** (`decisions.py`). Each decision is one literal on its own choice point. The domain heuristics stay as
  they are, and their result maps to one or two literals.
- **Explanations** (`explanations.py`, and the `explain_*` functions of the propagators). To explain a row that a
  propagator wrote, the solver rebuilds the bounds that the call read, from the chains of the trail, and calls the
  `explain_fct` that the propagator registered (see the `add-propagator` skill). The default, `explain_naive`, gives
  all the bounds of the call: it is correct for each sound propagator, only long.
- **The conflict analysis** (`conflict_analysis.py`) is the first unique implication point (1UIP): from the nogood of
  the failure, it replaces the literals of the level of the conflict with their explanations, down the trail, until
  one is left. The learned clause asserts its negation at the assertion level, the highest level of the other
  literals. The activities of the variables of the conflict go up (`VAR_HEURISTIC_ACTIVITY`). It is compiled
  without the reference-counting runtime, as `lcg_algorithm` is.
- **Learn and backjump** (`learn_and_backjump`, in `lcg_solver.py`). The clause goes into the store, the search jumps
  back to the assertion level, and the clause sets its literal there. No alternative is parked on a choice point: the
  learned clause gives the next branch. After a solution, the nogood of the solution is a conflict too: the bound of
  the objective, or the decisions of the path. `LcgSolver._backtrack` only writes it as the pending conflict, and the
  search loop analyzes it when it starts again.
- **The clause store** (`clause_store.py`). The literals of all the clauses are in flat arrays, CSR style, and each
  clause has two watched literals. The watches of a bound are in nodes, one for each value, in the order in which the
  values become false, so a bound change visits only the watches that it makes false. The implication trail is the
  queue of the propagation of the clauses: `clause_head` is its first row that the walk has not visited.
- **The reduction** (`reduce_clause_store`). After a number of conflicts that grows at each reduction, the store
  deletes half of the clauses that it can delete: the clauses that the search did not use since the last reduction
  first, then the highest LBD. It keeps the reasons of the rows of the trail, the nogoods of the decisions and the
  glue clauses (LBD of at most 2) that the search used.

`fzn-nucs -f` uses `LcgSolver` (`--no-lcg` keeps `BacktrackSolver`, and `--lcg` uses `LcgSolver` without `-f`).
It chooses the variables by activity (`VAR_HEURISTIC_ACTIVITY`) and their values by phase saving
(`DOM_HEURISTIC_SAVED_VALUE`), with last-conflict and Luby restarts. The debug mode of `LcgSolver` replays the
implication trail at each node, and checks each explanation and each learned clause: the tests use it.

## Constants

`nucs/constants.py` holds the constants that several layers share: the protocols that a propagator (`PROP_*`,
`EVENT_MASK_*`), a domain heuristic (`DECISION_*`) and the solver (`DOMAIN_*`, `BB_*`) are written against, and
the logging levels. A constant that belongs to one module lives in that module: `CHOICEPOINT_*` in
`nucs/solvers/choicepoints.py`, `OFFSETS_*`, `INFO_*` and `PROBLEM_*` in `nucs/problems/problem.py`, `SOLVER_*` and
`SEARCH_CONTROL_*` in `nucs/solvers/tree_search_solver.py`, `OPTIM_*` in `nucs/solvers/solver.py`,
`TIGHTENING_UTRAIL_ENTRY_NB` in `nucs/solvers/state.py`, `STEP_TIGHTENING_NB` in
`nucs/solvers/tree_search_solver.py`, `STATS_*` in `nucs/statistics.py`.

The `SIGN_*` signatures are the fixed function types through which the compiled code calls a function by id (see
[Functions are values](#functions-are-values)). Each lives with the registry that compiles against it:
`SIGN_COMPUTE_DOMAINS` and `SIGN_GET_TRIGGERS` in `nucs/propagators/propagators.py`, `SIGN_CONSISTENCY_ALG` in
`nucs/solvers/backtrack/consistency_algorithms.py`, `SIGN_VAR_HEURISTIC` and `SIGN_DOM_HEURISTIC` in
`nucs/heuristics/heuristics.py`.

### Domain rows

A domain is one `(min, max)` pair of `int32`. A variable is the index of its domain.

| index | constant | meaning |
|-------|----------|---------|
| 0 | `DOMAIN_MIN` | lower bound |
| 1 | `DOMAIN_MAX` | upper bound |

A variable is **bound** when its two columns hold the same value. Note that `DOMAIN_GROUND = 2` is not a domain column:
it is the third event bit, which happens to have the value `2`.

### Events

When a propagator tightens a domain, an event mask describes the change. The pair `(variable, event)` is the key into
the triggers table. There are `EVENT_MASK_NB = 8` masks (the bit combinations `0..7`).

| bit | value | constant | set when |
|-----|-------|----------|----------|
| 0 | 1 | `EVENT_MASK_MIN` | the min of the domain increased |
| 1 | 2 | `EVENT_MASK_MAX` | the max of the domain decreased |
| 2 | 4 | `EVENT_MASK_GROUND` | the domain became one value (`min == max`) |

### Result codes

Two different sets of codes use the values `0/1/2`:

| value | propagator (`compute_domains_*`) | consistency algorithm (`bc_algorithm`) |
|-------|----------------------------------|----------------------------------------|
| 0 | `PROP_INCONSISTENCY` — a domain wiped out | `PROBLEM_INCONSISTENT` — backtrack |
| 1 | `PROP_CONSISTENCY` — filtered, still active | `PROBLEM_UNBOUND` — branch |
| 2 | `PROP_ENTAILMENT` — satisfied by all the remaining tuples, so the propagator is deactivated | `PROBLEM_BOUND` — solution |

*Entailment* means that the constraint holds for every assignment that the current domains still permit. An entailed
propagator has nothing left to do, so the solver stops waking it until a backtrack makes it active again.

### Statistics

`nucs/statistics.py` owns the statistics array. The `STATS_IDX_*` constants index one `int64` array of
`STATS_MAX = 11` counters (`statistics`); `statistics_init` allocates it and `statistics_as_dictionary` reads it back
under the `STATS_LBL_*` labels. The module is a leaf: it takes the number of algorithms and their names as arguments
instead of importing the propagator registry. Thus a compiled module can import a counter index without importing the
registry behind it.

| idx | label | counts |
|-----|-------|--------|
| 0 | `ALG_BC_NB` | calls of the bound-consistency algorithm |
| 1 | `PROPAGATOR_ENTAILMENT_NB` | propagator entailments |
| 2 | `PROPAGATOR_FILTER_NB` | propagator calls |
| 3 | `PROPAGATOR_FILTER_NO_CHANGE_NB` | propagator calls that changed nothing |
| 4 | `PROPAGATOR_INCONSISTENCY_NB` | inconsistencies found by a propagator |
| 5 | `SOLUTION_NB` | solutions found |
| 6 | `SOLVER_BACKTRACK_NB` | backtracks |
| 7 | `SOLVER_CHOICE_DEPTH` | the current depth of the stack of choice points |
| 8 | `SOLVER_CHOICE_NB` | choices (branches) made |
| 9 | `SOLVER_ELAPSED_TIME` | the solve time (accumulated in ns, reported in ms) |
| 10 | `SOLVER_RESTART_NB` | restarts from the root |

## Important decisions

### Interval domains only — bound consistency, no holes

A domain is one `(min, max)` pair of `int32`. There is no sparse set and no bitmap, so a propagator cannot remove a
value from the middle of a domain: it can only raise the min or lower the max. This is *bound consistency*. The trade
is this: the pruning is weaker than with arc consistency (which can remove any value), but the domains form one flat,
contiguous array, which is O(1) to index and cheap to copy. That is what makes the decisions below on choice points
and on multiprocessing work.

### Data-oriented state — all solver state lives in preallocated NumPy arrays

There is no Python object in the hot path. Everything is allocated once, when the solver is created, and the compiled
functions take many positional array arguments instead of a solver object. That is deliberate. The data of each
propagator is laid out in the CSR style (*compressed sparse row*, the layout of sparse matrices): one flat array holds
the data of all the propagators one after the other, and an `offsets` array says where the slice of each propagator
starts in it. `propagator_variables` and `propagator_parameters` are stored this way, and so is the trigger map.

| array | shape | indexed by | holds |
|-------|-------|-----------|-------|
| `propagator_infos` | `(P, 3)` uint8 | propagator | `[INFO_ALGORITHM, INFO_PRIORITY, INFO_COPIES]` (in `nucs/problems/problem.py`): its `ALG_*` id, the index of its bucket in the queue, and 1 when the propagator has a variable more than once: `bc_algorithm` and `lcg_algorithm` then intersect the copies in the write-back (`update_domains_of_copies`, `update_domains_of_copies_with_reasons`), and the triggers of the variable are the union of the watchers of its copies (`variable_trigger`) |
| `offsets` | `(P+1, 4)` uint32 | propagator | `[OFFSETS_VARIABLE, OFFSETS_PARAM, OFFSETS_STATE, OFFSETS_STATE_HINT]`: where the slice of each propagator starts in the two arrays below; it ends where the slice of the next propagator begins. `OFFSETS_STATE` and `OFFSETS_STATE_HINT` address its state block (see [Propagator state](#propagator-state-a-solver-owned-block-per-propagator)) |
| `propagator_variables` | `(Σ arity,)` uint32 | flat (CSR) | the variables of every propagator, one after the other |
| `propagator_parameters` | `(Σ params,)` int32 | flat (CSR) | the parameters of every propagator, one after the other |
| `triggers` | `(2 · Σ triggers,)` int32, or `3 ·` with local guards | flat (CSR) | the propagators to wake, grouped by `(variable, event)`; then, in the second part, the index in `state` of the guard of each of them, 0 for none, negative for a local guard; then, in the third part, the cell that tells if a local guard is valid (see [Guards](#guards)) |
| `triggers_offsets` | `(domain_nb · 8 + 1,)` int32 | `variable · 8 + event` | where each group starts in `triggers` |
| `propagator_weights` | `(P + 2,)` float64 | propagator | the failure weight of each propagator, then the increment of the next failure and its growth (see [Failure weights](#failure-weights--learned-global-never-trailed)) |
| `variable_activity` | `(domain_nb + 2,)` float64 | variable | the activity of each variable, then the increment of the next conflict and its growth: the layout of `propagator_weights`; only the conflict analysis of `LcgSolver` raises it (see [Failure weights](#failure-weights--learned-global-never-trailed)) |
| `saved_values` | `(domain_nb,)` int64 | variable | the value of each variable in the last solution, or, in `LcgSolver`, when a backjump or a restart last unbound it; `SAVED_VALUE_NONE` before that; `DOM_HEURISTIC_SAVED_VALUE` reads it (phase saving) |

`P` is `propagator_nb`. A dense trigger table of shape `(domain_nb, 8, propagator_nb)` would be almost empty, so the
propagators that watch `(variable, event)` are the slice `triggers[triggers_offsets[variable·8 + event] : … + 1]`.

### Failure weights — learned, global, never trailed

`bc_algorithm` knows which propagator failed, and records it in `propagator_weights` (`nucs/solvers/weights.py`). The
dom/wdeg variable heuristic reads these weights: it chooses the unbound variable with the smallest ratio of domain size
to *weighted degree*, which is the sum of the weights of its live propagators. A propagator is live for `x` when it is
not entailed and has an unbound variable other than `x`.

- **The weights are not backtracked.** A failure says that a constraint is hard, and that stays true in every part of
  the tree. So the weights are not in `state`, the undo trail never sees them, and `choicepoint_init` does not clear
  them: an `OPTIM_RESET` restart keeps what the previous descents learned. Choco and Gecode do the same.
- **Decay costs one cell, not a pass over the weights.** Each propagator starts at 1, and a failure adds the current
  increment. With `weight_decay < 1` (the AFC of Gecode), each failure makes the increment larger by
  `1 / weight_decay`, which has the same effect as making all the older weights smaller. When the increment passes
  `1e100`, one pass divides all the cells by the same factor, which keeps every ratio. With the default decay of 1,
  the weight of a propagator is 1 plus its number of failures, which is the dom/wdeg of Choco.
- **The heuristic sees the network, and no variable heuristic pays for it.** `SIGN_VAR_HEURISTIC` gives every
  variable heuristic the entailment flags, the propagator tables, the trigger table, the weights and the variable
  activities.
- **The variable activities follow the same rules.** `variable_activity` has the layout of the weights, and the
  functions of `weights.py`. The conflict analysis of `LcgSolver` adds the increment to each variable of a conflict,
  once (`weights_add`), then grows the increment once (`weights_grow`, with `activity_decay`); the activity heuristic
  (VSIDS) reads them. `BacktrackSolver` has no conflict analysis, so its activities stay equal.
- **The saved values are the third array that the search learns.** `saved_values` holds a value for each variable:
  each solution writes all of them, and in `LcgSolver` each backjump or restart writes the variables that it unbinds
  (`save_bound_values` reads the rows of the implication trail that it removes). `SIGN_DOM_HEURISTIC` gives the array
  to every domain heuristic; `DOM_HEURISTIC_SAVED_VALUE` reads it.
- **The propagators of a variable come from the trigger table.** A propagator is listed under each `(variable, event
  mask)` that its trigger intersects. So the row of the mask of all the events (`watchers`) lists every propagator that
  watches the variable, each one once, in increasing order. A [separate
  table](design/experiments.md#a-table-from-each-variable-to-its-propagators) would also list the propagators that never
  wake on the variable (for example a linear constraint whose coefficient for that variable is 0). Such a propagator
  cannot fail because of the variable, so it must not add to its weight.
- **A failure that no propagator reports gets no weight.** When `backtrack` applies the objective bound again and a
  domain becomes empty, no propagator failed.

### Restarts and last-conflict — solver state, not choice-point state

Both live in `search_control`, a small `int64` array that `run_search_loop` reads and writes, and that the
undo trail never records. It holds: the failure limit of the current descent, the number of failures since the last
start from the root, whether last-conflict is on, the conflict variable, the variable of the last decision, and the
three cells of the live lists (next section).

- **A restart is the reset of `OPTIM_RESET`, triggered by a failure limit.** At the top of its loop,
  `run_search_loop` returns `SOLVER_RESTART` when the failures reach the limit. It does this before it starts
  a filtering, so the state it leaves is not a half-done one. `_next_solution` takes the next limit of the policy
  (`nucs/solvers/restart_policies.py`), and `_reset_to_root` goes back to the root with `choicepoint_init`, empties the
  queue and fills it again. The propagator weights stay.
- **The objective of the best solution is applied again at the root.** In `OPTIM_RESET`, the bound of the best
  solution is written once, at the root, and a restart undoes it. In `OPTIM_PRUNE`, the bound is armed, but
  `backtrack` only applies it to the choice points that it resumes. So after each restart, `_tighten_objective_at_root`
  reads the armed bound in `bb` and applies it again, with a mark of 0. Without this, the search would find worse
  solutions again after each restart. `bb` is armed in both modes: in `OPTIM_RESET`, the root already holds the
  bound, so `backtrack` finds it applied and changes nothing.
- **An enumeration stops restarting at its first solution**, because a restart would find the solutions emitted so
  far a second time. Before the first solution, a restart loses nothing.
- **The conflict variable is the variable of the last *decision* that led to a failure**, not that of the choice point
  that the backtrack resumes. A branch records its variable; a failure moves it to the conflict cell; a refutation
  clears the record, so a failure that follows a refutation keeps the conflict variable. This is what makes
  last-conflict useful: after `x` fails on all its values, the search refutes an earlier decision on `y` and tries `x`
  again first, which tests at once whether `y` was the cause. The variable of the resumed choice point replaces `x` by
  `y`, and gives [no gain](design/experiments.md#last-conflict-on-the-variable-of-the-resumed-choice-point).

- **The conflict variable keeps the order of the searches.** `variable_searches` gives the search that owns each
  variable, and the conflict variable only takes the decision of that search. The searches before it have no unbound
  variable left when the loop reaches it, so the sequential order holds.

### Live lists: a variable heuristic does not scan the bound variables

A variable heuristic scans the decision variables of its search at each choice, and deep in the search most of them are
bound.

When at least half of the variables of a list are bound, the search copies the others into a new list, in the same
order, and the heuristic gets this one (`nucs/solvers/live_lists.py`). The heuristic makes the same choice, so **the
search tree does not change**.

- **The lists are a stack, and nothing is trailed.** A list made at a node stays correct below it, because the variables
  that are bound there stay bound. So a row has the level of its node. The head of each search loop keeps the lowest
  level since the last choice (`record_level`), and the next choice removes the rows above it. `_reset_to_root` removes
  all the rows, because it gives the initial domains again.
- **A look needs a reason.** A list loses half of its variables only after as many variables of the problem were bound.
  The search has the count of the unbound variables, so it reads the list again only when this count is low enough.
  Thus a choice costs at most one more scan, and the lengths n, n/2, n/4... fit in one more array of n cells.
- **The limit of the next look is also correct only below its node**, so each look adds a row, also when the list stays
  the same. With the limit in the row of the list, the limit is too low after a backtrack above the node, and a search
  with many auxiliary variables keeps its full list. No test on the answers or on the tree can see this, so the test is
  on the exact property: more than half of the variables of a list are unbound, at each choice.
- **A finished search is not called again.** The searches are sequential, so a row for a search says that the earlier
  searches have no unbound variable, and the choices below start at this search.
- **A heuristic must accept it: `register_var_heuristic(..., ignores_bound=True)`.** `critical_resource` does not: the
  bound start times are a part of the load of a resource. The default is `False`, because a custom heuristic can read
  the bound variables too.

The [measurements](design/experiments.md#live-lists-for-the-variable-heuristics) also tell why a heap ordered by
activity is not necessary.

### Backtrackable state is trailed, not copied

The *undo trail* (`utrail_*` in the code) is an undo log: before a cell is written, its old value is recorded, so
that a backtrack can restore it. `LcgSolver` adds a second trail, the *implication trail* (`itrail_*`, in
`nucs/solvers/lcg/implication_trail.py`): it restores nothing, but records each bound change with its reason.
Every backtrackable value lives in one flat `int32` array, and one undo log restores all of it:

```
              0                     2n                2n+P              2n+P+S      2n+P+S+1
state (int32) [ ----- domains ----- | --- entailed --- | propagator state | unbound ]     n = domain_nb, P = propagator_nb, S = total propagator state width
```

`domains` is an `int32[:, ::1]` view of the head of `state`, and `entailed` a view of its middle: the same memory,
addressed the way each reader wants it. So the flat index of `(variable, bound)` is `(variable << 1) | bound`, and
that of propagator `p` is `2n + p`. An undo trail entry is `(flat index, old value)`, with nothing that says what kind of
cell it is. Thus restoring a domain bound, making an entailed propagator active again, and rolling back the count of
unbound variables are the same instruction. The propagator state sits between the entailment flags and the unbound
count, so `unbound_index()`, which is `len(state) - 1`, does not depend on it. See
[Propagator state](#propagator-state-a-solver-owned-block-per-propagator).

| array | shape | dtype | role |
|-------|-------|-------|------|
| `state` | `(2·domain_nb + P + 1,)` | int32 | all the backtrackable state |
| `utrail_log` | `(T, 2)` | int32 | the undo log |
| `utrail_top` | `(1,)` | int32 | the size of the undo trail |
| `utrail_indices` | `(len(state),)` | int32 | the index of the last undo trail entry of each cell, `-1` when there is none |
| `choicepoints` | `(H, 5)` | int32 | per choice point: `[CHOICEPOINT_UTRAIL_MARK, CHOICEPOINT_VARIABLE, CHOICEPOINT_BOUND, CHOICEPOINT_VALUE, CHOICEPOINT_ITRAIL_MARK]` |
| `choicepoint_top` | `(1,)` | uint32 | the depth of the search |

A choice point is where the search makes a decision and parks the alternatives, to come back to them later. A push
copies nothing: it records the position of the undo trail (the *mark*) and the single-bound tightening to apply on
return, and it writes only the branch that it explores. The alternatives are not built until the search reaches them.

**This trades time for the memory ceiling, deliberately.** An array with a copy of the domains for each choice point
takes 64 KB for each variable, allocated before the solve, whatever the search does. With the trail, there is no ceiling
on the size of a model. The cost is 5-15% of the throughput: on the small models, one contiguous copy is faster than the
scattered writes of the trail ([measurements](design/experiments.md#a-trail-in-place-of-copies-of-the-domains)). `H` and
`T` are starting sizes, not ceilings: `run_search_loop` stops when either array is full, and the solver doubles it and
continues, losing nothing of the search.

The write barrier (the code that records the old value on the undo trail before a write) lives in one place,
`tighten_at`, which is the only site that writes a domain: the propagation, the branching, the objective clamp, and a
custom consistency algorithm. Entailment is the exception: it has a semantic guard (a flag is only written where it has
just been read as clear), so it does not need the positional one.

See `design/choicepoints.md` for the mechanism in detail: the exact rule that the barrier implements and why each part
of it is necessary, what the three decision kinds are, and what the two `OPTIM_*` modes do.

### Propagators are stateless pure functions on a scratch buffer

`compute_domains_*` receives a copy of the domains of its own variables only (`domain_buffer`, sized once to the
largest arity), and changes that copy. `update_domains` then compares the copy with the real domains to derive the
events. The consequences: a propagator that finds an inconsistency halfway through cannot corrupt the global state,
the computation of the events is in one place, and there is no per-propagator state to restore on a backtrack.

### Propagator state: a solver-owned block per propagator

`compute_domains_*` takes a third argument, `prop_state`: a slice of `state`, of type `int32[::1]`, that belongs to
this propagator. It is addressed in the CSR style, exactly like `propagator_variables` and `propagator_parameters`:
the `OFFSETS_STATE` column of `offsets` holds, for each propagator, the start of its block. These are *absolute*
indices into `state`, not indices from 0: `Problem` already knows the base, `2 * domain_nb + propagator_nb`, so
`bc_algorithm` slices `state[offsets[p, OFFSETS_STATE]:offsets[p+1, OFFSETS_STATE]]` directly, with no extra argument
for the base. A fourth column, `OFFSETS_STATE_HINT`, splits the block in two: it is where the untrailed *hint* suffix
of `p` starts. So the trailed prefix that the engine must save is
`[offsets[p, OFFSETS_STATE], offsets[p, OFFSETS_STATE_HINT])`, and both bounds come out of the row of `offsets` that
the slicing has already loaded. A width that is per propagator belongs in the per-propagator table; a separate array
for it would be a second cache line on the per-call path and one more argument through `SIGN_CONSISTENCY_ALG`.
`register_propagator` takes an optional `get_state_fct`, which returns `(trailed_nb, hint_nb)` and defaults to
`(0, 0)`. A propagator that asks for no block costs nothing: no branch, no cache line, no undo trail entry.

There are two tiers, defined by their contract:

- **Tier A — hints (untrailed).** The result of the filtering must be the same whatever the block contains. A stale
  hint costs time, never correctness. Nothing is trailed, nothing is restored, the non-JIT path is untouched, and the
  root value of a fresh block is what `np.zeros` gives it. `alldifferent` and `gcc` use this tier today (see below).
- **Tier B — semantic state (trailed).** The cells are a function of the current domains, maintained incrementally: the
  engine trails the block, and the propagator keeps it in step with the domains. **Six propagators use it**: `lexleq`
  trails the two positions where its scan continues; `relation` trails the size of its sparse set of live tuples;
  `count_eq`, `count_eq_c`, `count_geq_c` and `count_leq_c` trail the two counters of their live set, at an arity of
  `LIVE_SET_MIN_ARITY` or more. The engine gives this tier two things. First, `bc_algorithm` trails the
  `trailed_nb`-wide prefix of a propagator, unconditionally, through the same `utrail_set` that a domain write uses,
  right before it calls `compute_domains_*`. Second, `choicepoint_init` clears every trailed prefix, so a search that
  restarts from the root does not carry a block forward. That second thing is not housekeeping but soundness:
  `OPTIM_RESET` *drops* the undo trail instead of unwinding it, so nothing restores a block the way a backtrack would,
  and a propagator is entitled to read its block as a description of the node at which it is called. Left uncleared, a
  block gives [wrong answers](design/experiments.md#skipping-the-bound-variables-of-linear_leq_c), not slow searches.
  Zero is the root value by construction (it is what `np.zeros` gives the block, and what a propagator with state reads
  as "cold"), so clearing *is* the restore; a Tier-B block that needed a non-zero root value would still need seeding.
  The untrailed hint suffixes are deliberately left alone: a hint is valid from any node by contract, and clearing them
  would throw away exactly the warm sort permutations that an optimization restart most wants to keep.
  `TestPropagatorStateIsBacktracked` pins this on a Tier-B propagator that is local to the test, so the test does not
  depend on a shipped propagator.

Because the barrier runs before the call, a propagator that returns `PROP_INCONSISTENCY` halfway through may already
have written its state block, and that is safe: the block was trailed on entry, and `utrail_undo` restores it like any
other cell.

#### Reporting what changed

A propagator call costs three passes over its variables, not one: `bc_algorithm` **gathers** them into `domain_buffer`,
the propagator **filters**, and `update_domains` **writes back**, walking the variables again to see what moved and to
wake the propagators that watch it. The write-back can be the largest of the three, and most calls give it nothing to
find ([measurements](design/experiments.md#a-report-of-the-calls-that-change-nothing)).

So a propagator can say that it changed nothing. When it is registered with `reports_changes=True`, the report is the
**first cell of the hint suffix**: the default state block is that cell, and a `get_state_fct` that is given must
reserve it. The engine sets that cell to `1` before every call and reads it back after; a `0` lets it skip
`update_domains` entirely. The equivalence is exact: the gather copies `state` into `prop_domains`, so "the propagator
wrote nothing" means "`prop_domains == state`", which means "`update_domains` finds no event and schedules nobody".

- **The cell is untrailed, and could not be anything else.** It describes the call that has just happened, not the
  node, so there is nothing about it to restore. It never sees the undo trail, `choicepoint_init` or the entry barrier.
- **Setting the cell to `1` first is what makes the default safe.** A propagator that forgets to answer gets the
  scan that it would have got anyway. Only the other direction is a bug, and a silent one: a propagator that reports
  `0` after it narrowed something drops that pruning, and the engine cannot tell, because the check would be the scan
  it avoids. For this reason `PropagatorTest` holds every reporting propagator to it, on every call of every curated
  case.
- **Opting in costs no change of the ABI.** It is a property of the algorithm, one bit of its word in
  `ALGORITHM_FLAGS`, next to `PROP_FLAG_IDEMPOTENT`, and not a second array. A
  second array would be a second parameter through `SIGN_CONSISTENCY_ALG`, and thus a breaking change for
  every custom consistency algorithm, for one bit. `PROP_FLAG_GUARDED` and `PROP_FLAG_LOCAL_GUARDS` (see
  [Guards](#guards)) are two more; four bits are left.

Twenty-four propagators report: `linear_eq_c`/`leq_c`/`geq_c`/`neq_c`, `sum_eq`/`eq_c`/`leq_c`/`geq_c`,
`count_eq`/`eq_c`/`leq_c`/`geq_c`, `alldifferent`, `gcc`, `lexleq`, `inverse`, `nvalue`, `regular`, `relation`,
`value_precede_chain`, and the four `element_l_eq`/`_c`/`_alldifferent`/`_c_alldifferent`. All of them are n-ary: a
propagator with two variables has at most two write-back iterations to skip, and it would pay the report on every call
to skip them. The set of reporting propagators is meant to stay small.

There are four ways to answer, and the shape of the propagator picks one:

- **Nothing at all.** In `count_geq_c` and `linear_neq_c`, every write is in a branch that returns entailment, so
  reaching `PROP_CONSISTENCY` already means that nothing was written, and they report unconditionally. Check for this
  shape before you write one of the three below.
- **A `changed` local**, set at each write and read at the one `PROP_CONSISTENCY` return. This is the linear and sum
  family, where the filtering is one flat loop.
- **A snapshot**, for the four `element_l_eq` variants. What matters is not how many write sites there are but how
  many domains can be written. `element_l_eq_alldifferent` has a dozen write sites, several inside its two scanning
  loops, but it can narrow only `i` and `v`, and it already keeps a snapshot of `v` for its own purposes, so the
  report costs two extra loads. Its one write to `l` is tested where it happens.
- **Clear on entry, set at each write**, for `lexleq` and `inverse`. The filtering of `lexleq` is spread over four
  functions that call each other; that of `inverse` over two helpers called four times, each returning a bare "still
  consistent" bool. In both cases a flag would have to be threaded back through every return. Clearing the cell at
  the entry point (which overrides the `1` the engine set) and setting it at each write gives the same answer, leaves
  the helper signatures alone, and survives any control flow. For `lexleq` each write enforces `x_i <= y_i` or
  `x_i < y_i`, so one inline helper (`enforce_leq`) narrows and reports in one place.

**A propagator that is called has new domains.** It is scheduled only when one of *its own* variables has changed. So
"most calls change nothing" is not the same claim as "the same input occurs again", and a [cache keyed on the
domains](design/experiments.md#a-cache-keyed-on-the-exact-domains) never hits.

`relation` keeps a **sparse set of live tuples**. A tuple that no longer fits inside the domains can never fit again, so
the set of tuples worth testing only shrinks down a branch, and the scan costs the tuples still alive instead of the
whole table. That is simple tabular reduction, and what the table propagators of Gecode and Choco do. Only the *count*
of ruled-out tuples is trailed, one cell; the permutation is a hint, for the reason that a sparse set always permits:
every swap stays inside the window that its choice point handed down, so restoring the count restores the set. This pays
because skipping a tuple skips a loop over the columns
([measurements](design/experiments.md#a-sparse-set-of-live-tuples-in-relation)); [skipping a variable in a linear
constraint](design/experiments.md#skipping-the-bound-variables-of-linear_leq_c) saves one multiply-add and costs a full
indirection.

`count_eq` keeps a **live set of the x_i that are still undetermined**, which is the shape of `relation` applied to a
much narrower body. An `x_i` is undetermined while `a` is inside its domain and it is not fixed to `a`. It leaves that
state in two ways: by losing `a` (it can never equal `a`, so it leaves `count_max`) or by grounding on `a` (it must
equal `a`, so it joins `count_min`). Neither departure can be undone inside a branch, so the first pass costs the
elements that have not departed instead of all n. So do the other two passes, which only ever act on an undetermined
`x_i` anyway, and whose case analysis collapses once every element scanned is known to have `a` strictly inside its
bounds. Two cells are trailed: the size of the live prefix, biased by one so that a zeroed block reads as cold, and
`count_min`. `count_max` is not stored at all, since `count_max = count_min + live_nb`; this matters because the engine
copies the trailed prefix on every call.

**`count_leq_c`, `count_geq_c` and `count_eq_c` have the same live set, but only from an arity of
`LIVE_SET_MIN_ARITY`.** They count the same predicate over the same monotone set, with one more short-circuit:
`count_min` can only rise and `count_max` can only fall, so either bound can settle the constraint before anything is
scanned. The engine trails the two cells at every call, a cost that is fixed while the saving grows with the arity
([measurements](design/experiments.md#a-live-set-of-variables-in-the-count-propagators)). Below the limit, `get_state_*`
reserves no live set and `compute_domains_*` takes the plain scan, which is an inlined helper because at these arities
the call itself costs.

A live set needs a set that becomes small, which [the pairs of
`diffn`](design/experiments.md#a-live-set-of-pairs-in-diffn) do not. The engine does not tell a propagator *what*
changed: [a record of the changes](design/experiments.md#giving-the-propagator-a-record-of-the-changes) costs more than
the scan that it saves.

#### Guards

A change report makes a call cheaper; a guard removes the call. `neq` and `linear_neq_c` can filter in two cases only: a
variable becomes bound, or the forbidden value of the last unbound variable becomes a bound. An event mask can say the
first case (`EVENT_MASK_GROUND`), but not the second one, because it depends on a value: with `x = 5` and `x != y`, a
new minimum `y >= 5` must wake the propagator.

So each entry of the trigger map has a second int32, the index in `state` of the *guard* of the propagator for this
variable (0 for none). A guard is two cells, `below` and `above`: while `x_min < below` and `x_max > above`,
`update_propagators` does not put the propagator in the queue. The module `nucs/propagators/guards.py` gives the
functions that write them, and the rule that makes them correct. `register_propagator(guarded=True)` reserves the cells
at the end of the state block.

- **The guards are not trailed**, for the same reason as the watches of a clause. A guard says that the domain still has
  some values, and a backtrack only makes the domains larger, so what was true below stays true above. The guards of the
  comparisons use this directly: the values that they keep prove, in each node, that the bounds decide nothing. For
  `b <=> x = y`, x and y keep a common value, and one of them keeps one more value.
- **`linear_neq_c` has a weaker proof.** Its guards imply only that their variables are not bound, and it filters only
  when one variable or none is unbound. A guard that comes from another node is thus correct while two variables or more
  are unbound. When only one is unbound, another one became bound, which broke its guard, and the call wrote the guard
  of the last one again. This proof is not sufficient when a boolean says if the disequality must hold: with a free `b`,
  two unbound variables with disjoint domains fix `b`.
- **A condition that can be false after a backtrack cannot be a guard.** `x <= y + c` that must hold filters nothing
  while `x_max <= y_max + c`, but `x_max` was larger before. So when `b` is true, `leq_c_reif` clears its guards, and
  each change of a bound makes a call.
- **A block of zeros accepts no change.** `below` is stored with its sign bit inverted (`GUARD_BIAS`), so that a new
  block reads as the smallest int32. A plain 0 would say "no call while `x_min < 0 < x_max`".
- **A variable that a propagator has more than once has no guard in the map**: one change is then a change of two of the
  domains of the propagator. The other variables of the propagator keep their guards.
- **The guards are in the second part of `triggers`**, not in a new array, which would be a new parameter of
  `SIGN_CONSISTENCY_ALG`. The slices `triggers[start:end]` that the heuristics read stay the same.

To widen the triggers to `EVENT_MASK_MIN_MAX`, with no guard, gives the same search, but [many more
calls](design/experiments.md#guards-on-neq-and-linear_neq_c).

The ten reified and half-reified comparisons (`eq`, `neq`, `eq_c`, `neq_c`, `leq_c`) use guards too. Here they add no
filtering: they only remove [calls that find the comparison still
open](design/experiments.md#guards-on-the-reified-comparisons).

`element_l_eq` and `element_l_eq_c` (`l_i = v`) use **local guards**. While `i` is not bound, only four variables of `l`
matter, whatever its size: the ends of `i`, which must have a value in common with `v`, and one variable for each bound
of `v`. But which four depends on the domain of `i`. So, contrary to the guards above, these are
correct in the node of the call and below it, and wrong after a backtrack over the call: a guard that comes from the
other branch, where `i` was in another range, accepts a change of the variable that now matters.

- **One trailed cell tells if the guards are valid**, the last one of the trailed prefix. `utrail_state_prefix` sets it
  to 0 *before* it logs it, and the propagator sets it to 1 when it has written its guards. So a backtrack over a call
  always gives 0, and the guards are then not used until the next call.
- **The other propagators pay nothing.** The index of a local guard is negative in `triggers`: `update_propagators` looks
  at the cell only for these. The index of the cell is in a third part of `triggers`, which exists only when a
  propagator of the problem has local guards.
- **`i` and `v` have no guard**, because the guards of `l` depend on them: each of their changes makes a call.
- **A call writes the guards of eight variables at most**: the four that were watched, and the four that are watched
  now. All the others accept each change since the first call.
- **The lists of real models have copies**, a constant or a variable more than once in the list. So the rule for copies
  above is for the variable and not for the propagator: the other variables keep their guards.

`element_l_eq_alldifferent` and `element_l_eq_c_alldifferent` have no guards: their lists are short, and a call costs no
more than the guards. The [measurements](design/experiments.md#local-guards-on-element_l_eq-and-element_l_eq_c) have
this prototype and the other variants that lost.

### The search is compiled without the reference-counting runtime

NRT is the runtime of Numba that counts the references to each array. With the runtime on, an `inline="always"` helper
increments the count of every array it takes on entry and decrements it on exit: Numba inlines at the level of its own
IR, so the argument handling of the callee comes with it. Those calls survive into the machine code as real calls, which
force live values onto the stack around them, and the source does not show them. So the whole search is compiled with
the option `_nrt=False`: the two `run_search_loop`, `bc_algorithm`, the functions that they call (`branch`, `backtrack`,
`utrail_undo`, `decide`, `learn_and_backjump`, the conflict analysis...), and `compute_domains` of all the propagators
except four. The gain was measured three times: for [the propagation
loop](design/experiments.md#the-propagation-loop-without-reference-counts), [the conflict
analysis](design/experiments.md#the-conflict-analysis-without-reference-counts) and [the full
search](design/experiments.md#the-full-search-without-reference-counts).

Two rules come with it, and both are enforced:

- **Nothing in the loop may allocate an array or index a typed list.** Either fails to compile with "NRT required but
  not enabled". That is why a propagator is called through `call_compute_domains` and an `int64` array of compiled
  addresses, not through a typed list of functions. An assignment of a slice (`a[i:j] = b[k:l]`) allocates too: Numba
  first copies the source. Write a loop.
- **Every compiled function that the loop calls must be `inline="always"`, or have the option too.** A function compiled
  on its own is inlined by LLVM as whichever context first compiled it into the cache left it, and the cache key does
  not record that context. That fails nothing; it only makes the speed of the loop depend on the history of the cache.
  `tests/solvers/backtrack/test_bc_algorithm.py` forces the bad case (it compiles the queue helpers in a
  reference-counted context first) and fails if the compiled loop holds any refcount call.
  `tests/solvers/lcg/test_conflict_analysis.py` checks the options, and the compiled bodies of the analysis, of
  `explain_and_mark` and of `explain_propagator`. `tests/test_numba_helper.py` walks through the callees of the loops
  and of each propagator, and fails on one that is not inlined and has no option.

`_nrt` is a private option of Numba. Numba is pinned to an exact version, and `tests/test_numba_helper.py` pins the
option on the decorators, so an upgrade that drops or ignores it fails a test, not a benchmark.

The consequences in the code:

- **Two decorators say it** (`nucs/numba_helper.py`): `njit_no_refcount`, and `njit_allocating` for a function that
  makes arrays and that a function without the runtime calls (`argsort_large`, the two checks of the debug mode). The
  second is necessary: a function with no option gets the one of the first function that calls it.
- **A loop returns only a status.** It cannot make the array of the solution, so `_next_solution` copies it from the
  domains when the status is `SOLVER_SOLUTION`.
- **The heuristics are also called by address**, with `function_at`. No typed list of functions is left.
- **Four propagators keep the runtime**, because they make arrays at each call: `bin_packing_load`, `cumulative`,
  `cumulative_var` and `disjunctive`.
- **The explain functions keep it too**: without the counts, `-f` takes the same time. `explain_propagator` calls them
  through their compiled addresses, as the loop calls the propagators.

### The engine reads its arrays with unsigned indices

In Python, `a[-1]` is the last cell. So for each access `a[i]` with a signed index, Numba adds a test:
`i + n if i < 0 else i`. LLVM removes the test when it knows that `i` is not negative: the variable of a `range`, a
value loaded from a `uint32` array (`offsets`, `propagator_variables`), or an index after a test `i >= 0`. It cannot
know the sign of a value loaded from an `int32` array: the queue, `triggers`, the undo trail, the implication
trail and the learned clauses.

Three rules avoid these tests:

- **Cast at the access, and only there: `a[np.uint64(i)]`.** The cast costs nothing. Do not use the result in
  arithmetic: in Numba and in NumPy, `uint64 + int64` gives a `float64`.
- **Write `i < 0`, not `i == -1`, to test for the end of a list.** After the test, LLVM knows the sign of `i`, with no
  cast.
- **Give an unsigned view to a block of indices: `prop_state.view(np.uint32)`.** Most propagators index with the
  variable of a `range`, and need nothing. But `alldifferent` and `gcc` follow links that they store in their state
  block. With the view, LLVM knows the sign at each load, and the code of the algorithm does not change.

`tests/solvers/backtrack/test_bc_algorithm.py` counts these tests in the compiled loop. One stays: the end of a slice.

An index that is negative by mistake reads outside the array. Without the JIT, NumPy stops with an error, so run the
tests with `NUMBA_DISABLE_JIT=1` after a change to an index. For example, `gcc` needs its domains inside its values, so
`is_vacuous_gcc` refuses another domain when the constraint is posted.

The search does not change, and the gain is largest where the propagators are short
([measurements](design/experiments.md#unsigned-indices-in-the-engine)).

### Functions are values

The functions that the solver calls by id (the propagators, the heuristics, the consistency algorithms) are *values*,
not names: each registry compiles its functions against one fixed signature (`SIGN_*`), and the compiled search calls
them through their compiled address (`addresses_from_functions`, then `function_at`; see the rules above). A new
propagator or heuristic is therefore one more entry in a table, and the compiled search does not change.

### The pure-Python escape hatch is a hard constraint

Everything must also run under `NUMBA_DISABLE_JIT=1`, which runs the code as plain Python (for debugging, for coverage,
and for real tracebacks). This is why, in this mode, `addresses_from_functions` gives the list of the Python functions,
which `function_at` reads. Do not introduce a construct that only Numba can run without a non-JIT fallback.
