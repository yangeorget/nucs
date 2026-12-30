# The search

This document describes what the search learns and records outside of the backtrackable state: the failure weights, the
restarts, last-conflict and the live lists. The two solvers share all of it. [choicepoints.md](choicepoints.md)
describes how `BacktrackSolver` branches and backtracks, and [lcg.md](lcg.md#part-6--search-with-learning) what
`LcgSolver` does in place of it.

## One node

At each node, the search loop calls the steps of `nucs/solvers/search_steps.py`, which are the same for the two solvers:

1. `record_level` keeps the lowest level since the last choice, for the [live lists](#live-lists).
2. `stop_status` tells if the search must stop: an interruption, the failure limit of the descent, or a full array.
3. The propagation runs. After a failure, `record_failure` counts it and sets the [conflict variable](#last-conflict).
4. `select_variable` finds the variable to branch on. The searches are sequential: the first search that has an unbound
   decision variable chooses with its own heuristics. When no search chooses and a variable is unbound, the loop returns
   `SOLVER_NO_DECISION`, and the solver raises an error. This node is not a failure: a backtrack would lose the solutions
   below it, and `LcgSolver` would learn a wrong clause from it. The constructor cannot find this mistake in the
   searches, because the propagation can bind a variable that no search has.
5. `record_decision` counts the decision and keeps its variable.

A *descent* is the search from one start at the root to the next restart.

## The search control

`search_control` is a small `int64` array that the search loop reads and writes, and that the undo trail never records:

| cell | meaning |
|---|---|
| `SEARCH_CONTROL_RESTART_LIMIT` | the failure limit of the descent, -1 for no limit |
| `SEARCH_CONTROL_FAILURE_NB` | the failures since the last start from the root |
| `SEARCH_CONTROL_LAST_CONFLICT` | 1 when last-conflict is on |
| `SEARCH_CONTROL_CONFLICT_VARIABLE` | the conflict variable, -1 for none |
| `SEARCH_CONTROL_DECISION_VARIABLE` | the variable of the last decision, -1 after a refutation |
| `SEARCH_CONTROL_LEVEL` | the lowest level since the last choice |
| `SEARCH_CONTROL_LIVE_LIST_NB` | the number of rows in use in the live lists |
| `SEARCH_CONTROL_LIVE_SEARCH_NB` | the live lists are for the searches before this one |

## Failure weights

The propagation loop knows which propagator failed, and records it in `propagator_weights` (`nucs/solvers/weights.py`).
The dom/wdeg heuristic reads these weights: it chooses the unbound variable with the smallest ratio of the size of its
domain to its *weighted degree*, which is the sum of the weights of its live propagators. A propagator is live for `x`
when it is not entailed and has another unbound variable.

- **The weights are not trailed, and not reset.** A failure says that a constraint is hard, and this is true in each
  part of the tree. So the weights are not in `state`, and a restart keeps what the earlier descents learned. Choco and
  Gecode do the same.
- **The decay costs one cell, not a pass over the weights.** Each propagator starts at 1, and a failure adds the current
  increment. With `weight_decay < 1` (the AFC of Gecode), each failure divides the increment by `weight_decay`: this is
  the same as making all the older weights smaller. When the increment is more than `1e100`, one pass multiplies all the
  cells by the same factor, which keeps their ratios. With the default decay of 1, the weight is 1 plus the number of
  failures, which is the dom/wdeg of Choco.
- **The propagators of a variable come from the trigger map** (`watchers`). They are those that wake on the variable,
  and not all those that have it: a linear constraint that gives the variable a coefficient of 0 cannot fail because of
  it, so it must not add to its weight. For this reason, there is no [other
  table](experiments.md#a-table-from-each-variable-to-its-propagators).
- **A failure that no propagator found adds to no weight.** For example, the objective bound can empty a domain in
  `backtrack`.

`SIGN_VAR_HEURISTIC` gives the entailment flags, the tables of the propagators, the trigger map, the weights and the
activities to each variable heuristic. So a new heuristic that reads the constraints needs no change of the search.

### Activities and saved values

The search learns two more arrays, with the same rule: not trailed, and not reset.

- **`variable_activity`** has the layout of the weights and uses the same functions. Only the conflict analysis of
  `LcgSolver` raises the activities ([lcg.md](lcg.md#61-activity)): it adds the increment to each variable of a conflict
  (`weights_add`), then divides the increment by `activity_decay` one time (`weights_grow`). With `BacktrackSolver`,
  they stay equal.
- **`saved_values`** has one value for each variable: that of the last solution. `LcgSolver` also saves the value that a
  variable had when a backjump or a restart unbinds it ([lcg.md](lcg.md#62-value-choice)). `SIGN_DOM_HEURISTIC` gives
  the array to each domain heuristic, and `DOM_HEURISTIC_SAVED_VALUE` reads it.

## Restarts

A restart policy (`nucs/solvers/restart_policies.py`) gives the failure limit of each descent. When the failures reach
the limit, the search loop returns `SOLVER_RESTART`. It makes this test before a propagation, so it never stops in the
middle of one. The solver then draws the next limit and goes back to the root (`_reset_to_root`): the initial domains,
no choice point, and all the propagators in the queue.

- **The objective bound is applied again at the root.** A restart undoes the bound that is written in the domains, and
  `backtrack` applies it only to the choice points that it resumes. So `_tighten_objective_at_root` reads the best value
  in `bb` and writes the bound, with a mark of 0. Without it, each descent would find worse solutions again.
  [Optimization](choicepoints.md#optimization) tells what the two modes do.
- **An enumeration stops its restarts at the first solution**: a restart would find the same solutions again. Before the
  first solution, a restart loses nothing.
- **The limits must grow for a complete search.** This is true for the linear, geometric and Luby policies, but not for
  a constant limit, which MiniZinc permits.
- **A neighborhood makes the search incomplete.** In a Large Neighborhood Search (`nucs/solvers/neighborhoods.py`), each
  return to the root after a solution also fixes some variables to their values in the best solution. A descent that has
  no solution then proves nothing, and the solver restarts. Only a descent with no fixed variable, or an empty root, is
  a proof. `LcgSolver` does not fix them at the root: they are [assumptions](lcg.md#47-optimization-and-enumeration).

## Last-conflict

With last-conflict (Lecoutre et al., 2009), the variable that caused the last failure takes the next decision, while it
is unbound.

- **The conflict variable is the variable of the last decision that led to a failure.** It is not the variable of the
  choice point that the backtrack resumes. `record_decision` keeps the variable of the decision, and `record_failure`
  moves it to the conflict variable. A failure that comes directly after a refutation has no decision, so the conflict
  variable stays the same. After `x` fails on all its values, the search refutes an earlier decision on `y` and tries
  `x` again first: this tells immediately if `y` was the cause. The variable of the resumed choice point would put `y`
  in the place of `x`, and gives [no gain](experiments.md#last-conflict-on-the-variable-of-the-resumed-choice-point).
- **The order of the searches stays.** The conflict variable takes only the decisions of the search that owns it
  (`variable_searches`). The searches before it have no unbound variable when the loop comes to it.

## Live lists

A variable heuristic reads all the decision variables of its search at each choice, and deep in the search most of them
are bound. So when half of the variables of a list or more are bound, the search copies the others into a new list, in
the same order, and the heuristic gets this one (`nucs/solvers/live_lists.py`). The heuristic makes the same choice:
**the search tree does not change**.

- **The lists are a stack, and nothing is trailed.** A list is correct at the node that made it and below, because the
  bound variables stay bound there. So each row has the level of its node, and the next choice removes the rows whose
  level is above the lowest level since the last choice. A return to the root removes all of them.
- **The search reads a list only when it can become shorter.** Half of the variables of a list are bound only after as
  many variables of the problem were bound. The search has the count of the unbound variables, so each row has a limit:
  read the list again when the count is at this limit or under it. A choice thus costs at most one more scan, and the
  lengths n, n/2, n/4... fit in one more array of n cells.
- **The limit is also correct only below its node.** So each look adds a row, also when the list stays the same. If the
  look changed the limit of the row of the list, the limit would be too low after a backtrack above the node, and the
  search would keep a list that is too long. The answers and the tree would be the same, so the test is on the property:
  more than half of the variables of a list are unbound, at each choice
  (`test_live_lists_update_along_random_descents`).
- **A search that is complete is not called again.** A row for a search also says that the searches before it have no
  unbound variable, so the choices below start at this search.
- **A heuristic must accept it**: `register_var_heuristic(..., ignores_bound=True)`. The default is `False`, because a
  custom heuristic can read the bound variables. `critical_resource` does: the tasks with a fixed start are a part of
  the load of a resource.
- **A list of less than 16 variables stays as it is** (`LIVE_LIST_MIN_LENGTH`).

The [measurements](experiments.md#live-lists-for-the-variable-heuristics) also tell why a heap that is ordered by
activity is not necessary.
