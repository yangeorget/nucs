# Choice points and trailing

This document describes how NuCS saves and restores the state of the search: the undo trail, the write barrier, and the
stack of the choice points. The code is in `nucs/solvers/state.py` (the state and the undo trail) and
`nucs/solvers/choicepoints.py` (the choice points, `branch` and `backtrack`).

`LcgSolver` uses the same state, the same undo trail and the same stack, but it parks no alternative on a choice point:
its learned clauses give the next branch ([lcg.md](lcg.md#42-decisions)). It also has a second trail, the *implication
trail*, which restores nothing: it records each change of a bound with its reason
([lcg.md](lcg.md#33-the-implication-trail)). The sections [Branching](#branching-only-the-explored-branch-is-written)
and [Backtracking](#backtracking) are thus about `BacktrackSolver` only.

## One mechanism

All that a backtrack restores is in one flat `int32` array, and one undo log restores it:

```
              0                     2n                2n+P                 2n+P+S    2n+P+S+1
state (int32) [ ----- domains ----- | --- entailed --- | propagator state | unbound ]
   n = domain_nb, P = propagator_nb, S = the size of all the state blocks
   domains  = state[:2n].reshape(domain_nb, 2)      an int32[:, ::1] view of the same memory
   entailed = state[2n : 2n+P]                      1 when a propagator is entailed
   unbound  = state[-1]                             the number of the unbound variables
   index of (variable, bound) = (variable << 1) | bound
   index of propagator p      = 2n + p
```

An entry of the undo trail is `(index, old value)`, and nothing in it tells the kind of the cell. So one loop,
`utrail_undo`, restores a bound, makes an entailed propagator active again, restores the [trailed
cells](propagators.md#trailed-cells) of a propagator, and restores the count of the unbound variables, with the same
instruction. This is why there is one array. The [hint cells](propagators.md#hint-cells) of the propagators are in the
array too, but they are never on the trail.

The count is the last cell, so its index (`unbound_index`) does not depend on the other parts.

Nothing else is saved. The propagation queue is *not* restored on a backtrack: `backtrack` schedules only the
propagators that the refuted decision wakes. This is why the choice point records this decision.

**Why a trail, and not a copy of the domains for each choice point.** The trail has no limit on the size of a model: it
records only the cells that change, where the copies take 64 KB for each variable before the search starts. The price is
5% to 15% of the speed: on the small models, one copy of a small array is faster than scattered writes
([measurements](experiments.md#a-trail-in-place-of-copies-of-the-domains)).

### Trailed, or indexed by the choice point

Two kinds of values come back on a backtrack:

- **Backtrackable state**: a value that existed before the choice point and must come back after it. It is on the trail:
  the bounds, the entailment flags, the trailed cells of the propagators, the count of the unbound variables.
- **The data of a choice point**: a value that describes the choice point and means nothing without it. It is in a row
  of `choicepoints`, and to decrement `choicepoint_top` is sufficient to restore it.

The second kind cannot be on the trail: an undo to the mark of the choice point would remove the decision that
`backtrack` is about to apply.

## Data structures

| array | shape | dtype | role |
|---|---|---|---|
| `state` | `(2n + P + S + 1,)` | int32 | all the backtrackable state; `domains` and `entailed` are views of it |
| `utrail_log` | `(T, 2)` | int32 | the undo log: `[index, old value]` |
| `utrail_top` | `(1,)` | int32 | the number of entries of the undo log |
| `utrail_indices` | `(len(state),)` | int32 | the last entry of each cell, `-1` for none |
| `choicepoints` | `(H, 5)` | int32 | the stack of the choice points |
| `choicepoint_top` | `(1,)` | uint32 | the index of the top of the stack |

`utrail_top` and `choicepoint_top` are arrays with one cell, because several compiled functions change them, and Numba
cannot pass a scalar by reference. `T` and `H` are the sizes at the start, and not limits: see [Growing](#growing).

A row of `choicepoints` has these columns:

| column | meaning |
|---|---|
| `CHOICEPOINT_UTRAIL_MARK` | the *mark*: the size of the undo trail when the choice point branched |
| `CHOICEPOINT_VARIABLE`, `CHOICEPOINT_BOUND`, `CHOICEPOINT_VALUE` | the alternative to apply when the search comes back: a bound of a variable, and its new value |
| `CHOICEPOINT_ITRAIL_MARK` | the size of the implication trail when the choice point branched; only `LcgSolver` uses it |

A branch writes the first four columns together, and a backtrack reads them together, so they are in one row.

## The write barrier

Each write that a backtrack must undo goes through `utrail_set`. It implements this rule:

> a write to a cell can skip the undo trail **only if** the trail already has a live entry *for this cell*, at an index
that is not below the mark of the current choice point.

```python
entry = utrail_indices[cell_idx]
if not mark <= entry < utrail_sz:
    utrail_log[utrail_sz, 0] = cell_idx
    utrail_log[utrail_sz, 1] = old
    utrail_indices[cell_idx] = utrail_sz
    utrail_sz += 1
state[cell_idx] = value
```

An extra entry is always safe: the undo goes from the last entry to the first, so the oldest value wins. A missing entry
corrupts the state.

- **"For this cell" is necessary, and an index in the live part does not prove it.** When the trail becomes shorter and
  grows again, an old index can point to the entry of another cell. So `utrail_undo` clears the index of each entry that
  it removes: an old index is always `-1`. The cost is one write for each removed entry, and not a test at each write.
- **The barrier is for each bound, not for each variable.** One call can write the two bounds of a variable at the same
  choice point. A barrier for each variable would skip the second one and never restore it.
- **There is no counter of the choice points to compare with.** With such a counter, each function that changes the
  stack would have to increment it, and one of them could forget. It would also overflow an int32 after about 2 billion
  nodes.

**Entailment does not need the test.** A flag goes only from active to entailed, and it is written only where it was
just read as active, so a choice point writes it at most one time. `record_entailment` calls `utrail_push`, which adds
the entry with no test, and records its index so that the undo clears it.

**`tighten_at` is the only place that writes a domain**: for the filtering of a propagator, a decision, the objective
bound, and a custom consistency algorithm. So the barrier, the test for a bound variable and the count of the unbound
variables always agree. The count is 0 when the problem is solved, and no function computes it again: this is how
`bc_algorithm` knows that it has a solution.

`tighten_at` does not schedule the propagators. It returns the events, and its caller gives them to
`update_propagators`, because only the propagation loop knows which propagator [not to
wake](propagators.md#idempotence). It gets the size of the undo trail and returns the new one, so that a propagation
keeps this size in a register.

## The stack

`choicepoint_top[0]` is the depth of the search. `state` always has the domains of the choice point where the search
*is*. The rows below it have, for each earlier choice point, the mark to go back to and the alternative to apply. When
the top is 0 and there is no alternative, the search is complete.

`choicepoint_init` goes back to the root: the initial domains, all the propagators active, their trailed cells at 0, an
empty undo trail with no index, and `choicepoint_top` at 0.

## Branching: only the explored branch is written

The domain heuristic only tells *where* to split the domain: a kind and a value. `branch` does the rest. For
`DECISION_LE`:

```python
mark = utrail_top[0]
park_alternative(choicepoints, choicepoint, mark, variable, DOMAIN_MIN, value + 1)  # for later
choicepoints[choicepoint + 1, CHOICEPOINT_UTRAIL_MARK] = mark  # the choice point where the search continues
choicepoint_top[0] = choicepoint + 1
events, utrail_sz = tighten_at(..., mark, mark, variable, domain_min, value)  # the branch to explore now
```

A push copies nothing. The domains of an alternative do not exist until the search comes to it: the row has only the
bound to tighten. Such a tightening is safe to apply again.

| kind | explored now | parked, the deepest first | heuristics |
|---|---|---|---|
| `DECISION_LE` at `v` | `[min, v]` | `[v+1, max]` | `min_value` (`v` = min), `split_low` (`v` = middle) |
| `DECISION_GT` at `v` | `[v+1, max]` | `[min, v]` | `max_value` (`v` = max-1), `split_high` (`v` = middle) |
| `DECISION_EQ` at `v` | `[v, v]` | `[min, v-1]`, then `[v+1, max]` | `mid_value`, `min_cost`, `random_value` |

`saved_value` uses the three kinds: `DECISION_EQ` at the saved value when it is between the two bounds, `DECISION_LE` or
`DECISION_GT` at the nearest bound when it is not, and `DECISION_LE` at the middle when there is no saved value.

`DECISION_EQ` parks two choice points, and the order of the two is that of an enumeration
(`tests/heuristics/domain/test_mid_value_dom_heuristic.py`). When `v` is a bound of the domain, `branch` makes a split
in two. When `v` is outside of the domain, `branch` moves it to the nearest bound: `min_cost` returns `-1` when no value
has a positive cost. The branches must cover the domain, or the enumeration would lose solutions.

## Backtracking

`backtrack` does these steps:

1. When `choicepoint_top` is 0, return `False`: the search is complete.
2. Decrement `choicepoint_top`.
3. Undo the trail down to the mark of this row (`utrail_undo`). This restores all the state.
4. Apply the alternative of the row through `tighten_at`, so that a later backtrack undoes it, and schedule the
   propagators that it wakes.
5. When the solver optimizes, apply the objective bound to the domains (`tighten_objective`), and schedule the
   propagators that it wakes. When it empties the domain, this choice point has no better solution: go back to step 1.

The queue is correct after step 5 with no other work: the alternative and the bound are the only changes at this choice
point that are not propagated.

After a solution, `solve()` calls `backtrack` to continue: a solution is a choice point where all the variables are
bound, and the next solution is behind the next alternative.

## Optimization

After each solution, `_advance_after_optimum` writes the bound of the objective in `bb` (`BB_VARIABLE`, `BB_BOUND`,
`BB_VALUE`; `BB_VARIABLE` is `-1` with no optimization). The two modes then differ in what they do with the choice
points:

| mode | what it does |
|---|---|
| `OPTIM_RESET` | goes back to the root (`_reset_to_root`), and writes the bound there (`_tighten_objective_at_root`) |
| `OPTIM_PRUNE` | keeps the choice points, and calls `backtrack` |

**The objective bound is not backtrackable.** It is true for all the rest of the search, so it is in `bb` and not in the
state. `backtrack` applies it to each choice point that it resumes, and nothing changes the parked choice points before
that. The bound can only tighten a domain, so to apply it a second time does nothing. In `OPTIM_RESET`, the root already
has the bound, and `backtrack` finds nothing to change.

This is also why `backtrack` is a loop. To apply the bound to all the parked choice points at once, and to remove one
for each empty domain, is wrong: with a split in three, the empty ones are not always the deepest
(`test_optimize_prune_terminates_on_a_three_way_split`).

A restart also goes back to the root: see [Restarts](search.md#restarts).

## Growing

`utrail_log` and `choicepoints` are parameters of the compiled search, which cannot make a larger array. To give them
the size of the worst case would lose the memory that the trail saves. So the search loop tests before each node that
there is room for the node (`stop_status`). If there is not, it returns `SOLVER_UTRAIL_FULL` or
`SOLVER_CHOICEPOINTS_FULL`, `_next_solution` doubles the array, and the search continues. Nothing of the search is lost:
`state`, the marks and the indices still point to the same entries.

The room for a node (`utrail_headroom`) is one entry for each cell that can be on the trail, because the barrier records
a cell one time at a choice point, and some entries for the tightenings around the propagation, which are at another
mark. At the start, the undo trail has 16 times this room, and at least 65,536 entries. The stack has 4 rows for each
variable, and at least 8,192 (`allocate_search_arrays`, `stack_height`).
