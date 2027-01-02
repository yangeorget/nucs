# Propagators

This document describes the contract between a propagator and the engine: what a call gets and gives back, when the
engine calls again, and what a propagator can keep or say to make this cheaper. The `add-propagator` skill gives the
procedure to write one, and the user documentation is `docs/source/propagators.rst`.

In this document, the *engine* is the propagation loop: `bc_algorithm`, or `lcg_algorithm` for `LcgSolver`. The two
loops share their steps (`nucs/solvers/propagation_steps.py`), and `lcg_algorithm` also records the reason of each
change ([lcg.md](lcg.md#41-the-propagation-loop-lcg_algorithm)).

## A pure function on a copy

`compute_domains_*` gets the domains of its own variables, its parameters and its state block, and returns a
[status](data-layout.md#result-codes). The domains are a copy, in `domain_buffer`: the propagator narrows the copy, and
the engine compares it with the state. Three things follow:

- a propagator that finds a failure in the middle of its work cannot damage the domains of the search;
- the events of a change are computed in one place, for all the propagators;
- a propagator restores nothing on a backtrack: the engine owns all the data, also the state block.

## One call

The engine does these steps until the queue is empty or there is a failure:

1. **Pop** the first propagator of the lowest bucket that is not empty.
2. **Gather** its domains from `state` into `domain_buffer` (`gather_domains`).
3. **Trail** the trailed cells of its state block (`utrail_state_prefix`).
4. **Call** `compute_domains_*`.
5. **React to the status.** An inconsistency ends the propagation, and adds to the [weight](search.md#failure-weights)
   of the propagator. An entailment sets the flag of the propagator in `entailed`, and its new bounds are then written
   as for a consistency.
6. **Write back** each bound that changed, through `tighten_at` (`update_domains`), and put in the queue the propagators
   that the changes wake (`update_propagators`).

`update_propagators` reads the [trigger map](data-layout.md#the-arrays-of-the-problem). It does not schedule a
propagator that is entailed, that is already in the queue, that made the change itself when it is
[idempotent](#idempotence), or whose [guard](#guards) accepts the change.

### The queue

The propagation queue (`nucs/solvers/buckets.py`) has eight buckets, and each bucket is a FIFO list. The bucket of a
propagator is its priority: `compute_priority` makes it from the result of `get_complexity_*`, on a logarithmic scale,
when the problem is built. So the cheap propagators run before the costly ones, which then see all that the cheap ones
removed. A propagator is in the queue at most one time.

**The complexity is a rank, not the cost of a call.** An order is good when it avoids calls, and the cost alone does not
tell it: the exact measured costs give the same time as the declared ones
([experiments](experiments.md#the-rank-of-a-propagator-in-the-queue)). Two other properties have an effect. A propagator
that removes many values must run early, also when it is costly: each propagator that runs before it must run again
after it. A propagator with many variables must run late, also when it is cheap: each of the others wakes it, and one
late call sees all their changes. So four formulas are measured ranks:

| propagator | complexity | the work of a call |
|---|---|---|
| `relation` | `n` | goes with the number of tuples |
| `member`, `member_reif`, `member_imp` | 1 | goes with the number of values |
| `nvalue` | `n` | a sort, then one pass |
| `alldifferent` | `16 * n` | a sort, then some passes |

The last bucket is also for the *redundant* constraints: those that follow from other constraints of the problem, and
that only add pruning (`Problem.add_propagator(..., redundant=True)`). An example is the `alldifferent` on each side of
an `inverse`. On the models of the challenge, its Hall intervals remove something in 5.4% of its calls at most. Before
`inverse`, it would do again most of the work that `inverse` must do in all cases. In the last bucket, it runs only when
the other buckets are empty. The bucket is not reserved: the most expensive propagators are there too, and the order
between them is first in, first out. The fixpoint is the same, so the tree of
`BacktrackSolver` is the same when the heuristics do not use the failures. `LcgSolver` gets other explanations, so its
tree changes ([experiments](experiments.md#the-order-of-inverse-and-of-its-alldifferents)). The energetic rule of
`cumulative` is there too: `cumulative_energy` runs after `cumulative_general`, and can [skip calls](#hint-cells). From
30 tasks, the complexity of `cumulative_general` puts it in the last bucket too, so it can run second. This changes the
tree, not the answers.

## Idempotence

A propagator is *idempotent* when a second call, directly after the first one, changes nothing: one call reaches the
fixpoint of this propagator alone. Each algorithm says it when it is registered (`register_propagator(idempotent=...)`),
and the engine reads it as a bit, `PROP_FLAG_IDEMPOTENT`.

**What the engine does with it.** A propagator watches its own variables, so its own changes wake it. When it is
idempotent, this call is useless, and the engine does not make it: it gives the propagator to `update_propagators` as
`skip_prop_idx`. When it is not, `skip_prop_idx` is `-1`, and the changes of the propagator wake it as they wake the
others. It then runs again until a call changes nothing that it watches, and the cheaper propagators run between two of
its calls.

**The default, `True`, is the dangerous one.**

- An idempotent propagator that is registered with `False` makes some useless calls. The answers are correct.
- A propagator that is not idempotent, registered with `True`, stops before its fixpoint, and nothing tells it. Usually,
  the search only loses some filtering. But if this call binds the last variables, no event comes after it and nobody
  checks the constraint again: **the solver gives an assignment that violates it as a solution**.

**An entailment claim has the same trap.** A propagator that is not idempotent can bind the last variables itself. It made
its tests on the bounds that it read, so it cannot say that the new ones satisfy the constraint. And the engine never
calls an entailed propagator again. So `cumulative_general` and `diffn` count the bound variables before they filter.

So do not assume idempotence: test it. `assert_sound_against_brute_force` (`tests/propagators/propagator_test.py`) makes
the second call.

**When one pass is not sufficient.** Rules that work on pairs of variables, or that use the results of each other, can
leave work: a rule changes a variable that the pass already did. There are two correct answers:

| | `idempotent=False` | a loop to the fixpoint in the call |
|---|---|---|
| who runs the next pass | the engine | the propagator |
| before the next pass | the cheaper propagators run, and one of them can fail first | nothing |
| the cost of one more pass | a full call: the queue, the gather, the write-back | the pass only |
| the explanations of `LcgSolver` | nothing special | a bound can come from a bound that the same call changed, and the rule of one pass [does not explain it](lcg.md#52-linear-inequalities) |
| examples | `bin_packing_load`, `cumulative_energy`, `cumulative_general`, `diffn`, `disjunctive`, `if_then_else`, `inverse`, `mod_eq`, `regular` | `linear_eq_c`, `mul_eq`, `gcc`, `subcircuit` |

The loop is better when a pass is cheap: with it, `linear_eq_c` makes 28% to 49% fewer calls. A propagator that filters
each variable one time, from data that the call does not change, is idempotent with no loop.

### A subgraph in one pass

`connected` and `tree` (`nucs/propagators/subgraphs.py`) have a boolean for each node and for each edge of a fixed
graph. A node or an edge is *possible* when it can still be selected. A call does these steps one time:

1. The ends of a selected edge are selected, and an edge with an impossible end is removed. For a tree, an edge between
   two nodes that selected edges already connect is removed too, because it makes a cycle.
2. When no node is selected and only one is possible, this node is selected: the subgraph is not empty.
3. A walk from a selected node over the possible edges finds the nodes and the edges that are on all the paths between
   two selected nodes (the articulation points and the bridges of Tarjan). They are selected.
4. What the walk did not reach is removed.

**The steps make no work for each other**, so the propagator is idempotent with no loop:

- *A new selected edge makes no cycle.* When a possible edge joins two nodes that selected edges connect through a new
  edge b, this possible edge is a part of another path between the ends of b. So b was not on all the paths.
- *A new selected node makes no other node necessary.* The node v is new because it is on all the paths between two
  selected nodes a and b. Let w be a node that separates v from a selected node s. Without w, v still reaches a or b: if
  not, the paths from a and from b to v meet w before v, and they give a path from a to b that does not use v. So w
  separates s from a or from b, which were selected before the call, and step 3 has already selected w. The same is true
  for an edge in place of w.

**The result is bounds consistent.** After the call, each possible node and edge has a solution where it is selected:
all that is possible, or, for a tree, a spanning tree that contains the selected edges and this edge. Each node or edge
that is not selected has a solution without it: the selected nodes are all in one part of the graph without it.

A removed edge of step 1 cannot make a node necessary after the walk, because the walk comes after it. This order is
necessary.

### Copies of a variable

A propagator can have a variable more than once: in the magic sequence, `count_eq` has `x[i]` in its list and as its
count. It gets one domain for each copy and does not know that they are the same, so it can narrow the copies to
different bounds, even to bounds with no common value, and not fail.

`INFO_COPIES` marks such a propagator, and the engine uses another write-back (`update_domains_of_copies`, or
`update_domains_of_copies_with_reasons` in `lcg_algorithm`):

- it intersects each copy with the current bounds, and fails when the intersection is empty;
- it does not skip a bound variable, because a later copy must agree with it too;
- it schedules the propagator again when a copy is wider than the final bounds, **also when the propagator is
  idempotent**: it did not see the final bounds, so its fixpoint is not theirs.

When the intersection is empty, `LcgSolver` asks the propagator to explain a failure that the propagator did not see. An
explain function that finds no failure in the bounds must give all of them (`explain_naive`). An explanation with no
literal says that the model has no solution.

In the trigger map, the first copy gets the events of all the copies (`variable_trigger`), so the propagator is in each
slice at most one time.

## The state block

The third argument of `compute_domains_*`, `prop_state`, is a slice of `state` that belongs to this propagator: the
*state block*. `get_state_*` gives its size when the problem is built, as `(trailed_nb, hint_nb)`. The trailed cells are
first, then the hint cells:

```
state[offsets[p, OFFSETS_STATE] : offsets[p + 1, OFFSETS_STATE]]
[ trailed cells              | hint cells                            ]
  ^ OFFSETS_STATE              ^ OFFSETS_STATE_HINT
  [ data | validity cell ]     [ change report | data | guards ]
```

The offsets are indices in `state`, not indices from 0, so the engine needs no base. All the limits are in the two rows
of `offsets` that the engine reads for the call. A propagator that asks for no block costs nothing: its slice is empty,
and nothing goes on the undo trail.

### Hint cells

A backtrack does not restore the hint cells: they hold what the last call wrote, at any node. The rule is thus: **the
result of the filtering must be the same, whatever the last call left in the hint cells**. An old hint can cost time,
but it must not change an answer. There are three uses:

- **Working memory.** It replaces the arrays that each call would make. A call writes a cell before it reads it, or can
  tell that the value is old: `regular` puts the number of the call in its tables, and does not clear them.
- **Data that never changes.** `gcc` makes the sums of its capacities in its first call only: they depend on the
  parameters. `connected` and `tree` make the list of the edges of each node in the same way.
- **A start for the next call.** `alldifferent`, `gcc`, `nvalue` and `disjunctive` sort their variables from the
  permutation of the last call. An old permutation is still a permutation, so it is always correct, and it is almost
  sorted when the last call was at a near node.

**The exception: a propagator of a redundant constraint can skip calls.** `cumulative_energy` adds the energetic rule to
`cumulative_general`. On most models, this rule finds nothing, and on a few it is necessary
([measurements](experiments.md#an-energetic-rule-that-waits)). So the propagator counts, in two hint cells, its calls in
a row that change nothing. After 8 of them, it skips 1 call before it tries again, then 2, then 4, up to 1,024. A call
that changes something ends the wait. Its filtering thus depends on the calls before, also on calls at nodes that the
search left. This is correct for three reasons:

- `cumulative_general` is sufficient to refuse each wrong assignment, so the skipped work is only pruning. **Alone, a
  propagator that skips calls accepts wrong solutions.**
- It never claims entailment, and a skipped call reports that it changed nothing.
- An explain function reads the bounds of the call that it explains, not the counters.

The price is that the fixpoint is not unique: the tree can change with the order of the calls.

### Trailed cells

The trailed cells describe the current node, and a propagator updates them from one call to the next. A backtrack
restores them as it restores a bound. These propagators have some:

| propagator | trailed cells |
|---|---|
| `lexleq` | the two positions where the scan continues |
| `relation` | the number of the removed tuples ([Live sets](#live-sets)) |
| `count_eq`, `count_eq_c`, `count_geq_c`, `count_leq_c` | the size of the live set and a count, from 16 variables ([Live sets](#live-sets)) |
| `element_l_eq`, `element_l_eq_c` | the validity cell of the local guards ([Local guards](#local-guards)) |

The engine does two things for them:

- **It logs all the trailed cells before each call**, through the write barrier, so the propagator can write them
  directly. This is also why a propagator can fail in the middle of a change of its block: the undo restores the values
  of before the call. The cost is one read for each trailed cell at each call, so keep this part small.
- **It clears them at each return to the root** (`choicepoint_init`). A restart does not undo the trail: it drops it. A
  block that is not cleared then describes a node that no longer exists, and gives [wrong
  answers](experiments.md#skipping-the-bound-variables-of-linear_leq_c), not slow searches.

So **a block of zeros must mean "nothing is known"**: it is the block at the root. The size of the live set of
`count_eq` is stored plus 1 for this reason. The hint cells are not cleared: they are valid at each node, and the sort
permutations are useful after a restart. `TestPropagatorStateIsBacktracked` checks the clearing on a propagator that is
local to the test.

## Change reports

A call has three passes over the variables: the engine gathers them, the propagator filters, and the engine writes back.
The write-back can be the longest one, and most calls give it nothing to write
([measurements](experiments.md#a-report-of-the-calls-that-change-nothing)).

A propagator that is registered with `reports_changes=True` tells the engine when it changed nothing. The report is the
first hint cell. The engine sets it to 1 before the call. When the propagator writes 0 and returns `PROP_CONSISTENCY`,
the engine does not do the write-back.

- **The cell needs no trail**: it describes the call that just ended, not the node.
- **The 1 makes a missing answer safe.** A propagator that forgets to report gets the scan that it would have had. **A
  wrong 0 is a silent bug**: the engine drops a filtering, and cannot see it, because the check would be the scan that
  it avoids. So `assert_compute_domains` checks the report at each call of the test cases.
- **It is for the propagators with many variables.** With two variables, there are two steps to save, and the report
  costs as much.

These 27 propagators report: `linear_eq_c`, `linear_geq_c`, `linear_leq_c`, `linear_neq_c`, `sum_eq`, `sum_eq_c`,
`sum_geq_c`, `sum_leq_c`, `count_eq`, `count_eq_c`, `count_geq_c`, `count_leq_c`, `cumulative_energy`,
`cumulative_general`, `element_l_eq`, `element_l_eq_c`, `element_l_eq_alldifferent`, `element_l_eq_c_alldifferent`,
`alldifferent`, `alldifferent_values`, `gcc`, `inverse`, `lexleq`, `nvalue`, `regular`, `relation` and
`value_precede_chain`.

There are four ways to know the answer. Take the first one that applies:

1. **The path tells it.** In `count_geq_c` and `linear_neq_c`, each write is on a path that returns an entailment. So a
   call that returns `PROP_CONSISTENCY` wrote nothing.
2. **A local variable**, set at each write: the linear and sum propagators, whose filtering is one flat loop.
3. **A copy of the bounds that can change.** `element_l_eq_alldifferent` has many writes, but almost all of them are on
   `i` and `v`. To compare these two domains at the end costs less than to follow each write.
4. **0 at the start of the call, and 1 at each write**: `lexleq`, `inverse` and `gcc`, whose filtering is in several
   functions. A local variable would have to go through all their results.

**A call always has new domains.** The engine calls a propagator only when one of its variables changed. So "most calls
change nothing" does not mean that the same domains come back, and [a cache of the
results](experiments.md#a-cache-keyed-on-the-exact-domains) never has a hit. The engine also does not tell a propagator
*which* variables changed: [the record costs more than the
scan](experiments.md#giving-the-propagator-a-record-of-the-changes) that it saves.

## Live sets

A *live set* is the part of the data of a constraint that can still matter. Domains only narrow in a branch, so an
element that leaves the set does not come back, and each call reads only the live elements. The set is a permutation of
the elements, whose first cells are the live ones. To remove an element, the call swaps it with the last live one.

**Only the size is trailed.** The swaps stay inside the live part of the node, so a backtrack that restores the size
restores the set, in another order. The permutation is thus a hint.

- **`relation`**: the tuples that are inside the domains (*simple tabular reduction*, as in Gecode and Choco). It trails
  the number of the removed tuples.
- **`count_eq`, `count_eq_c`, `count_geq_c`, `count_leq_c`** (`counts.py`): the `x_i` that are *undetermined*: `a` is in
  the domain of `x_i`, and `x_i` is not fixed to `a`. An `x_i` leaves when it loses `a`, or when it is fixed to `a`. Two
  cells are trailed: the size, and the number of the `x_i` that are fixed to `a` (`count_min`). The number of those that
  can be `a` is the sum of the two, so it is not stored.

Two conditions decide if a live set pays:

- **An element must cost more than the indirection.** A tuple of `relation` saves a loop on its columns
  ([measurements](experiments.md#a-sparse-set-of-live-tuples-in-relation)). A term of a linear constraint saves one
  multiplication, and [does not pay](experiments.md#skipping-the-bound-variables-of-linear_leq_c). The two trailed cells
  have a fixed cost, so the `count` propagators have no live set under `LIVE_SET_MIN_ARITY = 16` variables
  ([measurements](experiments.md#a-live-set-of-variables-in-the-count-propagators)).
- **The set must become small.** The [pairs of `diffn`](experiments.md#a-live-set-of-pairs-in-diffn) do not.

## Guards

A change report makes a call cheaper. A *guard* removes the call. An event mask says which kind of change matters, but
not which value. For example, `x != y` with `x = 5` must be called when 5 becomes a bound of `y`, and no other bound of
`y` matters.

A guard is a pair of cells, `below` and `above`, for one variable of a propagator. It says: **while `x_min < below` and
`x_max > above`, a change of `x` needs no call**. `update_propagators` reads it, through its index in the [trigger
map](data-layout.md#the-arrays-of-the-problem), before it puts the propagator in the queue. A propagator that is
registered with `guarded=True` gets two cells for each variable at the end of its state block, and writes them with the
functions of `nucs/propagators/guards.py`.

**The rule.** The guards are hint cells: a guard can come from a node that the search left. So, in each node, no change
that the guards accept can make a call useful. This is easier than it looks: a guard says that the domain still has some
values, and a backtrack only makes the domain larger. Two forms are easy to prove:

- **The values that the guards keep are a proof.** For `b <=> x = y`, `x` and `y` keep a common value, and one of them
  keeps one more value. While this is true, the bounds do not decide the comparison. This is the form of `neq`, and of
  the ten reified and half-reified comparisons, where the guards remove the [calls that find the comparison still
  open](experiments.md#guards-on-the-reified-comparisons).
- **The guards say that a variable is not bound**, and the propagator filters only when one variable or none is unbound.
  This is the form of `linear_neq_c`. When only one variable is unbound, the last one that became bound broke its guard,
  so there was a call, and this call wrote the guard of the unbound one again. This form is not sufficient when a
  boolean tells if the disequality must hold: with a free `b`, two unbound variables with no common value fix `b`.

**A condition that a backtrack can make false is not a guard.** When `x <= y + c` must hold, it filters nothing while
`x_max <= y_max + c`, but `x_max` was larger before. So when `b` is true, `leq_c_reif` clears its guards, and each
change of a bound makes a call.

Three more rules:

- **A block of zeros accepts no change.** `below` is stored with its sign bit inverted (`GUARD_BIAS`), so a cell of 0 is
  the smallest int32. With a plain 0, a new block would say "no call while `x_min < 0 < x_max`".
- **A variable with copies has no guard**: one change is then a change of two domains of the propagator. The other
  variables of the propagator keep theirs.
- **The triggers have all the events that can matter.** `neq` watches each change of a bound, and the guards remove the
  useless calls. The same events with no guard give the same search with [many more
  calls](experiments.md#guards-on-neq-and-linear_neq_c).

### Local guards

In `l_i = v` (`element_l_eq` and `element_l_eq_c`), at most four variables of `l` matter while `i` is not bound,
whatever the size of `l`: the two ends of `i`, which must have a value in common with `v`, and one variable for each
bound of `v`. But *which* four depends on the domain of `i`. A guard of `l` that comes from another branch, where `i`
was in another range, can accept a change that now matters. So these guards are correct in the node of the call and
below it, and wrong after a backtrack over the call.

A propagator that is registered with `local_guards=True` has one more trailed cell, the *validity cell*, which tells if
its guards are correct:

- **The engine sets it to 0, and only then logs it on the undo trail.** The propagator sets it to 1 when it has written
  its guards. So a backtrack over the call always gives 0, and the engine then uses no guard until the next call.
- **`i` and `v` have no guard**, because the guards of `l` depend on them: each of their changes makes a call.
- **After the first call, a call writes eight guards at most**: those of the four variables that it watched, and those
  of the four that it watches now. The others accept each change since the first call.
- **The other propagators pay nothing.** The index of a local guard is negative in `triggers`, and the engine reads the
  validity cell only for a negative index.

`element_l_eq_alldifferent` and `element_l_eq_c_alldifferent` have no guards: a call costs no more than the guards
([measurements](experiments.md#local-guards-on-element_l_eq-and-element_l_eq_c)).

## Values inside the domains

A domain is an interval, so no propagator can remove a value that is inside one. `ALLDIFFERENT` finds the Hall
intervals: three variables in 1..3 take the three values, and the bounds of the others move. When three variables take
1, 4 and 9, it finds nothing, and no bound says it.

`ALLDIFFERENT_VALUES` has these values as variables: for each variable `x` and each value `v`, a 0/1 variable that is 1
iff `x = v`, its *entry*. Its domains are the variables, then the entries of the first one, those of the second one, and
so on. It is domain consistent on the entries, with the algorithm of Régin:

1. It makes each variable and its entries agree: a bound that has an entry at 0 moves, an entry outside the bounds gets
   0, and an entry at 1 fixes its variable.
2. It finds a matching: one value for each variable, all different. It starts from the matching of the last call, which
   is a hint ([hint cells](#hint-cells)), so usually a few variables only need a new value. With no matching, it fails.
3. It removes each value that is in no matching. In the graph where `i` points to `j` when `i` can take the value of
   `j`, the variable `i` can take the value of `j` when `j` reaches `i`, or when `j` reaches a variable that can take a
   value that is free. The reachability is a closure on rows of bits (Warshall), which replaces the strongly connected
   components: it has one short loop, and the explanation needs the same sets.

After step 3, step 1 runs again, and it can only move bounds to values that have a matching, so the propagator is
idempotent.

**The FlatZinc adapter adds it as a redundant constraint** (`nucs/fzn/value_filters.py`), to an `all_different` or an
`inverse` with the annotation `:: domain`. It waits in the [last bucket of the queue](#the-queue): a call costs much
more than one of `ALLDIFFERENT`, which finds most of the changes before it. Three rules make its removals useful:

- **An `element` whose index is one of the variables reads the entries:** if `i = v`, then `l[v] = y` (`EQ_IMP`). So a
  removed value of the index reaches `y`, and an `l[v]` that cannot be `y` removes the value `v`, also inside the domain
  of `i`.
- **The two arrays of an `inverse` share their entries:** `f[i] = j` and `invf[j] = i` are one variable. An array that
  is its own inverse has the same entry two times in one propagator ([copies](#copies-of-a-variable)).
- **With `BacktrackSolver`, a model with no such `element` gets nothing.** The entries then reach no other constraint.
  The trees do not change, and the nodes are 1.5 to 2 times slower. With `LcgSolver`, the learned clauses read the
  entries ([lcg.md](lcg.md#54-clauses-on-the-values-of-the-variables)), so the filter is useful without an `element`.

A filter with more than `MAX_ENTRY_NB` cells (40,000, for example 200 variables with 200 values) is not made: its
triggers take seconds to build, and no time limit stops them.

The annotation is necessary because the filter is often a loss. The author of a model writes it where the values inside
the domains matter, and no property of the models that was tried decides better
([measurements](experiments.md#a-domain-consistent-filter-on-the-values-of-an-all_different)).
