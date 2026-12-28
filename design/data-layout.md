# The layout of the data

This document describes the arrays of NuCS: what each one holds, how to index it, and the codes that the parts of the
solver give to each other. [choicepoints.md](choicepoints.md) tells how the solver saves and restores the state,
[propagators.md](propagators.md) describes the state block of a propagator, and
[lcg.md](lcg.md#part-3--the-data-structures) the arrays that only `LcgSolver` has.

## Interval domains

A domain is one `(min, max)` pair of `int32`, and a variable is the index of its domain. There is no sparse set and no
bitmap, so a propagator cannot remove a value from the middle of a domain: it can only raise the min or lower the max.
This is *bound consistency*.

The pruning is weaker than with arc consistency, which can remove any value. In exchange, the domains are one flat array
with two cells for each variable, whatever the size of the domain:

- to read or write a bound is one access at a known index;
- a change of a domain is a change of one or two cells, so the undo trail records a cell and its old value, and nothing
  more;
- a fact about a domain is a fact about one bound, so `LcgSolver` needs only two kinds of literals.

| index | constant | meaning |
|---|---|---|
| 0 | `DOMAIN_MIN` | the lower bound |
| 1 | `DOMAIN_MAX` | the upper bound |

A variable is **bound** when its two bounds are equal.

## Flat arrays, and no object

The compiled code has no Python object. `Problem.init()` makes the arrays that describe the problem, the constructor of
the solver makes the arrays of the search, and the compiled functions get all of them as positional parameters. The
arrays stay the same during the search. Two of them, the undo trail and the stack of the choice points, can become full:
the search then stops, the solver doubles the array, and the search continues ([Growing](choicepoints.md#growing)).
`LcgSolver` has more arrays that grow.

The positional parameters are a settled choice: do not group them into named tuples or records.

**New data goes into an array that exists.** The list of the parameters of a consistency algorithm
(`SIGN_CONSISTENCY_ALG`) is a public interface: a user can register a consistency algorithm. A new array is a new
parameter, which breaks each of these algorithms. For this reason:

- the start of the hints of a propagator is a column of `offsets`;
- the guards are a second part of `triggers`;
- a property of an algorithm, for example idempotence, is one bit of its word in `algorithm_flags`;
- the counters of each algorithm are in the array of the statistics, after the global ones.

## The arrays of the problem

`P` is the number of propagators (`propagator_nb`). The data of the propagators is in the CSR style (*compressed sparse
row*, the layout of sparse matrices): one flat array holds the data of all the propagators, one after the other, and
`offsets` tells where the slice of each one starts.

| array | shape | indexed by | holds |
|---|---|---|---|
| `propagator_infos` | `(P, 3)` uint8 | propagator | `INFO_ALGORITHM`, its `ALG_*` id; `INFO_PRIORITY`, its bucket in the queue; `INFO_COPIES`, 1 when it has a variable more than once ([Copies](propagators.md#copies-of-a-variable)) |
| `offsets` | `(P + 1, 4)` uint32 | propagator | where its slices start: `OFFSETS_VARIABLE` and `OFFSETS_PARAM` in the two arrays below, `OFFSETS_STATE` and `OFFSETS_STATE_HINT` in `state` ([The state block](propagators.md#the-state-block)) |
| `propagator_variables` | `(Σ arity,)` uint32 | `offsets` | the variables of each propagator |
| `propagator_parameters` | `(Σ params,)` int32 | `offsets` | the parameters of each propagator |
| `triggers` | `(2 · E,)` int32, or `(3 · E,)` with local guards | `triggers_offsets` | the propagators to wake, see below; `E` is the number of entries |
| `triggers_offsets` | `(8 · domain_nb + 1,)` int32 | `variable · 8 + event mask` | where the entries of each pair start in `triggers` |
| `algorithm_flags` | `(number of algorithms,)` uint8 | algorithm | the `PROP_FLAG_*` bits: `IDEMPOTENT`, `REPORTS_CHANGES`, `GUARDED`, `LOCAL_GUARDS` |

A slice ends where the next one starts, and the last row of `offsets` holds the totals.

**The trigger map.** The propagators to wake for a change are the slice
`triggers[triggers_offsets[i]:triggers_offsets[i + 1]]`, with `i = variable · 8 + event mask`. A dense table of shape
`(domain_nb, 8, P)` would be almost empty. The array has two or three parts of `E` cells, and an entry has the same
place in each one:

1. the propagator;
2. the index in `state` of its [guard](propagators.md#guards) for this variable: 0 for none, negative for a local guard;
3. the index in `state` of the cell that tells if the local guard is valid. This part exists only when a propagator of
   the problem has local guards.

A propagator is in the slice of each event mask that has at least one of its events. So the slice of the mask of all the
events (`watchers`) has each propagator that watches the variable, one time, in increasing order.

## The arrays of the search

| array | shape | holds |
|---|---|---|
| `state`, and its views `domains` and `entailed` | `(2 · domain_nb + P + S + 1,)` int32 | all that a backtrack restores ([choicepoints.md](choicepoints.md#one-mechanism)); `S` is the size of all the state blocks |
| `utrail_log`, `utrail_top`, `utrail_indices` | | the undo trail ([choicepoints.md](choicepoints.md#data-structures)) |
| `choicepoints`, `choicepoint_top` | | the stack of the choice points ([choicepoints.md](choicepoints.md#data-structures)) |
| `triggered_propagators` | `(17 + 2 · P,)` int32 | the propagation queue ([propagators.md](propagators.md#the-queue)) |
| `domain_buffer` | `(largest arity, 2)` int32 | the domains that a propagator call reads and writes ([propagators.md](propagators.md#a-pure-function-on-a-copy)) |
| `propagator_weights` | `(P + 2,)` float64 | the failure weight of each propagator ([search.md](search.md#failure-weights)) |
| `variable_activity` | `(domain_nb + 2,)` float64 | the activity of each variable ([search.md](search.md#activities-and-saved-values)) |
| `saved_values` | `(domain_nb,)` int64 | the last value of each variable ([search.md](search.md#activities-and-saved-values)) |
| `search_control` | `(8,)` int64 | the restarts, last-conflict and the live lists ([search.md](search.md#the-search-control)) |
| `decision_variables`, `live_lists` | | the lists that the variable heuristics read ([search.md](search.md#live-lists)) |
| `bb` | `(3,)` int32 | the objective bound: `BB_VARIABLE`, `BB_BOUND`, `BB_VALUE` ([choicepoints.md](choicepoints.md#optimization)) |
| `interruption` | `(2,)` bool | the cells that stop the search at its next node, one for each of the two writers: `interrupt()` and the timer of a timeout (`interrupter.py`) |
| `statistics` | `(11 + 2 · number of algorithms,)` int64 | the [counters](#statistics) |

Only `state` is backtrackable. The weights, the activities, the saved values and the objective bound are true for all
the rest of the search, so a backtrack must not touch them.

## Events

An event mask describes a change of a domain. There are `EVENT_MASK_NB = 8` masks, one for each combination of the three
bits.

| bit | value | constant | set when |
|---|---|---|---|
| 0 | 1 | `EVENT_MASK_MIN` | the min increased |
| 1 | 2 | `EVENT_MASK_MAX` | the max decreased |
| 2 | 4 | `EVENT_MASK_GROUND` | the variable became bound |

The bits have the numbers `DOMAIN_MIN`, `DOMAIN_MAX` and `DOMAIN_GROUND = 2`. This last constant is the number of a bit
only: a domain has no third column.

## Result codes

Two sets of codes have the same values:

| value | a propagator (`compute_domains_*`) | a consistency algorithm (`bc_algorithm`) |
|---|---|---|
| 0 | `PROP_INCONSISTENCY`: there is no solution in these domains | `PROBLEM_INCONSISTENT`: the search backtracks |
| 1 | `PROP_CONSISTENCY`: the call did its filtering | `PROBLEM_UNBOUND`: the search branches |
| 2 | `PROP_ENTAILMENT`: each assignment that the domains permit satisfies the constraint | `PROBLEM_BOUND`: a solution |

An *entailed* propagator has nothing more to do. The engine sets its flag in `entailed`, and does not wake it again
until a backtrack clears the flag.

A search loop returns another code, `SOLVER_*` (`tree_search_solver.py`), which tells why it stopped: a solution, no
solution left, a full array, an interruption or a restart.

## Statistics

`nucs/statistics.py` owns the array of the statistics. It has `STATS_MAX = 11` global counters, then two counters for
each algorithm: its calls, and its calls that changed nothing.

| index | label | what it holds |
|---|---|---|
| 0 | `ALG_BC_NB` | the calls of the consistency algorithm |
| 1 | `PROPAGATOR_ENTAILMENT_NB` | the calls that found an entailment |
| 2 | `PROPAGATOR_FILTER_NB` | the propagator calls |
| 3 | `PROPAGATOR_FILTER_NO_CHANGE_NB` | the propagator calls that changed nothing |
| 4 | `PROPAGATOR_INCONSISTENCY_NB` | the failures that a propagator found |
| 5 | `SOLUTION_NB` | the solutions |
| 6 | `SOLVER_BACKTRACK_NB` | the backtracks |
| 7 | `SOLVER_CHOICE_DEPTH` | the largest depth of the stack of the choice points |
| 8 | `SOLVER_CHOICE_NB` | the decisions |
| 9 | `SOLVER_ELAPSED_TIME_MS` | the solve time: the cell is in ns, the label in ms |
| 10 | `SOLVER_RESTART_NB` | the restarts from the root |

`statistics_init` makes the array, and `statistics_as_dictionary` reads it with the `STATS_LBL_*` labels. The module
imports no other module of NuCS: it gets the number of the algorithms and their names as arguments. So compiled code can
import the index of a counter without the registry of the propagators. `LcgSolver` has its own counters in a second
array (`STATS_LCG_*`).

## Where a constant is

`nucs/constants.py` has only the constants that several layers share: those of a propagator (`PROP_*`, `EVENT_MASK_*`),
of a domain heuristic (`DECISION_*`) and of the solver (`DOMAIN_*`, `BB_*`), and the logging levels. A constant of one
module is in this module:

| constants | module |
|---|---|
| `OFFSETS_*`, `INFO_*`, `PROBLEM_*`, `BUCKET_*` | `nucs/problems/problem.py` |
| `ALG_*` | `nucs/propagators/propagators.py` |
| `CHOICEPOINT_*` | `nucs/solvers/choicepoints.py` |
| `SOLVER_*`, `SEARCH_CONTROL_*`, `STEP_TIGHTENING_NB` | `nucs/solvers/tree_search_solver.py` |
| `TIGHTENING_UTRAIL_ENTRY_NB` | `nucs/solvers/state.py` |
| `LIVE_LIST_*` | `nucs/solvers/live_lists.py` |
| `WEIGHTS_*` | `nucs/solvers/weights.py` |
| `OPTIM_*` | `nucs/solvers/solver.py` |
| `STATS_*` | `nucs/statistics.py` |

The `SIGN_*` signatures, the types of the [functions that the search calls by
address](compilation.md#functions-are-values), are with the registry of these functions: `SIGN_COMPUTE_DOMAINS`,
`SIGN_GET_TRIGGERS` and `SIGN_EXPLAIN` in `nucs/propagators/propagators.py`, `SIGN_CONSISTENCY_ALG` in
`nucs/solvers/backtrack/consistency_algorithms.py`, `SIGN_VAR_HEURISTIC` and `SIGN_DOM_HEURISTIC` in
`nucs/heuristics/heuristics.py`.
