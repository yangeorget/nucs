# Experiments

This document records what was tried in NuCS to make it faster, and what it gave: the changes that landed, and those
that did not. **Read the table before you propose a change for speed.** Each rejected idea looks good on paper, and its
entry says why it does not pay in NuCS, so that nobody tries it a second time without a new reason.

An entry tells what somebody measured on a date. It does not describe the current code: for this, read `ARCHITECTURE.md`
and the technical documents that the [index](README.md) gives. The experiments of the plan of `LcgSolver` are in the
records of [its steps](proposals/lcg.md#70-implementation-steps).

**How to read the numbers.** `1.20×` is a gain of speed: over 1, the new code is faster. A ratio of times is under 1
when the new code is faster, and the text then says "of the time". [benchmarking.md](benchmarking.md) gives the
protocol, and the reason why a difference under 5% is no result.

## How to add an entry

1. Add the entry at the end of this document. Its second line is the date, with the ticket when there is one, then
   **Adopted** or **Rejected**, then the main number.
2. Give what was changed, the numbers with the models and the control, what lost, and the lesson when it is useful for
   another change. An experiment that failed is worth an entry, also when no code lands.
3. Add a row to the table of its subject. The last column names the other variants that lost: a reader looks for them
   too.

An entry does not change after that. When a later result makes it wrong, add a paragraph **Later** at its end, with the
date and a link to the new entry.

## The table

**The engine**

| experiment | date | result | what lost |
|---|---|---|---|
| [Inlining `update_domains` in the propagation loop](#inlining-update_domains-in-the-propagation-loop) | 2026-08-27 | adopted, 5.8% | |
| [Merging or shrinking the small arrays of the engine](#merging-or-shrinking-the-small-arrays-of-the-engine) | 2026-08-27 | rejected, zero or 4% slower | |
| [A trail in place of copies of the domains](#a-trail-in-place-of-copies-of-the-domains) | 2026-08-28 | adopted, 2 to 80 times less memory | |
| [A report of the calls that change nothing](#a-report-of-the-calls-that-change-nothing) | 2026-09-11 | adopted, 3.0× | a report from the propagators with two variables |
| [Giving the propagator a record of the changes](#giving-the-propagator-a-record-of-the-changes) | 2026-09-14 | rejected, 0.75× to 0.80× | |
| [The dispatch and the statistics of a propagator call](#the-dispatch-and-the-statistics-of-a-propagator-call) | 2026-09-15 | rejected, 2.5% and 1.4% | |
| [The propagation loop without reference counts](#the-propagation-loop-without-reference-counts) | 2026-09-15 | adopted, 1.23× to 1.36× | |
| [Guards on `neq` and `linear_neq_c`](#guards-on-neq-and-linear_neq_c) | 2026-12-25 | adopted, 0.849 to 0.887 of the time | more events with no guard |
| [Guards on the reified comparisons](#guards-on-the-reified-comparisons) | 2026-12-25 | adopted, up to 1.83× | |
| [Local guards on `element_l_eq` and `element_l_eq_c`](#local-guards-on-element_l_eq-and-element_l_eq_c) | 2026-12-25 | adopted, up to 1.43×, 1.51× with `-f` | guards on `element_l_eq_alldifferent`; the guards of all the variables at each call |
| [The full search without reference counts](#the-full-search-without-reference-counts) | 2026-12-26 | adopted, 1.15×, 1.11× with `-f` | the explain functions |
| [Unsigned indices in the engine](#unsigned-indices-in-the-engine) | 2026-12-26 | adopted, 1.11×, 1.05× with `-f` | |

**The state and the work of the propagators**

| experiment | date | result | what lost |
|---|---|---|---|
| [Scratch memory and warm sort permutations in the state block](#scratch-memory-and-warm-sort-permutations-in-the-state-block) | 2026-07 | adopted, 4% and 8% | `parameters` as the working memory |
| [Skipping the bound variables of `linear_leq_c`](#skipping-the-bound-variables-of-linear_leq_c) | 2026-09-11 | rejected, 0.85× to 1.06× | |
| [A cache keyed on the exact domains](#a-cache-keyed-on-the-exact-domains) | 2026-09-12 | rejected, 0 hits in 131 calls | |
| [Removing the bound tasks from `cumulative` and `disjunctive`](#removing-the-bound-tasks-from-cumulative-and-disjunctive) | 2026-09-12 | rejected, not correct | a cache of the profile |
| [A sparse set of live tuples in `relation`](#a-sparse-set-of-live-tuples-in-relation) | 2026-09-12 | adopted, up to 7.32× for a call | |
| [A theta-lambda tree for the edge finding of `disjunctive`](#a-theta-lambda-tree-for-the-edge-finding-of-disjunctive) | 2026-09-12 | rejected, but a later version was adopted | |
| [A live set of variables in the `count` propagators](#a-live-set-of-variables-in-the-count-propagators) | 2026-09-14 | adopted, 1.18× to 1.39× | a live set under an arity of 16 |
| [A live set of pairs in `diffn`](#a-live-set-of-pairs-in-diffn) | 2026-09-14 | rejected, the set stays large | |
| [Warm sort permutations in `nvalue`](#warm-sort-permutations-in-nvalue) | 2026-09-14 | adopted, 2.01× | |
| [`regular`: stamped tables, and no pruning pass](#regular-stamped-tables-and-no-pruning-pass) | 2026-09-15 | adopted, 1.16× | |
| [`bin_packing_load`: prefixes and suffixes of the subset sums](#bin_packing_load-prefixes-and-suffixes-of-the-subset-sums) | 2026-09-15 | adopted, 4.6× | a stamp in place of the clearing (38% slower) |
| [The body of `sum_eq`, the propagator with the most calls](#the-body-of-sum_eq-the-propagator-with-the-most-calls) | 2026-09-15 | rejected, less than 12% to win | |
| [`regular`: only the reached states of a layer](#regular-only-the-reached-states-of-a-layer) | 2026-12-25 | adopted, 2.52× | one table in place of two (no difference) |
| [A native `cumulative` with variable demands](#a-native-cumulative-with-variable-demands) | 2027-01-01 | adopted, 27 proofs in place of 16 with `-f` | the decomposition; the naive explanation |
| [An energetic rule that waits](#an-energetic-rule-that-waits) | 2027-01-02 | adopted, 34 complete runs in place of 26 with `--lcg` | timetabling only; the rule at each call |
| [The rank of a propagator in the queue](#the-rank-of-a-propagator-in-the-queue) | 2027-01-02 | adopted for `relation`, `member`, `nvalue` and `alldifferent`, 0.92 of the time on the models that have one of them | the exact measured costs; the arity; one FIFO queue; fewer buckets; new ranks for `if_then_else`, `gcc`, `element_l_eq`, `regular` and `diffn` |

**The search**

| experiment | date | result | what lost |
|---|---|---|---|
| [Last-conflict on the variable of the resumed choice point](#last-conflict-on-the-variable-of-the-resumed-choice-point) | 2026-09-28 | rejected, no gain | |
| [A table from each variable to its propagators](#a-table-from-each-variable-to-its-propagators) | 2026-09-29 | rejected, the trigger table has it | |
| [Live lists for the variable heuristics](#live-lists-for-the-variable-heuristics) | 2026-12-26 | adopted, up to 1.89× with `-f` | a heap ordered by activity |

**`LcgSolver`**

| experiment | date | result | what lost |
|---|---|---|---|
| [A blocking literal in the watches of the learned clauses](#a-blocking-literal-in-the-watches-of-the-learned-clauses) | 2026-12-11 | rejected, the walk is 5% to 8% slower | |
| [Deleting all the learned clauses that the search did not use](#deleting-all-the-learned-clauses-that-the-search-did-not-use) | 2026-12-11 | rejected, 0.95× | |
| [The conflict analysis without reference counts](#the-conflict-analysis-without-reference-counts) | 2026-12-15 | adopted, 1.79× | |
| [The clauses of the model in the clause store](#the-clauses-of-the-model-in-the-clause-store) | 2026-12-29 | adopted, 12 runs won and 5 lost of 24 with `-f` | |
| [Clauses on the values of the variables of a table](#clauses-on-the-values-of-the-variables-of-a-table) | 2026-12-29 | adopted around a join, 18 runs won of 18 on `orthorio` | the clauses for all the small tables; one 0/1 variable for each row |
| [Clauses on the values around an `inverse` and on the circuits](#clauses-on-the-values-around-an-inverse-and-on-the-circuits) | 2026-12-31 | adopted, `black-hole` solved in 27 runs of 27 (before 7), circuits 10 runs won and 2 lost of 22 in 120 s, with `-f` | an `inverse` with no table; the elements on a circuit; an inverse variable for each node; the 0/1 variables of the model |

**The FlatZinc adapter**

| experiment | date | result | what lost |
|---|---|---|---|
| [`neq` and `leq_c` for a linear constraint on a difference](#neq-and-leq_c-for-a-linear-constraint-on-a-difference) | 2026-12-23 | rejected, 1% to 2% | |
| [Splitting a wide sum into partial sums](#splitting-a-wide-sum-into-partial-sums) | 2026-12-25 | adopted, up to 1.66× | the order of the model; later buckets of the queue; the objective outside |
| [Native `connected` and `tree`](#native-connected-and-tree) | 2026-12-29 | adopted, 22 runs won and 1 lost of 24 with `-f` | the propagator as the first one in the queue |
| [Only the possible rows of a table](#only-the-possible-rows-of-a-table) | 2026-12-31 | adopted, 0.73 of the time on `groupsplitter` | the columns of the constants; the rows with two values for one variable |
| [The order of `inverse` and of its `alldifferent`s](#the-order-of-inverse-and-of-its-alldifferents) | 2026-12-31 | adopted, 0.25 to 0.90 of the time on `p1f`, `elitserien` and `black-hole`, same trees | no `alldifferent`; one of the two; `inverse` first in the queue; an explain function for `inverse` |
| [Clauses on the values of a permutation](#clauses-on-the-values-of-a-permutation) | 2027-01-01 | adopted, `sudoku_fixed` solved in 0.7 to 2.6 s (before nothing in 20 s), other models neutral with `-f` | an `all_different` with more values than variables; no clauses for the pairs; no limit on their number |
| [A domain-consistent filter on the values of an `all_different`](#a-domain-consistent-filter-on-the-values-of-an-all_different) | 2027-01-01 | adopted with `:: domain`, `elitserien` proved in 92 runs of 120 in 20 s (before, one solution in 60 runs) | the filter with no annotation; no links to the elements; an explanation with the bounds first; an earlier bucket of the queue; no clauses for the 0/1 variables |
| [The same filter on a `circuit`](#the-same-filter-on-a-circuit) | 2027-01-01 | rejected: 0 runs won and 6 lost with `BacktrackSolver`, 0 and 13 with `--lcg`, 3 and 18 with `-f` | the filter with no links to the elements |

## The entries, by date

### Scratch memory and warm sort permutations in the state block

*2026-07, landed 2026-09-09.* **Adopted.** About 4% and about 8%.

At each call, `alldifferent` and `gcc` made an array with `np.empty` and sorted their variables from the identity
permutation. Two changes were measured:

- **Working memory that the solver owns**, in place of the one `np.empty` for each call: 3.5–4.5% end to end on queens
  11–13 `solve_all`, in each run. This agrees with a microbenchmark, which gives about 40 ns for one allocation of
  Numba.
- **Sort permutations that stay from one call to the next**, on top of it: about 7.5–8% end to end on queens 11–13,
  about 5.5% on langford(3,9), and 0% on all_interval(12), where `alldifferent` is not the hot propagator. For one call,
  a warm sort costs the same as a cold one when the sort keys follow the index of the variable. When they do not, the
  warm sort removes the O(n²) cost of the sort that starts from the identity: 2.4× at n=128, 14× at n=512, 49× at
  n=2048. This is the gain for a FlatZinc model with a large `alldifferent` in an arbitrary order.

**What lost: the array `parameters` as the working memory.** It needs no change of the signature. But the compiler does
not know then that the array is contiguous, and the result was 5% *slower*, although it allocated nothing. So the
argument has the type `int32[::1]`.

**Lesson.** The two changes were shelved in July for one reason: they break the signature of `compute_domains_*`, a
public extension point, for each external propagator and each test that calls one. They landed when the state block
(`prop_state`) made this break necessary. Collect the changes that need the same break, and pay for it one time.

### Inlining `update_domains` in the propagation loop

*2026-08-27.* **Adopted.** 5.8% on six models.

`update_domains` is called one time for each propagator call, and LLVM does not inline a function of this size. With
`inline="always"`, it optimizes the function together with its caller. The gain is larger where the propagators are
short:

| ais | bibd | magic_square | langford | quasigroup | queens |
|---|---|---|---|---|---|
| 7.6% | 6.9% | 6.0% | 4.0% | 3.9% | 1.3% |

On queens, one call of `alldifferent` costs about 690 ns, so the part of the engine is small.

### Merging or shrinking the small arrays of the engine

*2026-08-27.* **Rejected.** Zero, or 4% slower.

The engine reads several small arrays for each propagator (its algorithm, its priority, its offsets, its entailment
flag). To put them in one array of records looked like a gain of cache misses. It was about 4% *slower* in each of four
variants. Each other merge or change of type of the hot arrays (`triggers`, `offsets`, the domains) gave zero.

**Lesson.** These arrays are already in the L1 cache: the algorithms of the largest model that was tried take 462 bytes.
There is no cache miss to remove. Find a real cache miss first.

**Later.** *(2026-11-07)* The stack of the choice points got a fifth column, for the mark of the implication trail, so a
row has 20 bytes in place of an aligned 16. With 7 runs in alternate order, `BacktrackSolver` measured 1.2% (langford)
and 1.5% (tsp) slower, under the noise of 5%, and `LcgSolver` measured no change.

**Later.** *(2026-11-13, #213)* The algorithm, the priority and the flag of the copies are now the three columns of
`propagator_infos` (`uint8`). This was done for clarity, with a prediction of zero, and it measured zero.

### A trail in place of copies of the domains

*2026-08-28.* **Adopted.** 2 to 80 times less memory, for 5–15% of the throughput.

The solver kept a copy of all the domains for each choice point, in an array `(H, domain_nb, 2)` of `int32` that was
allocated before the solve: 64 KB for each variable, whatever the search did. A trail (an undo log) records only the
cells that change.

| | copies | trail |
|---|---|---|
| `bibd(10,15,6,4,2)` | 51.7 MB | 0.6 MB |
| `magic_sequence(200)` | 12.6 MB | 0.6 MB |
| a FlatZinc model with 10,000 variables | 655 MB | no ceiling |

The trail is slower on the small models: on `golomb(9)`, a node writes 27 of the 72 cells of the domains on the trail,
with 3 scattered cells for each push and then the undo, against one contiguous copy of 72 cells. The copy wins there,
and most models of NuCS are of this kind. The memory decided.

### Skipping the bound variables of `linear_leq_c`

*2026-09-11.* **Rejected.** 0.85× to 1.06×.

Choco, Gecode and OR-Tools remove the bound variables from the scan of a linear constraint. A version of `linear_leq_c`
that kept the variables not yet bound in its trailed state gave, for the full path of a call:

| n=32 | n=64 | n=128 | n=256 | n=512 | n=1024 |
|---|---|---|---|---|---|
| 0.85× | 0.90× | 0.94× | 0.96× | 1.01× | 1.06× |

The longest `linear_leq_c` in the models of the time had 20 terms.

**Lesson.** The work on one variable is one multiply-add on contiguous memory. An index through the list of the live
variables costs one more load for each variable that stays, and the reads are not sequential any more.
[`relation`](#a-sparse-set-of-live-tuples-in-relation) wins with the same idea, because a tuple that it skips is a loop
over the columns.

**What stayed: a bug fix.** With this version, `knapsack` returned 40 instead of 54. An `OPTIM_RESET` restart drops the
trail and does not undo it, so the state block still described a node that did not exist any more. A restart now clears
the trailed state.

**The second candidate, `no_sub_cycle`, filtered less** when each arc was added only one time to the chains: on 727 of
25,143 random calls. The [proposal](proposals/incremental-filtering.md) has the analysis of the three solvers.

### A report of the calls that change nothing

*2026-09-11.* **Adopted.** 3.0× on magic_sequence.

A propagator call has three passes over its variables: the engine gathers the domains, the propagator filters, and
`update_domains` writes back. Each pass was run two times to know its price: on magic_sequence(200), the write-back is
71% of the solve time, and the gather 10%. Most calls give the write-back nothing to find:

| propagator | model | calls that change no domain |
|---|---|---|
| `sum_leq_c` | schur_lemma | 96% |
| `count_eq` | magic_sequence | 93.7% |
| `sum_eq_c` | bibd | 85% |
| `alldifferent` | queens | 31.6% |

With a report from the propagator, the engine skips the write-back of these calls: 3.0× on magic_sequence (48 to 16 ms
at n=200), 1.40× on golfers, 1.24× on quasigroup (756 to 608 ms for `quasigroup(5, 12)`), with the same counters.

**What lost: a report from `abs_eq` and `leq_c`.** They reported for one day. A propagator with two variables has at
most two iterations to skip, and it pays for the report at each call.

**Later.** *(2026-11-03)* `count_eq_c`, the last one of its family, reports too. On `count_eq_shifts` (120 variables),
which calls it 2.8M times and where 83% of the calls change nothing, it is 1.087× faster (1,116 to 1,027 ms). The sports
example, which has it at arity 4 to 6, does not change.

### A cache keyed on the exact domains

*2026-09-12.* **Rejected.** 0 hits in 131 calls.

87–90% of the calls of `regular` change nothing. So it recorded its domains at the end of such a call, and compared them
at the start of the next one, to skip its `O(length * q * s)` passes. A hit costs `O(length)`: on the propagator alone,
this gave 4.4× at `length=16` and up to 47× at 1024. In the engine, the cache hit **0 times out of 131**. The same idea
on `cumulative` and `disjunctive`, whose body was `O(n^3)`, gave 18,000× in a microbenchmark, and would have been worth
exactly as much.

**Lesson.** The engine calls a propagator only when one of *its own* variables has changed. So the event that wakes it
is the event that makes the cache wrong. "Most calls change nothing" does not say "the same input comes again", and only
the second one makes a cache pay. A cache keyed on the *part* of the domains that a conclusion needs could work, but the
propagator must then know its own dependencies: this is a much larger design.

### Removing the bound tasks from `cumulative` and `disjunctive`

*2026-09-12.* **Rejected.** Not correct.

In a linear constraint, a bound variable adds a *scalar*, so it goes into a constant and leaves the computation. A bound
task adds a *rectangle in time*, and the other tasks need to know where it is, not what it totals: a bound task
constrains the others the most. Two tasks show it. The capacity is 1, A is bound at 0 with `p=2, h=1`, and B is free in
`[0,5]`. The earliest start of B goes from 0 to 2, and this comes only from A.

**What lost too: a cache of the profile.** `_filter_est` gets the limits of its segments from *all* the compulsory
parts, so one task that is not bound gives new segments to the full profile.

### A sparse set of live tuples in `relation`

*2026-09-12.* **Adopted.** Up to 7.32× for the propagator alone.

A tuple that is outside the domains stays outside them down a branch. So `relation` keeps the live tuples in a sparse
set, and scans only these: this is simple tabular reduction, as in the table propagators of Gecode and Choco. Measured
on the propagator, by the part of the table that is dead:

| table | about 50% | about 92% | 99% |
|---|---|---|---|
| 1024 tuples of 4 columns | 1.56× | 4.05× | 6.23× |
| 1024 tuples of 8 columns | 1.35× | 3.65× | 7.32× |
| 256 tuples of 4 columns | 1.48× | 2.39× | |
| 64 tuples of 4 columns | 1.34× | 1.56× | 2.23× (100%) |

The gain is for the long tables, which come from the `table` constraints of FlatZinc. `sports(8)` makes 568,602 calls on
a few tuples of 3 columns, and its time does not change.

**Lesson.** The same idea lost on [`linear_leq_c`](#skipping-the-bound-variables-of-linear_leq_c). Here, a tuple that is
skipped skips a loop over the columns, so the width of the table pays for the indirection.

### A theta-lambda tree for the edge finding of `disjunctive`

*2026-09-12.* **Rejected.** 0.05× to 1.62×. A later version was adopted.

The edge finding in `O(n log n)` replaced a cubic enumeration, `_filter_est`. It was correct (26,000 random instances,
with the same status and the same earliest starts), and slower almost everywhere:

| shape of the instance | n=16 | n=64 | n=256 | n=512 |
|---|---|---|---|---|
| one shared deadline, tight (the cubic case) | 0.21× | 0.27× | 0.92× | **1.62×** |
| tight windows, spread starts (the usual case) | 0.24× | 0.12× | 0.06× | **0.05×** |

The enumeration is cubic only when all the tasks have the same deadline. When the starts are spread, its test `lct[i] <=
bound` keeps `Θ` small for most bounds, so it is almost linear (4 µs for 512 tasks). The tree made seven arrays at each
call, and wrote six cells for each level of the path at each move.

**Lesson.** A contiguous scan that stops early is very hard to beat with a better asymptotic bound and a worse locality.

**Later.** *(2026-09-18, 764213bf)* **`disjunctive` uses Θ-trees and Θ-Λ-trees now.** A comparison with Gecode showed
that the real gap was a rule, not-last: with the rule of Gecode, `la05` at makespan 593 and `la01` at 666 went from no
solution in 60 s to the trees of Gecode (52 and 83 failures). All the rules then moved to the trees, with one allocation
for each call instead of seven, and with warm sort permutations in the state block. On the calls recorded from jobshop,
one call went from 2.08 to 1.48 µs with 10 tasks, from 8.5 to 3.7 with 20, and from 34.7 to 6.5 with 30. The two
measurements are not on the same instances, so they do not say what decided: the allocations, the warm sorts, or the
shape of the calls.

### A live set of variables in the `count` propagators

*2026-09-14.* **Adopted.** 1.30× to 1.39× on magic_sequence, 1.18× on `count_shifts`.

A variable `x_i` is undetermined while `a` is in its domain and it is not bound to `a`. It leaves this state one time in
a branch. So `count_eq` keeps the undetermined variables in a sparse set, and its three passes read only these: 1.35× on
magic_sequence(200), 1.30× on (400), 1.39× on (600), where 4% of the variables stay live.

**`count_leq_c`, `count_geq_c` and `count_eq_c` got the same set, but only from an arity of 16** (`LIVE_SET_MIN_ARITY`).
Measured on the propagator, against the plain scan:

| | n=16 | n=64 | n=256 | n=1024 |
|---|---|---|---|---|
| a tenth still live | 1.00–1.02× | 1.12–1.16× | 1.54–1.65× | 2.64–3.06× |
| a hundredth still live | 1.01–1.03× | 1.08–1.18× | 1.67× | 3.51–4.43× |

**This table cannot see the engine**, which saves the two trailed cells of the state block at each call. This cost is
constant, and the gain increases with n. In the solver, a `count_leq_c` of arity 3 made `employee_scheduling` 5–8%
slower. So below the limit there is no live set, and the plain scan is an inlined helper: as a call, it cost 4.3% on
`employee_scheduling`, and 1.5% inlined.

The change was shelved for some hours, because no example has a count of more than 21 variables. The FlatZinc benchmark
set decided. `count_shifts` has `count_leq_c` and `count_geq_c` on 120 variables, with 2.9M and 2.1M calls, of which 87%
and 96% change nothing: **1.18×** (2,112 to 1,748 ms), with `regular_shifts` as a flat control. All the counters are the
same on the seven FlatZinc models and the seven Python models.

**Lesson.** A microbenchmark of a propagator does not include what the engine does for it. When no model can decide,
make the model first.

### A live set of pairs in `diffn`

*2026-09-14.* **Rejected.** The set does not become small.

The pass of `diffn` is `O(n^2)` over the pairs. A pair is *definitely separated* when `x_i.max + dx_i <= x_j.min`, or
one of the four symmetric forms. This stays true down a branch, and the propagator then has nothing to do for the pair:
on 242,323 random pairs of this kind, it narrowed none. So the pairs could go into a live set, as the tuples of
`relation`.

But few pairs are dead: **38.5%** on `rect_09` and **29.7%** on `square_21` for a first solution, and fewer when the
search goes deeper: **26.7%** and **18.3%** for all the solutions, the last one over 9,863 nodes and 15,651 calls. With
82% of the pairs live, the scan is almost as long, and the four more comparisons for each live pair cost the rest. Also,
`square` is the only example with `diffn`, and it makes 447 calls in 14 ms.

**Lesson.** Predict a live set from the part that stays live, not from the work for each element. The work for a pair is
large (a dozen loads and a branch), which was the good sign for `relation`, and `diffn` lost all the same.

### Giving the propagator a record of the changes

*2026-09-14.* **Rejected.** 0.75× to 0.80×.

The engine tells a propagator that something changed, but not what. In this build, `update_domains` appended, for each
propagator that it woke, the position of the variable that changed. `count_eq` kept `count_min`, `count_max` and a
status for each variable, and updated them from this record (the *delta*) in place of a full scan. A delta was valid
only in the filtering that made it, so nothing was trailed. It was measured on magic_sequence, the best case that there
is: the widest propagators, and the most calls that change nothing. The counters were the same on magic_sequence
100/200/400, `employee_scheduling` and queens 9 `solve_all`.

| magic_sequence | 200 | 400 | 600 |
|---|---|---|---|
| with the delta | 0.80× | 0.78× | 0.75× |
| the engine appends, the propagator does not read | 0.76× | 0.74× | 0.71× |

The target was real: the count pass of `count_eq` is **34–38% of the solve**. But the append costs 31–40% of the solve,
and the shorter scan gives back only 5–6%. Two counts say why:

- **61.2% of the calls scan all the variables anyway.** A propagator is called only **1.63 times for each filtering**,
  and its first call has no delta.
- **A delta names a quarter of the variables**: 51 of 201 at n=200, 100 of 401 at n=400. So the scan is 4× shorter. The
  prediction was 2.4×, from 82 of 201, so the delta was better than predicted, and it lost all the same.

**Lesson.** The cost of the record and its size are the same quantity: a change is written one time for each propagator
that watches the variable, and makes each of these deltas longer by one. The calls for each filtering must pay for it,
and 1.63 calls cannot. So predict from the calls for each filtering, not from the size of the delta. The [report of the
calls that change nothing](#a-report-of-the-calls-that-change-nothing) gave 3.0× on the same model, and it works because
it makes these same calls cheap: the two ideas want the same gain, and the cheap one has it.

A model with no such propagator pays nothing that can be measured: queens 11 `solve_all` stayed in the drift of 1–4%. On
magic_sequence, each variable is watched by all the 202 propagators, so one change of a bound writes 202 entries.

### Warm sort permutations in `nvalue`

*2026-09-14.* **Adopted.** 2.01×.

`nvalue` needs its variables sorted by upper bound and by lower bound. It called `np.argsort` two times at each call:
two allocations, and two sorts from the start. It now keeps the two permutations in its state block, as `alldifferent`
and `gcc` do since [the state block](#scratch-memory-and-warm-sort-permutations-in-the-state-block). On `nvalue_assign`
(30 variables, 10 values, 806,212 nodes, 725,713 calls of `nvalue`), with `regular_shifts` as a flat control and the
same counters:

| | time | |
|---|---|---|
| before | 751 ms | |
| warm permutations, no allocation | 417 ms | **1.80×** |
| and the report of the calls that change nothing | **374 ms** | **2.01×** in total |

The same change added a test of entailment (`low == up`). It is correct, but it was true for 7 calls of 725,713.

**Lesson.** A mechanism does not land everywhere when it lands. The same change gave 3.5–4.5% and about 8% on
`alldifferent` and `gcc`, and the propagator with the most to win was not in the list. The coverage report
(`scripts/fzn_benchmark.py --coverage`) exists to show such a case.

### `regular`: stamped tables, and no pruning pass

*2026-09-15.* **Adopted.** 1.16×.

`regular` made its two tables of reachable states with `np.zeros` at each call. The coverage report showed 544,220 calls
of a propagator that nobody had looked at. Two changes:

- **The tables are in the state block, with a stamp.** Each call writes its own number in place of a 1, and a cell with
  another number is not reachable. So there is no allocation, and no `O(length * q)` pass to clear the tables. About
  1.09×.
- **The pruning pass is deleted.** A symbol `v` has a support at position `i` when a reached state reads it into a state
  that accepts, and the backward pass already looks at this pair. It now records the range of the symbols that have a
  support.

On `regular_shifts` (442,654 nodes), with `nvalue_assign` as a flat control and the same counters: **901 to 776 ms**.

**Lesson.** The prediction was about 2×, from each pass run two times in place: 7% of the time for the forward pass, 14%
for the backward pass, and **64%** for the pruning pass. To delete the pruning pass gave 8%. This method doubles the
calls too: when a pass calls a small function that is not inlined, the price is too high. The inlining of this function,
measured first at 3%, was the sign.

**Later.** *(2026-12-25)* [Only the reached states](#regular-only-the-reached-states-of-a-layer): the backward pass
needs no table.

### `bin_packing_load`: prefixes and suffixes of the subset sums

*2026-09-15.* **Adopted.** 4.6×.

For each candidate of a bin, the propagator asks if the *other* candidates can still fill the bin. It computed all the
subset sums again without this candidate, in `O(nc^2 * total)` for each bin: on `datasets/fzn/bin_packing_load`,
1,327,522 calls of `_reach` and **1.67 billion iterations**, 98.5 calls of `_reach` for each propagator call. Now one
pass from the right keeps the sums of each suffix, and a prefix grows from the left. Each question is then "does a sum
`a` of the prefix leave `[lo - a, hi - a]` reachable in the suffix", and the rule is `O(nc * total)`: **1,847 to 399
ms**, with `nvalue_assign` as a flat control and the same counters.

**What lost: a stamp in place of the clearing**, the change that had just won on `regular`. It removes 1.3M allocations
and 221M writes, and it was 38% *slower* (1,847 to 2,418 ms). Two controls give the cause. The same buffer with a
clearing took 1,843 ms, so the allocations cost nothing; and `int32` in place of `uint8` cost nothing. So the comparison
with the stamp cost the 38%: LLVM can vectorize a test of a 0/1 array against zero, but not `reach[s - w] == stamp`,
where the stamp changes in the loop. The clearing was only 13.2% of the work.

**Lesson.** To remove an allocation pays in proportion to the number of allocations for each unit of work. `nvalue` made
two for some hundred operations, and won 2×. This propagator made a hundred for 124,000 iterations, and won nothing. And
a mechanism that won next door can lose: a stamp is good where the clearing is most of the work.

### The body of `sum_eq`, the propagator with the most calls

*2026-09-15.* **Rejected.** Less than 12% to win.

`sum_eq` makes **31.5 million calls** on the Python benchmark set, more than each other propagator. 26.7 million of them
are in `golomb(11)`: **72% of its propagator calls**. But golomb has 45 constraints `d(0,i) + d(i,j) = d(0,j)`, of
**arity 3**, so each loop of the propagator makes two iterations. Each pass was run two times in place, with the same
number of nodes:

| pass | golomb(10) | golomb(11) |
|---|---|---|
| the sums of the bounds | 3.2% | 2.8% |
| the filtering of the variables | 8.3% | 5.9% |
| **the full body** | **11.5%** | **8.7%** |

So a `sum_eq` that costs nothing gives a tenth of the time. `golomb(11)` takes 4,530 ms for 37.3 million propagator
calls, **121 ns for each call**, and about 110 ns of them are around the propagator: the gather of three domains, the
indirect call, and the walk of `update_domains` over three variables and their triggers.

**Lesson.** A propagator this small is almost nothing in its own call. The next entries look at the 110 ns.

### The dispatch and the statistics of a propagator call

*2026-09-15.* **Rejected.** 2.5% and 1.4%.

Two parts of the 110 ns around a call looked separate and easy to remove. The stop rule was set first: under 10% for the
two together, the cost has no single owner, and a specialized engine is not worth it. The plan is in the
[proposal](proposals/engine-per-call-overhead.md).

**The dispatch.** The engine called a propagator through a Numba typed list of functions. LLVM cannot inline such a
call, and it must write the live values to memory. Real models use few algorithms: `golomb(11)` has 101 propagators of
**3 algorithms**, and `queens(12)` has 3 of **1**. So a chain of tests called these three directly, before the indirect
call:

| | direct calls | base | |
|---|---|---|---|
| golomb(10), all three algorithms in the chain | 158.8 ms | 163.3 ms | 1.029× |
| golomb(11), all three | 4,617 ms | 4,733 ms | 1.025× |
| magic_square(4), two of three | 203.6 ms | 206.9 ms | 1.017× |
| magic_sequence(400), **none**: the control | 218.8 ms | 220.1 ms | 1.006× |

The gain follows the number of algorithms in the chain, so it is real, but it is a quarter of what the plan needed. The
processor predicts well an indirect call with one of three targets, and these bodies are too small for inlining to give
much.

**The statistics.** A call makes four updates of an `int64` counter, 37M times on `golomb(11)`. This build also removed
the count of the calls that change nothing, so its gain is an upper bound:

| | no statistics | base | | calls/ms |
|---|---|---|---|---|
| golomb(10) | 161.8 ms | 164.0 ms | 1.014× | 8,073 |
| golomb(11) | 4,699 ms | 4,740 ms | 1.009× | 7,880 |
| magic_square(4) | 206.6 ms | 207.5 ms | 1.004× | 4,367 |
| magic_sequence(400) | 221.2 ms | 220.0 ms | 0.995× | 2,056 |

No model can be a control for this change. A prediction made before the run replaced it: the gain must follow the calls
for each millisecond. It does.

So the two parts are about one twenty-fifth of the 110 ns. The rest looked like the real work of a call: three scattered
reads of `state` and six writes in the buffer, five loads of `offsets`, one removal from the queue, three calls of
`tighten_at` with their write barrier, and a walk of the triggers (**4.8 entries on average on golomb, 3.0 on queens**).

**Lesson.** A constraint on three variables is not enough work to pay for a general propagation engine. For a model of
this kind, post fewer and wider constraints.

**Later, the same day.** The cost had one owner after all: the [reference
counts](#the-propagation-loop-without-reference-counts), about **30 ns of the 121 ns**. The stop rule used the source,
and the source does not show a cost that the compiler adds. Look at the machine code: `inspect_llvm` on a new
compilation (a function that comes from the cache has no IR).

### The propagation loop without reference counts

*2026-09-15.* **Adopted.** 1.23× to 1.36×.

Numba counts the references to each array. An `inline="always"` helper increments the count of each array that it takes,
and decrements it at its exit. In the propagation loop, these calls stayed in the machine code (`ldr x22,
[_NRT_incref@GOTPAGEOFF]`, `blr x22`), and each one forces the live values onto the stack. The IR of the loop had 48
calls of `NRT_incref` and 79 of `NRT_decref`: three of each for each bound that `utrail_set` writes, one for the typed
list and one C call `numba_list_size_address` for each propagator call, and more around the slices and the queue.
Without the runtime (`_nrt=False`), with the same counters:

| model | before | after | |
|---|---|---|---|
| golomb(10) | 167 ms | 127.5 ms | 1.31× |
| golomb(11) | 4,692 ms | 3,561 ms | 1.32× |
| magic_square(4) | 124 ms | 101 ms | 1.23× |
| all_interval(12) | 235 ms | 174.5 ms | 1.35× |
| magic_sequence(400) | 99 ms | 73 ms | 1.36× |
| queens(12) | 1,116 ms | 1,039 ms | 1.07× |

The typed list of functions had to go first, because an index of a typed list needs the runtime. The call through a
compiled address, which replaced it, gives 1.01–1.03× of the total.

**A trap: the cache.** `buckets_add` was compiled on its own. When a caller with reference counts compiled it first, it
brought 4 increfs and 6 decrefs back into the loop, and none when the cache was empty. Nothing fails then: the speed
depends on the history of the cache.

**What lost: the same option on the five hottest propagators**, only 1.02 to 1.03×.

**Later.** *(2026-12-26)* The propagators have more inlined helpers now, and the same option on almost all of them is
most of the gain of [the full search](#the-full-search-without-reference-counts): 1.16×, against 1.03× for the loop
alone. [The conflict analysis](#the-conflict-analysis-without-reference-counts) of `LcgSolver` has the option since
2026-12-15.

### Last-conflict on the variable of the resumed choice point

*2026-09-28.* **Rejected.** No gain.

Last-conflict tries the variable of the last failure first. The first version took the variable of the choice point that
the backtrack resumes. After `x` fails on all its values, this replaces `x` by an earlier variable `y`, and the search
never tests if `y` was the cause. It measured no gain at all.

The version that was adopted keeps the variable of the last *decision* that led to a failure. On an unsatisfiable core
behind 8 easy variables, the search makes 234 choices instead of 1,340.

### A table from each variable to its propagators

*2026-09-29.* **Rejected.** The trigger table already has it.

The dom/wdeg heuristic needs the propagators of a variable. The first version had a table for this. It had the same rows
as the trigger table, plus the propagators that never wake on the variable, for example a linear constraint with a
coefficient of 0 for it. Such a propagator cannot fail because of the variable, so it must not add to its weight: the
table was larger, and wrong.

**The arguments of a heuristic cost nothing.** For dom/wdeg, each variable heuristic gets six more arrays at each
decision (2026-09-25). The solve time of queens(11), golomb(9) and magic_sequence(200) did not change.

### A blocking literal in the watches of the learned clauses

*2026-12-11, step 23 of [LCG](proposals/lcg.md#70-implementation-steps).* **Rejected.** The walk is 5% to 8% slower.

In `LcgSolver`, the walk of the learned clauses was about one third of the time of atp-stage2, and 92% of its visits
found the clause true by its other watched literal (a *skip*). MiniSat keeps a copy of one literal of the clause in each
watch, and tests the copy before it reads the clause. In NuCS, the copy made each watch 12 bytes instead of 4. The test
through the copy cost more than the read of the clause, and the larger array cost everywhere.

### Deleting all the learned clauses that the search did not use

*2026-12-11, step 23 of [LCG](proposals/lcg.md#70-implementation-steps).* **Rejected.** 0.95× on the proof of
atp-stage2.

98% of the skips of the walk are of clauses that set no literal and did not fail since the last reduction. A reduction
that deleted all of them, except the new ones, made each conflict cheaper. But the proof of atp-stage2 needed 16% more
conflicts, to learn the deleted clauses again.

The reduction that was adopted deletes half of the clauses, those with no use first, and keeps the clauses with a small
LBD (*glue*) that the search used: 1.19× on atp-stage2 and 1.37× on tdtsp. The glue clauses with no use that it keeps
still take 43% of the skips.

### The conflict analysis without reference counts

*2026-12-15, #279.* **Adopted.** 1.79× on community-detection.

The inline helpers of the analysis of `LcgSolver` take arrays, and it calls them for each literal of each explanation.
On community-detection with `-f`, whose learned clauses have about 1,450 literals, the reference counts took 27% of the
samples, 86% of them in the analysis. Without them, `LcgSolver` makes 1.79 times more conflicts per second there, 1.32
on gbac and 1.09 on tdtsp.

**Lesson.** The gain is about two times the share of these calls in the profile, because each call also stops the
optimizations of LLVM around it.

### `neq` and `leq_c` for a linear constraint on a difference

*2026-12-23, #344.* **Rejected.** 1% to 2%.

MiniZinc writes `x != y` as `int_lin_ne([1, -1], [x, y], 0)`, and `x + d <= y` as `int_lin_le([1, -1], [x, y], -d)`. So
the adapter posts `linear_neq_c` and `linear_leq_c`, where `neq` and `leq_c` do less work. But the body of such a small
propagator is only about 10% of the cost of a call. With `BacktrackSolver`, four models of `datasets/fzn` took 0.979 to
0.992 of the solve time, and two models made almost only of differences took 0.981 and 0.977, for the same choices:
under the threshold of 5%. With `LcgSolver`, and an exact explanation for `neq`, the four models took 0.990 to 1.002.

### `regular`: only the reached states of a layer

*2026-12-25, #353.* **Adopted.** 2.52× on nonogram.

The two passes of `regular` looked at all the states 1 to Q of each layer. But a state that the forward pass did not
reach supports no symbol, so its answer in the backward pass was never used. The forward pass now keeps the smallest and
the largest state that it reached at each position, and the two passes look only at this range.

| `BacktrackSolver`, median of 6 runs | before | after | |
|---|---|---|---|
| `nonogram` (10 to 29 states, 556,334 calls) | 1,475 ms | 585 ms | **2.52×** |
| `regular_shifts` (6 states, 544,220 calls) | 566 ms | 461 ms | **1.23×** |
| `queens_12`, the control | 1,108 ms | 1,114 ms | |

With `LcgSolver`, `nonogram` goes from 372 to 178 ms (2.09×). All the counters are the same.

**One table in place of two** gave nothing that can be measured. The backward pass erases the forward marks of the
states that cannot accept, so the state block is about half as large. A version with two tables and the same ranges is
under the threshold of 5%.

**Lesson.** The prediction was "no difference" on `regular_shifts`, because its automaton is small. It was wrong: the
part of the states that is reached matters, not their number. The mean for a layer:

| | states | range | reached |
|---|---|---|---|
| `nonogram` | 20.6 | 6.2 | 5.8 |
| `regular_shifts` | 6.0 | 1.9 | 1.8 |

The range is almost as small as the set of the reached states. So a list of these states, which costs one write for each
state, has nothing more to give on these models.

### Splitting a wide sum into partial sums

*2026-12-25, #354.* **Adopted.** Up to 1.66× with `BacktrackSolver`, and better objectives with `-f`.

In the instances of the MiniZinc Challenge, most linear constraints of more than 100 terms are the definition of the
objective (`obj = sum(w_i * x_i)`, 137 to 5,708 terms), and some are clauses (up to 1,723 terms). At each change of one
`x_i`, the propagator reads all the terms. The FlatZinc adapter now splits such a sum of n terms into about sqrt(n)
partial sums, so a change makes the propagators read about 2 * sqrt(n) terms. For `LcgSolver`, one literal on a partial
sum also replaces the literals of its terms.

| `BacktrackSolver`, choices per second | before | after | |
|---|---|---|---|
| `spot5` | 176,994 | 294,674 | **1.66×** |
| `community-detection` | 42,521 | 67,268 | **1.58×** |
| `gbac` | 147,080 | 201,794 | **1.37×** |
| `nside` | 1,458 | 1,944 | **1.33×** |
| `jp-encoding` | 101,737 | 113,040 | **1.11×** |

The three instances of `sdn-chain`, which have the clauses, are at 1.04× to 1.11×. Eight instances with a wide sum that
takes a small part of the time, or with no wide sum, are at 0.99× to 1.04×. The search is the same: on the 7 instances
that find solutions, each objective comes after the same number of failures.

With `-f` (`LcgSolver`), each instance ran with 4 random orders of the propagators, because one run of a search that
learns is only one trajectory:

| `-f`, 15 s, median of 4 orders | before | after |
|---|---|---|
| `gbac` (minimize) | 9,494 | **2,467** |
| `spot5` (minimize) | 284,366 | **267,322** |
| `surface-based-tsp` (minimize) | 8,859 | **8,264** |
| `tc-graph-color_k5-05` (minimize) | 299, 1 proof | **273, 4 proofs** |
| `tc-graph-color_k10-31` (minimize) | 589, 2 proofs | **427, 4 proofs** |
| `collaborative-construction` | 1 of 4 solved | **2 of 4 solved** |
| `sdn-chain`, time of the proof | 14.5 s | **7.7 s** |
| `jp-encoding`, 2017 (minimize) | **49,207** | 59,413 |
| `jp-encoding`, `data300` (minimize) | **120,796** | 128,642 |

Seven others have no clear difference: `community-detection` (6 orders before, 30 s), `kitchen`, `nside` (2 orders, 30
s), `on-call-rostering`, `tc-graph-color_k9-39` and `_k10-34`, and `jp-encoding` `data100`.

**`jp-encoding` is worse, and the cause is not known.** It makes 45% fewer conflicts per second, with longer clauses.
Two explanations were tested, and they are false: the conflict analysis stops too early, at a partial sum (when it
cannot stop there, `jp-encoding` and `community-detection` are no better); and the search branches on the partial sums
(when they are decided last, the objectives are the same).

**What lost:**

- *The terms in the order of the model.* The gain of `BacktrackSolver` on `community-detection` is 1.07× instead of
  1.58×, and `LcgSolver` finds 259,574 instead of 336,326. Terms with the same coefficient must be in the same partial
  sum.
- *The partial sums in a later bucket of the queue, and the total in the last one.* It is better on `jp-encoding` and
  `community-detection` with `LcgSolver`, but worse on `on-call-rostering` (72.5 instead of 63.5), and 0.92× on
  `kitchen` with `BacktrackSolver`.
- *The objective outside the partial sums.* `spot5` loses its gain with `LcgSolver`.
- *A new partial sum at each change of the coefficient.* No clear difference.

**The free search of `BacktrackSolver` (`-f` without LCG) changes**, because dom/wdeg gives the weight of a failure to
the variables of the propagator that fails: a partial sum now, all the terms before. It is better on `gbac` and
`kitchen`, and worse on `spot5` (216,881 instead of 187,335 after 40 s) and on two instances of `jp-encoding`.

### Guards on `neq` and `linear_neq_c`

*2026-12-25, #359.* **Adopted.** 0.849 to 0.887 of the time on three models.

`neq` and `linear_neq_c` filter in two cases: a variable becomes bound, or the forbidden value of the last unbound
variable becomes a bound. They watched only the first case, and lost filtering: with `x = 5` and `x != y`, a new minimum
`y >= 5` woke nothing. An event mask cannot say the second case, because it depends on a value. A *guard* can: two cells
for each variable, and the engine makes no call while the bounds stay on their side of them.

**What lost: more events with no guard** (`EVENT_MASK_MIN_MAX`). It gives the same search, but `gcc_roster` makes 28.9M
calls of `linear_neq_c` instead of 13.3M, and `gcc-benchmark` (MiniZinc Challenge 2026) makes 24% fewer nodes per
second. With the guards, there are 13.0M calls, for 29% fewer choices.

The ratio of the solve times against the previous commit (6 runs, under 1 is faster, with `queens_12` at 1.000):

| `gcc_roster` | `count_shifts` | `count_eq_shifts` | `nvalue_assign` |
|---|---|---|---|
| 0.849 | 0.862 | 0.887 | 1.036 |

`nvalue_assign` makes 12% fewer choices, but 31% more calls of `linear_neq_c`. Three models with no disequality stay
between 0.997 and 1.005 with the same trees, so the test in the engine costs nothing that this protocol can see.
`LcgSolver` gains nothing (0.991 to 1.013): its learned clauses already gave it the missing filtering.

### Guards on the reified comparisons

*2026-12-25, #355.* **Adopted.** Up to 1.83×.

The ten reified and half-reified comparisons (`eq`, `neq`, `eq_c`, `neq_c`, `leq_c`) use guards too. Here the guards add
no filtering: they only remove the calls that find the comparison still open. On 61 challenge instances, 22% of all the
calls of `BacktrackSolver` were of this kind, and 20% on 15 instances with `LcgSolver`. `BacktrackSolver` has the same
domains at each node that does not fail. Choices per second on 13 instances (3 s, 2 runs of each commit in turn):

| `jp-encoding` | `rect-euler` | `sdn-chain` | `kitchen` | the 9 others |
|---|---|---|---|---|
| 1.83× | 1.35× | 1.34× | 1.13× | 1.00× to 1.09× |

On 8 instances with `-f`, `LcgSolver` makes 1.00× to 1.13× more. The models of `datasets/fzn` have few such calls, and
show no difference (0.996 to 1.009 of the time).

**What lost: the guards of `linear_neq_c` used as they are for `eq_reif`.** Their proof is weaker, and it is not
sufficient when a boolean says if the disequality must hold: with a free `b`, two unbound variables with disjoint
domains fix `b`. The brute-force check found the error.

### Local guards on `element_l_eq` and `element_l_eq_c`

*2026-12-25, #361.* **Adopted.** Up to 1.43×, and up to 1.51× with `-f`.

While the index `i` of `l_i = v` is not bound, only four variables of `l` matter, whatever its size. Which four depends
on the domain of `i`, so these guards are correct only below the node of the call. `BacktrackSolver` has the same
domains at each node that does not fail. Choices per second on MiniZinc Challenge instances (3 s, 2 runs of each commit
in turn):

| instance | `BacktrackSolver` | `LcgSolver`, `-f` |
|---|---|---|
| `surface-based-tsp` | 1.43× | 1.51× |
| `orthorio` | 1.35× | 1.26× |
| `tdtsp` | 1.17× | 1.17× |
| `collaborative-construction` | 1.16× | 1.12× |
| `sdn-chain` | 1.04× | 1.27× |
| `multiple-constant-multiplication` | 1.01× | 1.02× |

Three instances with few elements or none stay between 0.97× and 1.03×. The models of `datasets/fzn` call no element
propagator: four models and `queens_12` stay between 0.998 and 1.004 of the time (6 runs), with the same trees.

**What lost:**

- *Guards for all the variables of `l` at each call*, in place of the eight that change at most: 5% slower on `orthorio`
  and 7% on `surface-based-tsp`, whose lists have 76 and 95 variables.
- *No guard for a propagator that has a variable more than once.* Each `element` of `orthorio` has a constant or a
  variable more than once in its list. The model was then 0.87×: it paid to write the guards, and the engine did not use
  them.
- *A version number, with a trailed copy and an untrailed one*, to know if the guards are valid. One trailed cell needs
  no comparison, and no number that can become too large.
- *Guards on `element_l_eq_alldifferent`.* A prototype removed 20% to 37% of all the calls of the `quasigroup` example,
  and the time did not change (71 and 72 ms for `quasigroup(5, 11)`): the lists are short, and a call costs no more than
  the guards. They also need more of them, one for each variable between the ends of `i`, because a variable of `l` that
  becomes bound to `v` fixes `i`.

### Unsigned indices in the engine

*2026-12-26, #356.* **Adopted.** 1.11× with `BacktrackSolver`, 1.05× with `-f`.

For each access `a[i]` with a signed index, Numba adds the test `i + n if i < 0 else i`, and LLVM cannot remove it for
an index that comes from an `int32` array. In the optimized code of `bc_algorithm`, 33 of these tests stayed. With a
cast to `uint64` at the access, one stays. All the counters are the same. Choices per second on MiniZinc Challenge
instances (3 or 4 runs of 2 s for each side):

| instance | `BacktrackSolver` | `LcgSolver`, `-f` |
|---|---|---|
| `tdtsp` | 1.17× | |
| `orthorio` | 1.17× | 1.08× |
| `jp-encoding` | 1.16× | |
| `sdn-chain` | 1.16× | |
| `tc-graph-color` | 1.14× | 1.06× |
| `surface-based-tsp` | 1.11× | 1.12× |
| `rect-euler` | 1.11× | 1.03× |
| `spot5` | 1.08× | 1.04× |
| `community-detection` | 1.08× | 1.05× |
| `atp-stage2` | 1.08× | 1.00× |
| `kitchen` | 1.07× | 1.06× |
| `gbac` | 1.07× | 1.03× |
| `nside` | 1.05× | |
| geometric mean | 1.11× | 1.05× |

The gain comes from the engine, so it is large where the propagators are short. `scripts/ab_benchmark.py`, 6 runs, ratio
of the solve times: `queens_12` 0.900 (1,106 to 995 ms), `gcc_roster` 0.832 (4,424 to 3,682 ms), the control `nonogram`
1.024. These two gains come from `alldifferent` and `gcc`, which follow links in their state block and got an unsigned
view of it. Without the change to these two propagators, the small models gave under 5%, which is no result. On top of
the view, more casts gave nothing in `alldifferent`, but the casts in the partial sums of `gcc` gave 4% more on
`gcc_roster`.

**What is left.** In a Numba that is modified to make no index test at all, `atp-stage2` gives 6% more. The cause is not
known.

**A bug that this showed.** `gcc` needs its domains inside its values. Outside them, it gave wrong solutions before, and
with the unsigned views it stopped the process with a segmentation fault. The constraint now refuses such a domain.

### Live lists for the variable heuristics

*2026-12-26, #357.* **Adopted.** Up to 1.89× with `-f`.

A variable heuristic scanned all the decision variables of its search at each choice, and deep in the search most of
them are bound. With `fzn-nucs -f`, `atp-stage2` scanned 1,407 variables for 110 unbound ones, `saeling` 10,378 for 517,
and the scan took 45 to 59% of the time on three instances. The search now gives the heuristic a shorter list when half
of the variables are bound. The heuristic makes the same choice, so the tree and all the counters are the same at the
same restart. The time of the same tree (median of 3 runs, in random order, on MiniZinc Challenge instances):

| instance | `LcgSolver`, `-f` | `BacktrackSolver` |
|---|---|---|
| `atp-stage2` | 1.89× (4.24 to 2.24 s) | 1.00× |
| `sdn-chain` | 1.38× (1.49 to 1.08 s) | 1.08× |
| `saeling` | 1.33× (3.42 to 2.56 s) | 1.01× |
| `jp-encoding` | 1.07× | 1.02× |
| `spot5` | 1.03× | 1.18× (1.06 to 0.90 s) |
| 7 others with `-f`, 5 others without | 0.99× to 1.01× | 0.99× to 1.03× |

`scripts/ab_benchmark.py` gives no result on four small models (0.98 to 1.03 of the time), whose lists are short.

**What lost: a heap ordered by activity**, which was the first plan. The rule for equal activities is "the smallest
domain", and the search needs it: without it, `nside` and `spot5` found no solution. A heap can keep this rule with a
walk over the elements equal to the maximum, but on `atp-stage2` all the 110 unbound variables have the same activity,
so this walk is as long as the scan of a live list. With the live lists, one scan is 14% of the time on `atp-stage2`,
15% on `sdn-chain` and 2 to 4% on three others. The live lists also serve all the heuristics and the two solvers, and
need nothing in the conflict analysis.

**What lost too: the limit of the next look in the row of the list.** After a backtrack above the node, the limit was
too low, and a search with many auxiliary variables kept its full list. No test on the answers or on the tree could see
it. The test is now on the exact property: more than half of the variables of a list are unbound, at each choice.

**Lesson.** Do not compare the choices per second in a fixed time for such a change. `saeling` gave 1.19× in this way,
because the faster solver goes further into the search, where each choice costs more. Time the same tree.

### The full search without reference counts

*2026-12-26, #357.* **Adopted.** 1.15× with `BacktrackSolver`, 1.11× with `-f`.

In September, `_nrt=False` on the five hottest propagators gave only 1.02 to 1.03×. Since then, the propagators got many
inlined helpers (the guards, the comparisons, the counts), and each one brought counts for its arrays: `neq_reif` had 46
calls, `alldifferent` 126, and the search loop of `LcgSolver` 1,330. Now the two search loops, the functions that they
call, and `compute_domains` of all the propagators except four have no reference counts. The four make arrays at each
call: `bin_packing_load`, `cumulative`, `cumulative_var` and `disjunctive`. The time of the same tree (all the counters
are the same at the same restart, median of 3 runs in random order, MiniZinc Challenge instances):

| instance | `BacktrackSolver` | `LcgSolver`, `-f` |
|---|---|---|
| `rect-euler` | 1.24× | 1.10× |
| `tdtsp` | 1.20× | |
| `atp-stage2` | 1.20× | 1.60× (2.29 to 1.43 s) |
| `jp-encoding` | 1.19× | 1.09× |
| `spot5` | 1.18× | 1.11× |
| `harmony` | 1.18× | 1.04× |
| `sdn-chain` | 1.18× | 1.15× |
| `saeling` | 1.16× | 1.08× |
| `surface-based-tsp` | 1.12× | 1.06× |
| `orthorio` | 1.11× | 1.06× |
| `community-detection` | 1.10× | |
| `kitchen` | 1.10× | 1.05× |
| `nside` | 1.05× | |
| `gcc-benchmark` | | 1.04× |
| `gbac` | | 1.03× |
| geometric mean | 1.15× (13) | 1.11× (12) |

`scripts/ab_benchmark.py`, 5 runs: `count_eq_shifts` 1,085 to 625 ms, `gcc_roster` 3,756 to 3,207 ms, `queens_12` 1,008
to 877 ms, `golomb_10` 115 to 107 ms, no result on `diffn_packing`; the control `nonogram` is at 0.978 of the time. The
gain on `-f` is mostly in the loop (1.12× of 1.17× on six instances), and the gain with `BacktrackSolver` is in the
propagators (1.03× for the loop alone, 1.16× with them). The start of a process takes at most 17 ms more.

**What lost: the same option on the explain functions.** Without the counts in the 25 that do not allocate, `-f` took
the same time on six instances (0.999).

**Nothing is left to win here.** A probe with no count at all (`NRTContext._call_incref_decref` replaced by a function
that does nothing) gives no more: 0.994 with `-f` on six instances, 1.004 with `BacktrackSolver` on three.

### The clauses of the model in the clause store

*2026-12-29, #380.* **Adopted.** With `-f`, 12 runs won, 7 equal and 5 lost.

The clauses of a FlatZinc model were propagators, a sum for each clause, also with `LcgSolver`. They now go into its
clause store with the learned clauses, and the reduction keeps them. The two versions ran on the 8 instances of the
medium list that have clauses, in a random order, 4 processes at a time, 15 s for each run. With `-f`, each instance ran
with 3 random orders of its constraints, because one other order alone changes the search:

| instance, `-f` | won, equal, lost | what changed |
|---|---|---|
| `sdn-chain` | 3, 0, 0 | time to the proof: 4.00 to 3.54 s, 4.86 to 0.08 s, 6.92 to 3.51 s |
| `saeling` | 2, 1, 0 | 1.23× to 1.36× more conflicts per second; objective 177 to 177, 182 to 181, 184 to 176 |
| `kitchen`, `rect-euler`, `surface-based-tsp` | 2, 0, 1 each | the objective, in the two directions |
| `atp-stage2` | 1, 0, 2 | the objective, in the two directions |
| `multiple-constant-multiplication`, `orthorio` | 0, 3, 0 each | nothing; 0.94× to 0.97× and 0.96× to 1.02× conflicts per second |

With `--lcg`, one order for each instance: 2 won (`saeling` 187 to 179, `kitchen` 285 to 286), 6 equal, none lost. The
conflicts per second go from 0.67× (`rect-euler`, which finds no solution in the two versions) to 1.25× (`saeling`).

`BacktrackSolver` has no clause store, and gets the same problem as before on 38 models. The start of the process takes
the same time (0.30 s, within 2 ms).

**How sure is it?** Only `sdn-chain` and `saeling` gain with each order. For the others, a different search explains the
differences as well as the change does.

**Why it is worth more than these numbers.** The clauses of a model are few here. An encoding that adds many clauses,
such as the 0/1 variables of a small table, needs the store: in a prototype, the same clauses as propagators made each
conflict 2 to 7 times more expensive.

**A trap of the measurement.** `NUMBA_CACHE_DIR` can be a relative path. A run in a temporary directory then has an empty
cache, and all its time goes into the compilation. Look at the number of conflicts before you read an objective.

### Clauses on the values of the variables of a table

*2026-12-29, #380.* **Adopted.** Only around a join: 18 runs won of 18 on `orthorio`, no effect elsewhere.

A table cannot remove a value inside an interval domain, and no learned clause can say it. The adapter can add 0/1
variables for the values and clauses for the tables ([the encoding](lcg.md#54-clauses-on-the-values-of-the-variables)).
The question was: for which tables? Three rules were measured with `LcgSolver`, on the instances of the MiniZinc
Challenge archive that have tables, 4 processes at a time, in a random order. The cells are the runs won, equal and lost
against no clauses:

| rule | runs, without `orthorio` | `--lcg` | `-f` |
|---|---|---|---|
| all the tables of at most 200 values and 2,000 rows | 18 instances, 1 order, 15 s | 1, 14, 3 | 2, 10, 6 |
| the tables with two columns after a join, or without one | 12 instances, 3 orders, 10 s | 9, 24, 3 | 12, 14, 10 |
| the same rule, 3 new orders | 12 instances, 3 orders, 10 s | 8, 25, 3 | 10, 14, 12 |
| **the tables around a join** | the same model as before | | |

- **All the tables.** A table with three columns or more needs one 0/1 variable for each row. On `spot5` 509, with 3,927
  such tables, the conflicts per second go from 9,400 to 900.
- **Two columns.** The encoding is 4 to 30 times smaller, and the first round looked good. The second round, on new
  orders of the constraints, did not confirm it: with `-f`, the two rounds together have 22 runs won and 22 lost. The
  gain with `--lcg` is small (for example 180096 to 180071 on a `spot5`). `black-hole` does 30 to 40% fewer conflicts
  per second.
- **Around a join.** Only the models with a join get clauses: `orthorio`, `is` and `code-generator`. 58 of 67 FlatZinc
  models are identical to those without the clauses.

`orthorio`, 15 s, with 3 random orders of the constraints. Each cell has the objective (min) of the 3 runs:

| instance | `--lcg` before | `--lcg` after | `-f` before | `-f` after |
|---|---|---|---|---|
| `challenge_01` | 48, 48, none | 43, 43, 43, proved in 4.1 to 4.5 s | 48, 45, 47 | 43, 43, 43, proved in 12.8 to 14.1 s |
| `challenge_03` | none | 50, 50, 50 | 57, 57, 57 | 52, 52, 51 |
| `challenge_04` | none | 58, 58, 58 | none | 59, 60, 58 |

In 120 s, `challenge_04` gives 56 with `--lcg` (none before) and 56 with `-f` (61 before). On 5 instances of `is` with 3
orders, and on 2 of `code-generator`, all the 34 runs are equal; `is` takes less than 0.3 s.

**Each part helps.** Without the clauses of the elements and of the permutation, `challenge_04` gives 61 in place of 58
with `--lcg`, and `challenge_01` is not proved in 15 s.

**What it is.** The join applies to one family of models in the archive, so this is a reformulation of `orthorio` more
than a repair of `LcgSolver`. The same clauses, written by hand in the model, also helped Chuffed.

**Lesson.** Judge a rule on other runs than those that chose it. The rule for two columns passed the criterion that was
fixed before the first round, and failed it on the second one.

### Native `connected` and `tree`

*2026-12-29, #381.* **Adopted.** With `-f`, 22 runs won, 1 equal and 1 lost of 24. With the search of the model, a
solution on 7 instances that had none.

The adapter used the decompositions of the standard library: a parent and a distance for each node, and reified
constraints. Chuffed has these two globals, and without them it also finds nothing on 7 of the 10 instances below. So
the propagators, not the learning, make the difference.

The instances are 5 of `hitori` (2025, `connected`, maximize) and 5 of `surface-based-tsp` (2026, `tree`, minimize), 60
s for each run, 4 processes at a time. "Proved" is the time to the proof:

| instance | before, `BacktrackSolver` and `--lcg` | before, `-f` | `BacktrackSolver` | `--lcg` | `-f` | Chuffed |
|---|---|---|---|---|---|---|
| `h11-1` | none, none | 230 | 232, proved in 0.3 s | 232, 0.4 s | 232, 0.4 s | 232, less than 0.1 s |
| `h14-1` | none, none | none | 554 | 559 | **568** | 558 |
| `h15-1` | none, none | none | 594, 1.4 s | 594, 1.1 s | 594, 1.1 s | 594, 0.4 s |
| `h20-2` | none, none | none | 1,528 | 1,546 | **1,573** | 1,539 |
| `berlin52` | none, none | 8,066 | 8,433 | 8,523 | 8,143 | 8,523 |
| `st70` | none, none | 770 | 777 | 800 | **764** | 800 |
| `ch130` | none, none | 7,869 | 9,031 | 9,031 | **7,737** | 9,040 |

The smallest three (`h5-1`, `burma14`, `ulysses16`) are proved in less than 0.5 s. Before, `BacktrackSolver` found
nothing on `h5-1` in 5 s. In 120 s, `berlin52` gives 8,433 with the search of the model and 8,046 with `-f`.

One order of the constraints is not a result with `-f`. With 4 random orders and 20 s for each run:

| instance | before | after |
|---|---|---|
| `h11-1` | 232, 195, 190, 221 | 232, 232, 232, 232 |
| `h14-1` | none | 567, 565, 566, 568 |
| `h20-2` | 1,096, none, none, none | 1,578, 1,567, 1,569, 1,565 |
| `berlin52` | 8,218, 8,417, 8,474, 8,253 | 7,944, 8,233, 8,483, 8,207 |
| `st70` | 804, 763, 797, 818 | 787, 757, 784, 790 |
| `ch130` | 8,617, 8,588, 8,146, 8,423 | 7,706, 7,798, 7,704, 7,666 |

The FlatZinc of `h20-2` goes from 8,561 variables and 11,404 constraints to 2,753 and 2,649, and that of `berlin52` from
2,914 and 4,143 to 496 and 477.

**The explanation counts for `connected`.** With the naive explanation, the proof of `h11-1` takes 420 conflicts in
place of 132, and that of `h15-1` 15,400 in place of 3,336. For `tree`, the difference is small on the two proofs that
are short enough: 1,190 in place of 1,144, and 502 in the two cases.

**The speed of a call.** Unsigned indices, the other end of an edge beside its number, and local variables in the inner
loop make a call 2.1 times faster (8.2 to 3.9 µs on a grid of 20 by 20). For the same tree, `BacktrackSolver` is then
1.21 to 1.38 times faster on 6 instances.

**What lost: the propagator as the first one in the queue.** A failure of the graph is then found early, but each call
sees less. The trees of `BacktrackSolver` are the same, and the time is 2.3 to 9.3 times longer. A cost of n and a cost
of n² put the propagator in the same place, after the others.

### Clauses on the values around an `inverse` and on the circuits

*2026-12-31, #392.* **Adopted.** With `-f`, `black-hole` is solved in 27 runs of 27 (before 7), and the models with a
circuit win 10 runs and lose 2 of 22 in 120 s.

Two losses of the round on the MiniZinc Challenge 2025 (#286) have the same cause: no learned clause can say that `x` is
not `v`. `black-hole` has tables with two columns on the variables of an `inverse`. `tsptw` has a `circuit`. The value
clauses ([the encoding](lcg.md#54-clauses-on-the-values-of-the-variables)) came only from a join before. The rules were
measured with `LcgSolver` on the instances of the MiniZinc Challenge archive, 5 processes at a time, with a random order
of the constraints for each run. The cells with three numbers are the runs won, equal and lost against no new clauses.

**The `inverse` with tables.** The 9 instances of `black-hole` with 3 orders, 20 s. The cells are the wall times in
seconds to the first solution:

| instance | `-f` before | `-f` after | `--lcg` before | `--lcg` after |
|---|---|---|---|---|
| 2011, first | none | 0.8, 1.3, 0.8 | none | 1.4, 1.2, 1.3 |
| 2011, second | none | 1.7, 0.7, 0.6 | none | none |
| 2013, first | none | 0.5, 0.5, 0.4 | none | none |
| 2013, second | 12.8, 5.0, none | 0.7, 0.5, 0.7 | none | 0.9, 0.9, 0.9 |
| 2025, layout 3 | none | 0.6, 0.6, 0.7 | none | none |
| 2025, layout 14 | none | 1.9, 1.6, 1.4 | none | none |
| 2025, layout 17 | 20.2, none, none | 1.6, 0.6, 1.0 | none | none |
| 2025, layout 25 | none, 17.9, 20.4 | 0.7, 0.6, 0.7 | none | 1.5, 1.6, 1.7 |
| 2025, layout 27 | 6.4, 2.0, none | 0.7, 0.8, 0.5 | none | 0.9, 0.8, 0.7 |

The clauses of the tables and those of the `inverse` are both necessary. With `--lcg` on the layouts 25 and 27, the
tables only give no solution in 40 s, the `inverse` only needs 45,000 to 49,000 conflicts, and the two together need
5,000 to 8,000. So the negative result on the tables of `black-hole`
([the entry](#clauses-on-the-values-of-the-variables-of-a-table)) stays correct: those clauses did not go through the
`inverse`.

**The circuits, with `-f`.** Four rounds, each one with new orders, and with new instances when the archive has some:

| family | 10 s | 10 s, second round | 10 s, third round | 120 s |
|---|---|---|---|---|
| `stochastic-vrp` | 6, 0, 0 | 4, 2, 0 | 3, 1, 0 | 1, 1, 0 |
| `vrplc` | 5, 1, 2 | 7, 1, 4 | 7, 1, 0 | 4, 0, 0 |
| `yumi-static` | 1, 5, 0 | 4, 2, 0 | 4, 2, 0 | 2, 1, 0 |
| `mario` | 6, 2, 0 | 1, 2, 1 | 2, 0, 0 | 1, 1, 0 |
| `tsptw` | 9, 6, 1 (20 s) | | 5, 0, 1 | 0, 2, 0 |
| `cvrp` | 1, 1, 2 | 2, 0, 2 | 2, 0, 0 | 1, 0, 1 |
| `vrp-submission` | 0, 2, 2 | 0, 4, 0 | 0, 2, 2 | 0, 1, 1 |
| `atp-stage2` | 0, 3, 1 | 1, 0, 3 | | 1, 2, 0 |
| `tpp`, `p1f`, `p1f-pjs`, `orthorio` | 0, 16, 0 | | | 0, 2, 0 |

- **The proofs are shorter.** `tsptw` `n20w160` is proved in 0.4 to 1.0 s on 4 orders, with 10,500 to 27,000 conflicts;
  before, 1,622,580 conflicts in 120 s gave no proof. The proofs of `stochastic-vrp` need about half of the conflicts.
- **The speed depends on the model.** On the 18 instances of the last round with no proof, the conflicts per second are
  0.5 to 1.5 times those of before, with a median of 1.06. The largest encoding, 192,150 clauses, takes 0.11 s to build.
- **`--lcg` does not change:** 4, 29, 1 in 10 s and 0, 20, 2 in 30 s.
- **The models with a join do not lose.** The circuit of `orthorio` has the variables of an `all_different` that a join
  already gives clauses to, so its clauses are the same as before. On 3 instances of `is`, the 12 runs are equal.
- **`atp-stage2` is the weak family.** On 12 more orders, the result is 3, 3, 6 in 10 s and 4, 2, 6 in 60 s. Its model
  already has a 0/1 variable for almost each value. One order is not a result there: in 60 s, the first solution comes
  after 0.4 to 42 s before the change and after 0.5 to 10 s with it, or not at all (1 run of 12, and 3 of 12).

**The new variables must be the last choice.** In the first version, the free search had them in the same search as the
other variables. The activities are equal before the first conflicts, and a tie goes to the smallest domain, so the
search started with thousands of decisions "`x` is not `v`". On 10 `subcircuit` of 200 nodes with no search annotation,
`-f` went from 13,450 nodes and 0.06 s to 396,348 nodes and 44 s. With a last search for the new variables, it has
13,450 nodes again, in 0.23 s. The gains stay:

- On 17 instances with 2 orders, and on `black-hole`, the two versions have the same objectives and proofs. The search
  annotations of these models decide everything, so no decision was on a new variable.
- On 12 instances without their annotations, 10 s, each version has the result 9, 1, 2 against no new clauses.

**What lost.** Each variant was measured with `-f` and 10 s for each run:

- **An `inverse` with no table:** 1, 19, 6 on 13 instances of `p1f`, `p1f-pjs`, `elitserien`, `tdtsp` and
  `travelling-thief`.
- **The clauses of the elements that a successor indexes:** 6, 14, 12 against the adopted rule, on 16 instances.
- **An inverse variable for each node,** which also says that a node is the successor of one node at most: 10, 13, 9
  against the adopted rule. The `alldifferent` does not remove such a value inside a domain, but the clauses that do
  give no better result.
- **The 0/1 variables of the model** (`int_ne_reif` on a constant) in place of new ones, on `atp-stage2`: 5 runs of 12
  with a solution, and 9 with new variables.

**Lesson.** A good result on one instance chooses a variant, it does not judge it. The inverse variable took 9,850
conflicts in place of 17,649 on the first run of `tsptw`, and it was no better on the 32 runs of the round. Also, a
round of hard instances does not show the cost on an easy one: the review of the code found the 10 `subcircuit`.

### Only the possible rows of a table

*2026-12-31, #393.* **Adopted.** 0.73 of the wall time on `groupsplitter`, and 1.4 to 1.7 times more failures in the
same time on `orthorio`, with `BacktrackSolver`.

`groupsplitter` gives one array of 256,035 rows to the tables of 15 users, each with the constant of its user. Three
changes of the FlatZinc adapter were measured:

- **`RELATION` gets only the rows that the initial domains permit,** and the holes of a domain count. A row on a hole
  stays possible for `RELATION`, which sees intervals.
- **A named array of a table is read once.**
- **The reader of the integer arrays tests the type of an element first,** in place of a call for each element. This is
  also for the other constraints with a large array, `element` and `regular`.

The time to build the problem, the best of 3 to 9 builds, in ms:

| model | constraints with an array | before | after |
|---|---|---|---|
| `groupsplitter` u15g1pref2 (2025) | 75 tables, 6,071,895 rows | 2,051 | 255 |
| `work-task-variation` (2025) | `element`, 1,501,620 cells | 207 | 81 |
| `proteindesign12` (2018) | 171 tables, 353,376 rows | 115 | 56 |
| `yumi-static` (2022) | 132 tables, 26,453 rows | 13 | 4 |
| `orthorio` (2026) | 200 tables, 12,400 rows | 22 | 21 |
| `spot5` (2022) | 8,276 tables, 183,945 rows | 62 | 71 |

**The solve of `groupsplitter`,** the search of the model, complete, two runs of each in alternating order:

| instance | version | parse and build | solve | wall time | memory | failures |
|---|---|---|---|---|---|---|
| u15g1pref2 (2025) | before | 5.7 s, 6.3 s | 11.1 s, 11.1 s | 17.2 s, 17.7 s | 1.2 GB | 4,494 |
| | after | 4.0 s, 4.4 s | 8.2 s, 8.3 s | 12.5 s, 12.9 s | 1.0 GB | 4,494 |
| first instance of 2017 | before | 1.3 s, 1.3 s | 0.32 s, 0.32 s | 1.8 s, 1.9 s | 0.3 GB | 659 |
| | after | 1.0 s, 1.0 s | 0.26 s, 0.26 s | 1.5 s, 1.5 s | 0.3 GB | 659 |

**The other models.** On 144 flattened models of the challenge, the problem is the same except for the impossible rows,
which are all gone. 38 models have fewer rows. On these, with a cap of 8 s:

- **`BacktrackSolver`:** the 10 complete searches have the same tree. Two instances of `orthorio`, whose variables have
  many holes, make 1.39 and 1.66 times more failures in the same time. The bounds alone give a part of it: with the
  holes, there are 1.12 to 1.24 times more failures than without them.
- **`--lcg`:** 15 models have a solution and no proof. The objective is the same on 14 of them, and better on one.
- **`-f`:** 30 runs of `yumi-static` with random orders of the constraints give 7 won, 19 equal, 4 lost, and 10 runs of
  `groupsplitter` 4, 5, 1. `yumi-static` has no holes, so its pruning is the same, but its trees are different: the
  number of parameters of `RELATION` gives its priority in the queue.

**What lost.**

- **Removing the columns of the constants:** 8.27 s against 8.38 s for the solve of `groupsplitter`.
- **Removing the rows with two different values for a variable that is there two times:** the tables of `is` go from 94
  to 21 rows, and no tree changes.
- **A mask of all the rows for each table,** with no test of the bounds of the columns before: 104 ms on `spot5`.

**The place of the arrays in memory.** `black-hole` loses 2% of its rows, all in the first table, and makes 8% to 11%
fewer failures for each second, with the same tree and the same calls. The compiled code is not the cause: the code of
the two versions gives the same speeds on the same rows. The length of the first table is. The failures for each second,
two runs, with copies of a possible row at the end of the first table:

| copies | 0 | 1 | 2 | 3 | 4 or more |
|---|---|---|---|---|---|
| the possible rows | 23,612, 23,542 | 27,067, 27,190 | 23,495, 23,544 | 27,146, 27,178 | 26,639 to 27,366 |
| all the rows | 27,166, 27,230 | 27,282, 27,347 | 23,686, 27,241 | 27,078, 27,148 | 27,088 to 27,301 |

So the model has two speeds, and the lengths of its arrays choose one. Which array is the cause was not found.

**Lesson.** A change that moves the data can change the time of a model by 13% with the same work. Before you explain
such a difference, change the length of an array by a few cells, and measure again, more than one time: in a first test,
one configuration was slow in its only run, and never again.

### The order of `inverse` and of its `alldifferent`s

*2026-12-31, #395.* **Adopted.** 0.25 to 0.90 of the time with `BacktrackSolver` on `p1f`, `elitserien` and
`black-hole`, and 0.50 on `quasigroup(5,12)`, with the same trees.

The FlatZinc adapter posts `INVERSE` and an `ALLDIFFERENT` on each of the two arrays, for the Hall pruning. The question
was if the two `ALLDIFFERENT` are useful. The 70 instances of the models of the challenge with an `inverse` that compile
answer it: `black-hole`, `p1f`, `p1f-pjs`, `elitserien`, `tdtsp` and `travelling-thief`.

**What only the `ALLDIFFERENT` find.** With `ALLDIFFERENT` last in the queue, each change that it makes is one that no
other propagator finds. 3 s for each instance, the search of the model:

| model | instances | calls of `ALLDIFFERENT` that change something |
|---|---|---|
| `black-hole`, `travelling-thief` | 20 | 0 |
| `tdtsp` | 15 | 0 to 0.1% |
| `elitserien` | 20 | 0.5% to 1.5% |
| `p1f`, `p1f-pjs` | 15 | 0 to 5.4% |

**They must stay.** On random permutations with windows and precedences, 5 instances of 12 variables need 1 failure with
the two `ALLDIFFERENT`, and 12,188 without them. On subtrees of `elitserien`, the failures are 1.19 to 1.34 times more
without them, and the time is the same (0.92 to 1.04).

**The cost was the order.** The complexity of `INVERSE` was quadratic, so it ran after the `ALLDIFFERENT`, which did
again the work that `INVERSE` does in all cases: a fixed value leaves the other domains. Three changes:

- the constraint of the `ALLDIFFERENT` is *redundant*, so it waits in the last bucket
  ([The queue](propagators.md#the-queue));
- the complexity of `INVERSE` is `2 * n`, with n the number of variables: a call is linear, with two pointers;
- an array that is its own inverse gets one `ALLDIFFERENT`, not two. This is the case of 20 of the 21 constraints of
  `elitserien`, and of all those of `p1f` and `p1f-pjs`. Alone, it gives 0.89 to 0.99.

The time of whole solves with `BacktrackSolver`, one or two runs, same failures before and after:

| model | failures | before | after |
|---|---|---|---|
| `p1f` 17 (2015) | 645,121 | 23.7 s | 6.1 s |
| `black-hole` layout 27 (2025) | 3,422,624 | 87.7 s | 69.0 s |
| `quasigroup(5,12)`, 8 runs | same | 486 ms | 240 ms |
| `tsp(gr17)`, `tsp(gr21)`, 8 runs | same | 622 ms, 848 ms | 0.92, 0.95 |
| `queens(12)`, the control, 8 runs | same | 801 ms | 1.00 |

On all the instances, 5 s for each run, the failures for each second are 1.14 to 1.28 times more on `elitserien`, 1.23
to 1.50 on `black-hole`, 1.09 to 4.21 on `p1f` and `p1f-pjs`, and 0.99 to 1.05 on `tdtsp` and `travelling-thief`.

**With `LcgSolver`,** 3 orders of the constraints. `--lcg`: the time is 0.45 on `p1f`, 0.82 on `tdtsp` (18 runs, 0.79 of
the failures), and 0.96 to 1.00 on the others. `-f`, 8 s: the objective of `tdtsp` is better in 13 runs of 18 and never
worse, the time on `p1f` 13 and 15 is 0.71, and `black-hole` does not change. On `p1f` 12 and `p1f-pjs` 12, 15 s and 10
orders, the result is better in 7 runs and worse in 3, for each.

**What lost.**

- **No `ALLDIFFERENT`:** the fastest on `black-hole` (0.67 on layout 27), but see above.
- **One of the two:** 1.06 to 1.13 times more failures for each second on `black-hole`. It has the same failures on the
  random instances only when the other constraints are on the array that keeps it.
- **`INVERSE` in another bucket.** The table gives the failures for each second of `BacktrackSolver`, then the time of
  `--lcg` on `tdtsp`, with the `ALLDIFFERENT` last. `2 * n` gives the bucket 3 on these models, and 4 on `black-hole`.
  The complexity `n` gives the bucket 2 on `tdtsp`, where `--lcg` then has 1.15 times more failures than before.

| bucket of `INVERSE` | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `elitserien`, `p1f`, `p1f-pjs` | 1.5 to 5.6 | 1.6 to 5.6 | 1.2 to 3.8 | 1.0 to 2.5 | 1.0 to 2.5 |
| `black-hole` | 1.2 to 1.3 | 1.3 to 1.4 | 1.3 to 1.4 | 1.3 to 1.4 | 1.5 to 1.6 |
| `tdtsp`, `--lcg`, time | 1.40 | 1.12 | 0.84 | 0.84 | |

- **An explain function for `INVERSE`:** it has the default one, the bounds of all its variables. Rules with 10 times
  fewer literals halve the failures of `p1f` with `--lcg`, but the time goes from 0.50 to 0.69. They change nothing on
  `tdtsp`, so they do not explain why an early `INVERSE` loses there.
- **Redundant `ALLDIFFERENT` in the dual model of the queens:** 1.10 to 1.25. There, `ALLDIFFERENT` is the cheapest way
  to find most of the failures.

**Lesson.** The models of the challenge alone say that the `ALLDIFFERENT` are useless. Random instances with narrow
domains show what a redundant constraint protects from. And before a constraint is removed for its cost, try it last.

### Clauses on the values of a permutation

*2027-01-01, #403.* **Adopted.** With `LcgSolver`, `sudoku_fixed` is solved in 0.7 to 2.6 s in 6 runs of 6 (before,
nothing in 20 s), and quasigroups with holes take 8 times less time or better with `-f`.

In the round on the MiniZinc Challenges of 2023 and 2024, `nucs_lcg` made 521,292 conflicts on `sudoku_fixed` (25 x 25)
with no solution in 120 s, and Chuffed 12,679 for the solution. The model has only `all_different` constraints, so its
variables had no value clauses ([the encoding](lcg.md#54-clauses-on-the-values-of-the-variables)). Two other causes were
refused first. The filtering: Gecode finds nothing in 40 s, also with domain consistency (528,245 failures). The
variable selection: with `input_order` in the place of `first_fail`, Chuffed solves the model and NuCS does not.

The rule gives clauses to an `all_different` with as many values as variables: one of the variables has each value, and
only one. Random orders of the constraints, 6 processes at a time.

**The models that gain,** 3 orders, 20 s. The cells are the time to the solution or to the proof, or the best objective:

| model | `--lcg` before | `--lcg` after | `-f` before | `-f` after |
|---|---|---|---|---|
| `sudoku_fixed` (2023) | none | 1.6, 1.4, 1.5 s | none | 0.7, 2.5, 2.6 s |
| `multi-agent-graph-coverage` (2023, min) | 169, 169, 169 | 149 proved, 11.3, 11.2, 10.6 s | 198, 187, 192 | 149 proved, 16.2, 12.3, 16.7 s |
| `kidney-exchange` (2023, max) | 1273, 1273, 1273 | 1336, 1302, 1302 | 1294, 1235, 1361 | 1303, 1361, 1347 |
| quasigroup of 30 with holes, generated | none, none, 8.1 s | 0.5, 0.5, 0.5 s | 5.9, 6.5, 4.1 s | 0.5, 0.7, 0.5 s |
| quasigroup of 33 with holes, generated | none | 2.5, 17.4, 2.4 s | 14.0 s, none, 5.5 s | 1.7, 1.3, 0.6 s |

**The other models of the archive with an `all_different`,** as runs won, equal and lost:

| | `--lcg` | `-f` |
|---|---|---|
| permutations, 10 s, 1 to 3 orders | 3, 53, 6 | 20, 22, 20 |
| the 11 permutations with a mixed result, 60 s, 2 orders | 2, 14, 6 | 11, 4, 7 |
| `p1f-pjs`, 10 instances, 12 s, 5 orders | | 2, 46, 2 |

- **`java-routing` loses a little with `--lcg`:** on 3 instances of 4, the objective is 3% to 6% worse after 60 s (67 in
  place of 63 on `trip_7_4`), and the last one is equal. With `-f`, it is better in 7 runs of 8.
- **`team-assignment` 2018 (max) loses with `-f`:** the objective is worse in 4 runs of 5, for example 12,821 then 11,794
  after 60 s. With `--lcg`, it does not change. The instance of 2022 is better after 10 s, and equal after 60 s.
- **The fixed variables matter.** Without their values, `sudoku_fixed` has 1,491 new variables and 29,516 clauses. With
  them, 8,211 and 221,463.
- **The cost on an easy model is the build.** For an empty latin square of 38 x 38, which the search solves in less than
  0.1 s, the 2 million clauses take 1.6 s. For 20 x 20, 0.12 s.

**What lost.**

- **An `all_different` with more values than variables** (`liner-sf-repositioning`, `lot-sizing`, `seat-moving`,
  `depot-placement`): 1, 39, 3 with `--lcg` and 11, 18, 14 with `-f`.
- **No clauses for the pairs,** only "one of the variables has each value", as on the circuits: `sudoku_fixed` needs
  58,403 conflicts and 15 s, in place of 7,774 and 1.5 s.
- **No limit.** `cable-tree-wiring` has two permutations of 80 variables, which need 252,800 clauses each: the objective
  after 25 s goes from 15,472,508 to 17,008,992. The other permutations of the archive need 28,899 at most, so the
  limit of 30,000 is in a wide gap.

**What the results do not explain.** No property of the models was found that separates those that gain from the neutral
ones. An idea was refused: that the neutral models already have a 0/1 variable for each value. They have one for 0% to
2% of the values, except `graph-clear`.

### A domain-consistent filter on the values of an `all_different`

*2027-01-01, #404.* **Adopted.** The filter is for the constraints with the annotation `:: domain`. `elitserien` is
proved in 92 runs of 120 in 20 s (before, one solution in 60 runs of 15 s).

In the round on the MiniZinc Challenges of 2023 and 2024, no arm of NuCS found a solution of `elitserien` in 120 s. The
model is a tournament: `all_different` and `inverse` constraints with `:: domain`, and elements whose indices are their
variables. Domains that are intervals lose the values inside them ([the
mechanism](propagators.md#values-inside-the-domains)). The new propagator filters 0/1 variables of the values, and the
elements read them.

**`elitserien`,** the 20 instances of 2014, 2016, 2018 and 2023, 2 random orders of the constraints, 20 s, 5 processes:

| | `BacktrackSolver` | `--lcg` | `-f` |
|---|---|---|---|
| runs with a proof | 18 of 40 | 36 of 40 | 38 of 40 |
| time of the proofs | 12.4 to 19.8 s | 2.1 to 16.4 s | 1.4 to 14.8 s |
| runs with a solution | 40 of 40 | 40 of 40 | 40 of 40 |

**The other models of the archive with this annotation,** 10 s, 2 orders, as runs won, equal and lost against `main`.
They have no such `element`, so `BacktrackSolver` does not change:

| | `--lcg` | `-f` |
|---|---|---|
| `p1f` (2015) | 5, 5, 0 | 0, 6, 4 |
| `p1f-pjs` (2020, 2021) | 6, 14, 0 | 2, 18, 0 |
| `black-hole` (2013, 2025) | 0, 20, 0 | 0, 19, 1 |

With `--lcg`, `p1f` 17 is proved to have no solution in 2.0 s (before, nothing in 10 s). With `-f`, `p1f` 15 takes 5 s
in place of 2.3 s, and the first solutions of `p1f` 12 come later.

**What lost.**

- **The filter with no annotation,** on each `all_different` and `inverse` of 20 variables at most: on 37 models of the
  archive with no linked `element`, 0, 35, 2 with `BacktrackSolver` and with `--lcg`, and 9, 16, 12 with `-f`. On 10
  models with linked elements, 3 orders: 3, 27, 0 with `--lcg` and 12, 9, 9 with `-f`. The links with no filter give
  almost the same (1, 29, 0 and 13, 9, 8). Only `seat-moving` gains each time the result changes.
- **The filter with no links to the elements:** on `elitserien`, `BacktrackSolver` and `-f` find nothing again. `--lcg`
  keeps its gain.
- **`BacktrackSolver` with no linked `element`:** on `p1f`, the same trees (46,081 and 645,121 failures), and 1.5 to 2
  times slower nodes.
- **An explanation with the bounds of the variables first,** in place of the 0/1 variables. It is shorter, and it was
  predicted to be better. With `-f` on 10 instances of `elitserien`, 2 orders, 20 s: 1 proof in 20 runs in place of 20.
  With `--lcg`, no difference. A bound is a fact about many values, so a clause with a bound says less about the value
  that matters.
- **No clauses between a variable and its 0/1 variables:** the propagator links them too, so the clauses repeat its
  work. Without them, `-f` loses in 12 runs of 12 on 6 instances of `elitserien`, for example 11.8 s in place of 1.8 s.
- **An earlier bucket of the queue:** same trees with `BacktrackSolver`. The last bucket takes 0.85 to 0.93 of the time
  of the bucket of the linear complexity (0.74 to 0.84 with `--lcg`), and a bucket before it is 1.35 times slower.
- **One `EQ_C_REIF` for each 0/1 variable, in the place of the link inside the propagator:** same trees, and the solve
  takes 1.33 times longer.

**Not done.** Without the `ALLDIFFERENT` on the bounds, which the filter makes redundant, the trees of `BacktrackSolver`
are the same and the time is 0.89 to 0.92 (0.82 to 0.88 with `--lcg`). It needs a way to remove a constraint that is
already posted.

**A lesson on the explanations.** An array that is its own inverse has each 0/1 variable two times in the propagator.
When the two copies disagreed and the propagator had not failed, the first version of the explain function gave an
explanation with no literal. This says that the model has no solution, so `LcgSolver` stopped too early. In the variant
with no clauses, 5 runs of 52 had a wrong answer: 2 times `UNSATISFIABLE`, and 3 times an optimum that is not one. The
debug mode did not find it, because 119 variables are too many to enumerate. The comparison of the optima between the
arms found it, and a check of each learned clause against a known solution then left only the last conflict. The other
explain functions were examined for the same error, and none has it.

### The same filter on a `circuit`

*2027-01-01, #411.* **Rejected.** A `circuit` with the annotation `:: domain` got [the filter of an
`all_different`](#a-domain-consistent-filter-on-the-values-of-an-all_different) on its variables. On 110 runs for each
mode of `LcgSolver`, it won 0 and lost 13 with `--lcg`, and won 3 and lost 18 with `-f`. With `BacktrackSolver`, it won
0 runs of 30 and lost 6.

12 models of the MiniZinc Challenge archive have this annotation on a circuit: `is` (2015, 2020, 2025), `tsptw` (2025),
`yumi-static` (2022, 2023), `yumi-dynamic` (2021, 2024), and `p1f` (2009, 2015) and `p1f-pjs` (2020, 2021), whose
`union_circuit` gives it to its circuits. The prototype read each circuit as an `all_different`, after the removal of
the node itself from the values of its successor. With `BacktrackSolver`, it acted only when an `element` on variables
had its index in the circuit, as for an `all_different`. 600 random models had the same solutions with it.

**The runs won, equal and lost,** 10 s, 2 random orders of the constraints, 5 processes. Another job ran on the computer,
so a small difference of time has no meaning. Two complete runs are equal when their times differ by less than 20% or
0.2 s:

| | instances | `BacktrackSolver` | `--lcg` | `-f` |
|---|---|---|---|---|
| `is` | 15 | no such `element` | 0, 30, 0 | 0, 30, 0 |
| `p1f`, `p1f-pjs` | 25 | no such `element` | 0, 39, 11 | 0, 44, 6 |
| `tsptw` | 5 | 0, 10, 0 | 0, 10, 0 | 2, 5, 3 |
| `yumi-static` | 10 | 0, 14, 6 | 0, 18, 2 | 1, 10, 9 |

4 instances are in the archive two times, with the same FlatZinc. Without their second copy, the signs are the same.
For `p1f` 2009, the model got two corrections that MiniZinc 2.10.1 needs, and for `yumi-static` 2022 and `yumi-dynamic`
2021, the maximum of an empty set became 0. `yumi-dynamic` has 300,000 constraints or more, and makes 2 to 60 nodes per
second: on 3 instances in 20 s, no result was different.

**Why it loses: it finds almost nothing.**

- **With `BacktrackSolver`, the tree is almost the same.** To reach the same objective, `tsptw` needs 0.87, 0.91 and
  0.97 of the failures, and `yumi-static` 1.00 on each of its 9 instances with a solution. The solutions on the way are
  the same. But the nodes are slower: 0.31 of the nodes per second on `tsptw`, and 0.7 to 0.8 on `yumi-static`.
- **With `--lcg`, 58 of the 60 runs that are complete in the two cases have the same number of failures.** `LcgSolver`
  already has the clauses of a permutation for each circuit, so the filter adds only the Hall sets. `p1f` 12 and
  `p1f-pjs` 12 find a solution in 10 s without the filter, and none with it.
- **With `-f`, 48 of 57.** The others change in the two directions, as with another order of the constraints: `p1f-pjs`
  10 needs 1.4 to 2.7 times more failures.

**What lost too: the filter with no links to the elements,** on `tsptw` and `yumi-static`: 0, 30, 0 with `--lcg`, and 6,
13, 11 with `-f`.

**Gecode agrees.** Without the annotation on the circuits, it gives the same number of solutions and the same proofs on 8
instances in 20 s, and only the tree of `p1f-pjs` 10 is larger (9,373 failures in place of 6,039). On `elitserien`, where
the filter is for an `all_different`, Gecode finds nothing without the annotation.

**The lesson.** An annotation in a model is a request of its author, not a proof of a gain. Look first at what another
solver loses without it: that took two minutes, and it predicted this result.

### A native `cumulative` with variable demands

*2027-01-01, #400.* **Adopted.** On 46 instances, `-f` proves 27 in place of 16, and is better in 34 runs and worse in 3.

`cumulative` was native only with constant demands and a constant capacity. The other cases became one sum for each unit
of time, or for each task when the horizon is longer than 5,000. On 23 models of the archive, this is the case: the
demand is often 0..1 (the task runs on this machine or not), and sometimes the durations or the capacity are variables
too. `CUMULATIVE_GENERAL` has all of them as variables. It does timetabling only: an energetic rule in O(n³) is too slow
for the 100 to 200 tasks of some of these models.

**The risk** was `LcgSolver`. The sums have 0/1 variables such as "the task j runs at the time t", and the learned clauses
use them. The native form has only bounds, so its clauses can say less.

**The corpus,** the order of the constraints of the model, 10 s, 5 processes, against the decomposition:

| | won, equal, lost | runs with a proof | runs with a solution |
|---|---|---|---|
| `BacktrackSolver` | 20, 26, 0 | 11 (before 5) | 34 (before 30) |
| `--lcg` | 23, 22, 1 | 16 (before 10) | 38 (before 34) |
| `-f` | 34, 9, 3 | 27 (before 16) | 44 (before 42) |

**Three other random orders,** 12 instances of 10 families: 21, 13, 2 with `--lcg` and 24, 9, 3 with `-f`. The losses are
`ihtc-2024-marte`, by less than 1%, and one `code-generator` with `-f`, by 4% at most. `gfd-schedule` lost one proof with
`-f` in the order of the model (5.2 s before, none now), but on four random orders of four instances it has 9, 1, 6.

**What lost.**

- **The naive explanation,** with the same filtering. On `racp` with `--lcg`, 216,000 failures and no proof in 8 s, and
  2,000 failures and a proof in 0.6 s with the [pointwise explanation](lcg.md#53-the-other-propagators). The decomposition
  needs 4,900. So a part of the strength of the decomposition is in its short explanations, and the pointwise one gives
  it back.
- **The first version of the code,** which made its arrays at each call, woke up on each event, and did not report the
  calls that change nothing. Same trees, and 2 to 4 times slower on `mspsp`: with it, `BacktrackSolver` was slower
  than with the decomposition. The upper bounds of the demands and of the durations, and the lower bound of the
  capacity, cannot start a filtering, so they are not triggers.

**Not done.** An energetic rule for the tasks with a certain demand. `racp` and `rectangle-packing` have constant demands
and only the capacity is a variable: the rule of `CUMULATIVE` can help `BacktrackSolver` there.

**A lesson on the entailment.** The first version said "entailed" when all the variables were fixed at the end of a call.
When the call itself fixes the last ones, this is wrong: it read the earlier bounds. The brute-force test found it,
because it checks the claim.

**Later** (2027-01-02, #415). `CUMULATIVE_ENERGY` is this rule, see
[An energetic rule that waits](#an-energetic-rule-that-waits).

### An energetic rule that waits

*2027-01-02, #415.* **Adopted.** On 103 instances, better in 21 and worse in 0 with the search of the model, 31 and 0
with `--lcg`, 31 and 9 with `-f`.

`cumulative` had three propagators in FlatZinc. Two of them, for constant demands, did timetabling and then an energetic
rule in O(n³) at each call, and had the naive explanation. The third one, `CUMULATIVE_GENERAL`, does timetabling only.
Now `fzn-nucs` always posts `CUMULATIVE_GENERAL`, and the energetic rule is a second propagator, `CUMULATIVE_ENERGY`, in
the last bucket of the queue.

**How often the rule finds something after timetabling.** On 70 instances, it is useful in 12 to 55% of the calls for
packing (`perfect_square`, `filters`) and for some large schedules, and in less than 2% for about 50 others. But it
cannot go away: with timetabling only, `filters` goes from 46 failures to more than a million.

**What was done.**

- **A sweep.** For one start of the interval, the least energy is a piecewise linear function of its end. One sweep
  gives it for all the ends, so the rule costs O(n² log n), with the same deductions. The tasks are tried from the
  largest energy, and the loop stops at the first one that is too small to move. A call is 7 times faster with 50 tasks,
  and 35 times with 400.
- **A wait.** After 8 useless calls in a row, the propagator skips 1, 2, 4, up to 1,024 calls, until a call is useful
  ([Hint cells](propagators.md#hint-cells)).
- **An explanation** from one interval ([5.3](lcg.md#53-the-other-propagators)).
- **With `-f`, no energetic rule when a demand or the capacity is a variable.**

**The corpus,** 5 s, 5 processes, a205905d against a868a3c9. The first 103 instances also served to choose the design.
The last two rows are 36 instances of the same families that were flattened after the code was complete, in two random
orders. A run is complete with a proof, or with a solution of a satisfaction problem.

| | better, equal, worse | complete runs | runs with a solution |
|---|---|---|---|
| search of the model | 21, 82, 0 | 19 (before 16) | 82 (before 73) |
| `--lcg` | 31, 72, 0 | 34 (before 26) | 86 (before 79) |
| `-f` | 31, 63, 9 | 48 (before 40) | 95 (before 93) |
| `-f`, 33 of them with constant demands, three random orders | 45, 49, 5 | 35 (before 26) | 89 (before 82) |
| new instances, search of the model | 12, 60, 0 | 18 (before 18) | 52 (before 52) |
| new instances, `-f` | 24, 41, 7 | 15 (before 12) | 64 (before 57) |

With constant demands, the median number of failures per second is 4.3 times higher with the search of the model, and
2.0 times with `--lcg` and with `-f`. With `-f`, no instance of the corpus that ran in four orders loses in more than
two of them. The largest losses are on `vrplc11_5_20_s2`, with no more solution in one order, and on `accap`, by 21% at
most. The 7 losses on the new instances are under 3%.

**The speed protocol,** 6 runs: `diffn_packing` takes 35 ms in place of 160 ms (0.22), with 13% more choices. The
controls `queens_12` and `nvalue_assign` are at 1.00, with the same trees.

**What lost.**

- **Timetabling only.** Against the version before, it is better on 14 of 57 instances and worse on 7, all packing.
- **The sweep at each call, in the last bucket.** Failures per second: 1.9 times the version before, and 5.1 times with
  timetabling only. With the new explanation and `-f`, it is better than timetabling only on 9 instances and worse on
  17.
- **A wait of 64 calls at most.** Worse than timetabling only on 5 instances, against 2 for 1,024. These two are
  `largescheduling` with 800 tasks.
- **The energetic rule on variable demands with `-f`.** Against timetabling only, better in 9 runs and worse in 18.
  `racp` and `test-scheduling` lose in all the orders. The cause is not known. With the search of the model, the rule is
  better in 6 instances and worse in 0, so it stays there.

**A lesson.** A rule that is necessary on a few models and useless on the others does not need a choice for each model:
the propagator can measure its own use. This is possible only because another propagator checks the constraint.

### The rank of a propagator in the queue

*2027-01-02, #402.* **Adopted.** New ranks for four propagators: 0.92 of the time with `BacktrackSolver` on 113
instances of the problems that have one of them, with the same trees. Neutral with `LcgSolver`.

The bucket of a propagator comes from `get_complexity_*`. The formulas were theoretical, with no constant factor. The
question was if realistic ones are faster.

**The costs.** The cycle counter of the processor gave the time of 3.6 billion calls, on one instance of each of 186
problems of the challenge. A call with two or three variables costs 13 to 60 ns. Almost all the others grow slower than
their number of variables: 15·n^0.63 ns for `linear_eq_c`, 50·n^0.78 for `alldifferent`, 10.6·n^0.83 for
`cumulative_general`. The declared order was often wrong: with 31 variables, `nvalue` costs 152 ns and had the
complexity 961, and `gcc` with 8 variables costs 450 ns and had the complexity 16.

**The exact costs give nothing.** The order is data, so one process can compare many orders on the same number of
choices. The table gives the time against the declared formulas, on 87 models. The same order two times gives 0.998.

| order | time | 5% faster or slower | extremes |
|---|---|---|---|
| the measured cost of each propagator, one bucket for a factor of 4 | 1.010 | 21, 24 | 0.49, 3.64 |
| the same, one bucket for a factor of 2.5 | 0.990 | 24, 18 | 0.49, 1.82 |
| the number of variables | 0.994 | 15, 16 | 0.44, 1.72 |
| the buckets 0 to 2 together | 0.989 | 19, 13 | 0.44, 2.33 |
| one FIFO queue | 1.13 | 25, 41 | 0.49, 7.37 |
| the inverse order | 1.66 | | up to 17.9 |

The best of 13 orders for each model gives 0.87, so the order is important, but no simple rule finds it.

**Then one propagator at a time.** Each corrected formula was measured alone, on the models where it changes a bucket.
The formulas were chosen on 142 models at most, then measured one time on 124 new instances of the same problems:

| formula | before | after | new instances | 5% faster or slower |
|---|---|---|---|---|
| `relation` | number of parameters | `n` | 0.977 | 22, 7 |
| `member`, `member_reif`, `member_imp` | number of values | 1 | 0.983 | 15, 8 |
| `nvalue` | `n * n` | `n` | 1.000 | 8, 11 |
| `alldifferent` | `n log n` | `16 * n` | 0.961 | 25, 6 |
| the four together | | | 0.924 | 39, 6 |

The same order two times gives 1.002 on these instances, with 4 faster and 8 slower. 8 other instances are too short to
measure. 3 instances of `celar` are not counted for `member`, because one failure differs: `abs_eq` does not wake on the
minimum of the absolute value, so what it removes depends on the order. By problem, the four together give 0.913: 14
problems of 36 are 5% faster, and none is 5% slower. The best are `p1f` (0.61), `p1f-pjs` (0.67), `fast-food` and
`opt-cryptanalysis` (0.69), `celar` (0.74) and `costas-array` (0.82), and the worst is `spot5` (1.05). `nvalue` is in
few models: it gives 0.96 on the 12 that have it, and 0.853 on `nvalue_assign` with the speed protocol.

**Why.** The time of a call does not change, and the number of calls does. On `opt-cryptanalysis`, an early `relation`
makes 0.61 of its calls, and `linear_eq_c` 0.37. On `fast-food`, an early `member` makes 1.10 of its calls, and the
others 0.56 to 0.68. On `p1f-pjs`, a late `alldifferent` makes 0.55 of its calls. `relation` is one of the most costly
propagators and must run early, and `alldifferent` is cheaper and must run late: the cost alone cannot give this order.

**With `LcgSolver`,** the order changes the explanations, so the tree too. 5 s and 4 s for each run, random orders of
the constraints:

| | runs won, lost, equal | complete runs, time |
|---|---|---|
| `--lcg`, 82 models, 2 orders | 9, 6, 149 | 17 pairs, 0.91 |
| `-f`, 82 models, 2 orders | 20, 32, 112 | 31 pairs, 1.07 |
| `-f`, 64 of them, 4 new orders | 59, 49, 148 | 55 pairs, 1.07 |

The two samples of `-f` together are 79 won and 81 lost. The median of the 86 pairs is 1.005. Alone, no formula is
worse: 13 won and 8 lost for `relation`, 40 and 39 for `member`, 10 and 17 for `alldifferent`, 3 and 1 for `nvalue`.

**The speed protocol,** 8 runs: the Python examples `all_interval_12`, `golomb_10`, `golomb_11`, `quasigroup_5_12`,
`tsp_gr17` and `tsp_gr21` are at 0.996 to 1.004 with the same trees, as the control `queens_12` (0.999).

**What lost.**

- **A rank by cost for the other propagators.** It wins on some models and loses on others: `if_then_else` (0.50 on
  `tiny-cvrp`, 1.11 on `fox-geese-corn`), `gcc` (0.90 to 1.55), `element_l_eq` (0.49 to 1.41), `regular` and `diffn`.
- **`alldifferent` with a smaller factor:** 1.000 for `2.5 * n`, 0.983 for `5 * n`, 0.976 for `10 * n`, against 0.968
  for `20 * n`, on 142 models. Always in the bucket 5: 0.961, but 1.12 on one problem.
- **`relation` by the square root of its number of parameters:** 0.871, against 0.844 in the bucket 2 and 0.835 in the
  bucket 1, on 34 models.

**Lesson.** A complexity that is more exact is not a better one. Move one propagator at a time, and count the calls.
