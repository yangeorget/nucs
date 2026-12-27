# Lazy clause generation in NuCS — design

> **Status:** proposed, 2026-10-05. The implementation started on 2026-11-03: Phase 0, steps 3 to 14, steps 17 to 19,
> step 21 and step 22 of 7.0 are done, and step 15 is done for the propagators that explain the most on the gate
> instances.
> Gate 1 failed on the node rate only; stage 2 starts because the long clauses are the cause (step 14). Gate 2 passes
> (step 16), and stage 3 starts. Gate 3 passes (step 20). Gate 4 passes against LCG before stage 4, and the memory
> stays bounded; against `BacktrackSolver` it is 2 / 0 / 2 (step 24). The cause of the two losses is the walk of the
> watch lists, and 4.8 gives the design that step 23 builds. Step 23 built it (3.2 and 2.8 times more choices per
> second on the two instances); the next item of step 23 is the search of 4.9.

This document is the design of lazy clause generation (LCG) for NuCS. It is written for a reader who knows
classical constraint programming (propagation, search, Gecode and Choco internals) but not LCG or SAT solving.
Part 1 explains the concepts, with a worked example and links to read. Parts 2 to 6 give the design. Part 7 gives
the implementation steps, the stages, the tests and the measurements that decide if each stage continues.

Only the literals of 3.2, the copy of `BacktrackSolver` of step 4 (`TreeSearchSolver`, `LcgSolver`, `run_search_loop` in
`lcg_solver.py`, `lcg_algorithm`), the implication trail of step 5 (3.3 and 3.4, in `implication_trail.py`) and the
decisions as literals of step 6 (4.2, in `decisions.py`) are implemented. The names of the other new arrays and
functions are proposals.

## Contents

- [Why LCG](#why-lcg)
- [Part 1 — The concepts](#part-1--the-concepts)
- [Part 2 — What NuCS has that LCG can use](#part-2--what-nucs-has-that-lcg-can-use)
- [Part 3 — The data structures](#part-3--the-data-structures)
- [Part 4 — The algorithms](#part-4--the-algorithms)
- [Part 5 — Explanations, propagator by propagator](#part-5--explanations-propagator-by-propagator)
- [Part 6 — Search with learning](#part-6--search-with-learning)
- [Part 7 — Stages, tests and measurements](#part-7--stages-tests-and-measurements)
- [Part 8 — Risks and open questions](#part-8--risks-and-open-questions)
- [Reading list](#reading-list)
- [Glossary](#glossary)

## Why LCG

The decision comes from measurements on the 16 medium instances of the MiniZinc Challenge 2026, with a limit of
120 s for each run (October 2026):

| comparison | wins / ties / losses |
|---|---|
| NuCS against Choco (pure CP) | 4 / 10 / 2 |
| NuCS against Gecode | 2 / 12 / 2 |
| NuCS against CP-SAT | 3 / 5 / 8 |
| Chuffed (search annotations, with learning) against NuCS | 8 / 4 / 4 |
| Chuffed `-f` (free search, with learning) against NuCS | 13 / 1 / 2 |
| Chuffed `-f` against CP-SAT | 7 / 5 / 4 |

NuCS is at parity with the pure CP solvers. The gap is to the learning solvers. In 7 problems (mcm, nonogram,
orthorio, rect-euler, saeling, sdn-chain, gcc-benchmark), no pure CP solver finds a solution in 120 s. Chuffed `-f`
finds a solution, or proves that none exists, in all 7. Chuffed is close to pure LCG: it has no LP relaxation and no
large neighbourhood search. Thus the gain comes from learning.

Two more facts from the same run set the direction of this design:

- **Chuffed is not faster per node than NuCS.** On kitchen, Chuffed `-f` explores about 44k nodes/s and NuCS about
  50k nodes/s. The gain comes from a much smaller search tree. Faster nodes in NuCS have never changed a result in
  the benchmarks; a smaller tree does.
- **Learning gives a part of the gain, and the search that uses the learning gives the rest.** Chuffed with the
  model's search annotations wins 8 problems against NuCS. Chuffed with its activity-based search (`-f`) wins 13.

The data is not in the repository. It is in `~/dev/mzn-challenge/2026/` on the author's machine, next to the
models and the instances: the results are `results_medium_*.csv` (the Chuffed arms are `results_medium_chuffed_i.csv`
and `results_medium_chuffed_fi.csv`), the statistics are `stats_medium_*.json`, and the harness is `rerun_arm.py`.
This document gives the other files by name only; they are all in that directory.

## Part 1 — The concepts

This part explains each idea once, first in general and then in NuCS terms. The [reading list](#reading-list) at the
end gives the papers and tutorials, with a suggested reading order. For a first pass, read the CDCL page on
Wikipedia ([cdcl-wiki]), then Stuckey's SAT 2013 slides from slide 46 ([stuckey-sat2013]), then the free CP 2007
version of the main LCG paper ([ohrimenko2007]).

### 1.1 From propagation to learning

A classical CP solver propagates, branches and backtracks. When it finds a failure, it undoes the last decision and
tries the other branch. It does not remember *why* the failure occurred. Thus it can find the same failure again
and again in other parts of the tree. This effect is called **thrashing**.

A SAT solver of the CDCL kind (conflict-driven clause learning) records the cause of each failure as a new
constraint, a **learned clause**. The new clause prevents the same failure in all the rest of the search. CDCL
was introduced by GRASP ([grasp]) and made fast by Chaff ([chaff]) and MiniSat ([minisat]).

**LCG puts CDCL inside a CP solver.** The propagators stay. Each time that a propagator changes a domain, the solver
can tell *which earlier domain changes caused this change*. This record is an **explanation**. With the explanations,
the solver can do conflict analysis as a SAT solver does, and learn clauses over domain changes. The word *lazy*
means that the solver does not translate the constraints into clauses before the search. It makes clauses only when
a propagation needs them ([ohrimenko2009], [feydy2009]).

### 1.2 Literals: facts about domains

A **literal** is a fact that is true or false at a node of the search. In SAT, a literal is a Boolean variable or
its negation. In LCG with integer variables, the literals are facts about the domains:

| literal | meaning | in NuCS terms |
|---|---|---|
| `[x >= v]` | the lower bound of `x` is at least `v` | `domains[x, DOMAIN_MIN] >= v` |
| `[x <= v]` | the upper bound of `x` is at most `v` | `domains[x, DOMAIN_MAX] <= v` |

These are **bound literals**. The negation of `[x >= v]` is `[x <= v - 1]`. A 0/1 variable `b` has the two
literals `[b >= 1]` (true) and `[b <= 0]` (false).

Other LCG solvers also use **equality literals** `[x = v]`, because their domains can have holes. NuCS domains are
intervals (see `ARCHITECTURE.md`,
[Interval domains only](../../ARCHITECTURE.md#interval-domains-only--bound-consistency-no-holes)). Thus NuCS needs only
bound literals. That is a real simplification, and Part 3 depends on it.

A literal is **true** when the current domains make it true. It is **false** when its negation is true. Otherwise
it is **unassigned**. For example, with `x` in `[2, 7]`: `[x >= 2]` is true, `[x <= 1]` is false, and `[x >= 5]` is
unassigned.

### 1.3 Clauses and nogoods

A **clause** is a disjunction of literals: at least one of them must be true. A **nogood** is a conjunction of
literals that must not all be true. They are the same constraint, written in two ways:

```
nogood:  not ([x >= 2] and [u >= 3])
clause:  [x <= 1] or [u <= 2]
```

This document writes the result of conflict analysis as a nogood, because that is closer to how CP people think
("these facts together cannot hold"). The clause store keeps the clause form, because propagation is easier in that
form.

### 1.4 Decision levels and the implication trail

Each decision opens a new **decision level**. The root is level 0, the first decision is level 1, and so on. In the
LCG mode of NuCS, the decision level is the depth of the choice-point stack (`choicepoint_top`), because each level
has one choice point (4.2). This is not true in `BacktrackSolver`: there, an `EQ` decision inside the domain parks
two alternatives and pushes two choice points (`branch` in `choicepoints.py`). The code uses only the name of the
choice point: a row of the implication trail holds its `CHOICEPOINT`, the value of `choicepoint_top` when the row is
written, and level `L` starts at the mark `CHOICEPOINT_ITRAIL_MARK` of choice point `L - 1` (3.3).

The **implication trail** is the list of all the literals that became true, in the order in which they became true.
Each entry records:

- the literal (for example `[x >= 3]`),
- its decision level,
- its **reason**: a decision, a propagator, or a learned clause.

NuCS already has a trail, but it is an *undo* trail (`utrail_*` in the code). It records the old value of a memory cell,
only the first time that the cell changes at a choice point. LCG needs every change, in order, with its reason. Part 3
adds a second trail for this: the *implication trail* (`itrail_*`).

### 1.5 Explanations

An **explanation** of a literal `l` is a set of literals, all true *before* `l`, which together force `l` through one
constraint. Example: the propagator of `x + y <= 10` sets `[x <= 6]` because `y >= 4`. The explanation is `[y >= 4]`.
It gives the clause `[y <= 3] or [x <= 6]`, which is true in all solutions.

An explanation must be **correct**: the literals of the explanation must force `l` through the constraint alone, in
every state where they hold. An explanation should also be **small**: a short explanation gives short learned
clauses, and short clauses prune more.

There is always a correct explanation, the **naive explanation**: the current bounds of *all* the variables of the
propagator. It is correct for any sound propagator, but it is long. Part 4.3 uses it as the fallback, so that LCG works
with every propagator from the start.

**Lazy explanation** means that the solver does not compute the explanation when the propagator changes the domain.
It only records which propagator made the change. It asks the propagator for the explanation later, during conflict
analysis, and only for the literals that the analysis needs ([feydy2009]). Most changes are never explained. That is
why lazy explanation is cheap.

### 1.6 Conflict analysis and the first UIP

A **conflict** occurs when a propagator finds a failure (a domain becomes empty, or the constraint cannot hold). The
propagator explains the failure with a nogood: a set of true literals that cannot all hold.

Conflict analysis transforms this nogood into a learned clause:

1. Start with the nogood of the failure.
2. While the nogood has more than one literal from the current decision level: take the literal of the current level
   that became true *last*, and replace it with its explanation.
3. Stop when exactly one literal of the current level is left. This literal is the **first unique implication point**
   (first UIP, or 1UIP).

The learned clause is the negation of the final nogood. It has exactly one literal from the current level. Thus,
after the solver goes back to an earlier level, the clause forces the negation of the UIP at once. Such a clause is
an **asserting clause**. The 1UIP rule comes from GRASP and Chaff; the CDCL chapter of the Handbook of
Satisfiability explains it in detail ([cdcl-handbook]).

Replacing a literal with its explanation is **resolution** in SAT terms. In CP terms, it is the question "why was
this fact true?", asked again and again, but only for the current level.

### 1.7 Backjumping

After the analysis, the solver does not undo only the last decision. It goes back to the **assertion level**: the
highest level among the other literals of the learned clause (level 0 if there is none). This is **backjumping**. It
skips the decisions that had no part in the conflict. At the assertion level, the learned clause forces the negation
of the UIP, and propagation continues.

A CDCL solver does not need the "other branch" of a decision. The learned clause *is* the other branch, in a
stronger form. Part 4.5 explains how this changes the choice points of NuCS.

### 1.8 Propagation of learned clauses

A learned clause is a constraint. When all its literals but one are false, the last literal must be true: this is
**unit propagation**. SAT solvers make unit propagation fast with **two watched literals** ([chaff]): each clause
watches two of its literals that are not false. The solver visits a clause only when one of its two watched
literals becomes false. Most clauses are never visited at most nodes.

### 1.9 Activity-based search and restarts

A CDCL solver usually chooses the next decision variable by **activity**. Each time that a variable takes part in a
conflict analysis, its activity increases. All activities slowly decrease (decay), so recent conflicts weigh more.
The solver branches on the most active variable. This is **VSIDS** ([chaff]). Newer variants are LRB ([lrb]) and CHB
([chb]). In CP terms, it is close to dom/wdeg, with two differences: the weight is on variables, not on
constraints, and it comes from the analysis, not only from the propagator that failed.

**Phase saving** chooses the value side: the solver tries the side that the variable had the last time that it was
assigned. **Restarts** go back to the root often, but keep the learned clauses and the activities. With learning,
restarts are cheap, because the learned clauses keep what the search found.

These three parts explain the difference between Chuffed and Chuffed `-f` in the table above.

### 1.10 Clause database reduction

The solver learns one clause at each conflict. After millions of conflicts, the clauses use much memory and slow the
propagation. Thus the solver deletes the clauses that do not seem useful. A good measure is the **LBD** (literal
block distance): the number of distinct decision levels in a clause. Clauses with a low LBD are kept ([glucose]).

### 1.11 A worked example

Variables: `w`, `v` in `{0, 1}`; `x`, `u` in `[0, 5]`; `y` in `[0, 9]`. Constraints:

| name | constraint | propagation used here |
|---|---|---|
| C5 | `w <= v` | `[w >= 1]` forces `[v >= 1]` |
| C6 | `v = 1 -> x >= 2` (half reified) | `[v >= 1]` forces `[x >= 2]` |
| C7 | `v = 1 -> u >= 3` (half reified) | `[v >= 1]` forces `[u >= 3]` |
| C8 | `x + u <= 4` | fails if `[x >= 2]` and `[u >= 3]` |
| C9 | some constraints on `y` | not part of the conflict |

The search makes two decisions:

```
level 1  decision  [y <= 4]          (C9 propagates; nothing below depends on it)
level 2  decision  [w >= 1]
         C5        [v >= 1]          reason: [w >= 1]
         C6        [x >= 2]          reason: [v >= 1]
         C7        [u >= 3]          reason: [v >= 1]
         C8        failure           nogood: [x >= 2] and [u >= 3]
```

Conflict analysis at level 2:

```
nogood                         level-2 literals          step
{[x >= 2], [u >= 3]}           [x >= 2], [u >= 3]        [u >= 3] is the last; replace it with its reason [v >= 1]
{[x >= 2], [v >= 1]}           [x >= 2], [v >= 1]        [x >= 2] is the last; replace it with its reason [v >= 1]
{[v >= 1]}                     [v >= 1]                  one literal of level 2 is left: the first UIP is [v >= 1]
```

The learned clause is `[v <= 0]`. It has no literal from another level, so the assertion level is 0. The solver
**jumps back to the root**, past the decision `[y <= 4]` at level 1, and sets `v = 0` there. For the rest of the
search, `v` is 0, and C5 then sets `w = 0` at the root too. The search never tries `w = 1` again.

Three things in this example are typical:

- **The UIP is not the decision.** The decision was `[w >= 1]`; the analysis found that `[v >= 1]` alone is the
  cause. Any other way to make `v = 1` also fails, and the learned clause covers all of them.
- **The jump skips an unrelated decision.** Classical backtracking would refute `[w >= 1]` at level 2 and continue
  under `[y <= 4]`. After any other choice for `y`, it would try `w = 1` again and find the same failure again.
- **The explanation of C8 is short** because C8 is linear: only the two lower bounds matter. The naive explanation
  of C8 would also contain the upper bounds of `x` and `u` if they had changed. The clause would be longer, and it
  would forbid fewer states.

## Part 2 — What NuCS has that LCG can use

Several decisions that NuCS made for other reasons fit LCG well:

| what NuCS has | why it helps LCG |
|---|---|
| interval domains only | only bound literals are necessary; no equality literals and no lazy creation of Boolean variables |
| `tighten_at` is the only function that writes a domain | one place records each new literal with its reason |
| `bc_algorithm` knows which propagator it runs | the reason of a change is the propagator in the loop at that moment |
| propagators are pure functions on a gathered buffer | a propagator can be called again later on the domains of an earlier node, which is what a lazy explanation needs |
| the failure weights in `weights.py`, with increment growth and rescale | the same mechanism gives the decay of the activities |
| restarts (`restarts.py`) and the restart of the objective bound | CDCL needs restarts; they exist |
| arrays that grow when full (`SOLVER_UTRAIL_FULL`, `SOLVER_CHOICEPOINTS_FULL`) | the clause store and the implication trail grow in the same way |
| FlatZinc clauses are `SUM_GEQ_C`, `SUM_LEQ_C` or `LINEAR_GEQ_C` over 0/1 variables (`_post_clause`; `SUM_LEQ_C` when all the literals are negative) | the explanation of the linear propagators also explains all the clauses of a model |

Two features need care. The design keeps the first out of the LCG mode; the second fits, for the reasons below:

- **Custom consistency algorithms** (`register_consistency_algorithm`). The LCG mode needs its own propagation loop,
  which records reasons. A custom algorithm cannot record them.
- **Tier B propagator state** (trailed semantic state). These are state cells that a propagator keeps up to date as
  a function of the current domains, and that the engine puts on the undo trail. See
  [ARCHITECTURE.md](../../ARCHITECTURE.md#propagator-state-a-solver-owned-block-per-propagator). Six propagators use
  it: `lexleq`, `relation`, and `count_eq`, `count_eq_c`, `count_geq_c` and `count_leq_c` at an arity of
  `LIVE_SET_MIN_ARITY` or more. During conflict analysis, the block has the values of the current node, not of the
  node that made the literal. This does not stop the LCG mode from using them (question 7 of 8.2, answered on
  2026-11-02):
  - **The fallback explanation does not call the propagator.** It needs only that the call deduced nothing that the
    box at `REASON_POS` does not imply. The trailed cells hold only facts that the domains of the path made true: a
    variable left the live set, a tuple is dead, a prefix is fixed and equal. The domains only shrink along a path,
    so these facts are still true in the box at the time of the call.
  - **A call with the trailed prefix at zero is correct on any box.** Zero is the root value: the solver allocates
    the block at zero, and `choicepoint_init` clears it at each restart. A root call must be correct on any
    initial domains, and the box at `REASON_POS` is only another box. For `count_*` and `relation`, zero selects an
    explicit cold path that builds the live set again from the domains. For `lexleq`, `Q = R = 0` starts the
    automaton at position 0, as the first call does. The debug mode (7.3), the brute-force test (7.2) and an exact
    `explain` function call these propagators on a scratch copy of the block, with the trailed prefix at zero.

## Part 3 — The data structures

### 3.1 A separate solver path

The LCG mode is a separate solver class, `LcgSolver`, with its own compiled step (`run_search_loop`) and its own
propagation loop (`lcg_algorithm`). It shares the propagators, the heuristics, the state, the undo trail, the
choice-point stack and the restarts with `BacktrackSolver`, through their common base class `TreeSearchSolver`.

Reasons:

- **The default path must not get slower.** `SIGN_CONSISTENCY_ALG` and `bc_algorithm` stay as they are. A flag
  tested in `tighten_at` would add arguments and branches to the hottest loop of the solver.
- **No API break.** `BacktrackSolver`, `SIGN_CONSISTENCY_ALG`, `SIGN_COMPUTE_DOMAINS` and the heuristic signatures do
  not change. The new `explain` function of a propagator is an optional argument of `register_propagator`, with the
  fallback as its default. Under the semantic-versioning rule of the `release` skill, the LCG mode is then a minor
  version.
- **The cost is some duplicated code.** The two propagation loops share their inline helpers (`gather`, the event
  scan, `buckets_*`). The duplicated part is the loop itself, about 100 lines.

### 3.2 Literal encoding

A bound literal is a pair `(var_side, value)` of two `int32`:

```
var_side = (variable << 1) | side        side = DOMAIN_MIN (0) for [x >= value], DOMAIN_MAX (1) for [x <= value]
```

This is the same encoding as the flat index of a bound in `state` (`(variable << 1) | bound`). Thus the cell of the
bound that a literal is about is `state[var_side]`, with no translation.

| operation | rule |
|---|---|
| negation of `(x, MIN, v)` | `(x, MAX, v - 1)` |
| negation of `(x, MAX, v)` | `(x, MIN, v + 1)` |
| `(x, MIN, v)` is true | `state[x << 1] >= v` |
| `(x, MAX, v)` is true | `state[(x << 1) \| 1] <= v` |
| `(x, MIN, v)` is false | `state[(x << 1) \| 1] < v` |

NuCS creates no Boolean variable for a literal. Chuffed and CP-SAT create Boolean variables for literals, because
their SAT core works on Boolean variables: Chuffed creates them eagerly for small domains and lazily for large ones
(its `--eager-limit` and `--lazy` options). In NuCS, the clauses work directly on the bounds, so no channelling
between Booleans and bounds is necessary.

### 3.3 The implication trail

The implication trail records each literal that becomes true on the current path:

| array | shape | dtype | holds |
|---|---|---|---|
| `itrail` | `(L, ITRAIL_WIDTH)` | int32 | one row for each bound change: `[VAR_SIDE, VALUE, PREV, CHOICEPOINT, REASON_KIND, REASON_DATA, REASON_POS, REASON_VAR_IDX]` |
| `itrail_top` | `(1,)` | int32 | the number of rows in use |
| `itrail_last` | `(2 * domain_nb,)` | int32 | for each `var_side`, the row of its last change, `-1` when the bound has its root value |
| `choicepoints[:, CHOICEPOINT_ITRAIL_MARK]` | `(H,)` | int32 | for each choice point, the number of rows when it branched |

Column meanings:

- `VAR_SIDE`, `VALUE`: the new bound. The row means "the literal `(VAR_SIDE, VALUE)` became true here". A row also
  makes true every weaker literal on the same bound: after `[x >= 5]`, `[x >= 4]` is true too.
- `PREV`: the row of the previous change of the same `var_side`, or `-1`. The rows of one bound make a chain. The
  value of a bound at an earlier row `t` is the value of the last row of the chain before `t`, or the root value.
- `CHOICEPOINT`: the value of `choicepoint_top` when the row is written, its decision level. The rows of choice
  point `c` start at the mark of choice point `c - 1`, and at row 0 for `c = 0`.
- `REASON_KIND`, `REASON_DATA`, `REASON_POS`, `REASON_VAR_IDX`: see 3.4.

**The new trail is not the undo trail.** The undo trail skips a write to a cell that it already saved at the current
choice point (the write barrier in `design/choicepoints.md`). That is correct for an undo log, but conflict analysis needs
every change. The undo trail stays as it is, and restores `state` as before.

**Writes.** Each call of `tighten_at` in the LCG loop adds one row for each bound that it moves: zero, one or two
rows, because `tighten_at` writes `new_min` and `new_max` together. `update_domains` writes the final bounds of one
propagator call, so a call that moves a bound several times internally adds only one row for it.

**Backjumping to level `L`.** The solver pops the rows from `itrail_top - 1` down to
`choicepoints[L, CHOICEPOINT_ITRAIL_MARK]`, as it undoes the undo trail down to `CHOICEPOINT_UTRAIL_MARK` of the
same row. For each popped row, it sets `itrail_last[VAR_SIDE] = PREV`. The cost is one step for each popped row, the same as for the
undo trail.

**Size.** The implication trail holds only the changes on the current path, so its size is bounded by the number of
bound moves along one branch. It grows by doubling when full, as the undo trail does (a new status
`SOLVER_ITRAIL_FULL`).

### 3.4 Reasons

| `REASON_KIND` | `REASON_DATA` | `REASON_POS` | `REASON_VAR_IDX` | meaning |
|---|---|---|---|---|
| `REASON_DECISION` | — | — | — | a decision of the search |
| `REASON_PROPAGATOR` | the propagator | the first row of the propagator call | the index of the variable among the variables of the propagator | a propagator made the change |
| `REASON_CLAUSE` | the clause | — | — | a learned clause made the change |
| `REASON_ROOT` | — | — | — | a fact that holds for the rest of the search, for example the bound of the best objective (4.7); never explained |

`REASON_POS` is what makes lazy explanations possible. To explain a change, the solver needs the bounds that the
propagator *read* when it made the change. These are the bounds of its variables at row `REASON_POS`. The solver
rebuilds them from the chains (`PREV`). It does not store a copy of the domains for each call.

`REASON_VAR_IDX` is necessary because a propagator can have a variable twice. In magic_sequence, `count_eq` has `x[i]`
in its list and as its count, and it can narrow one copy and not the other. The write-back puts the two copies into
one variable, so `VAR_SIDE` does not tell which copy the call narrowed. An exact explanation needs it: the reason of
`[x1 >= 1]` is not the same for `x1` as an element of the list and for `x1` as the count. (Added at step 7.)

### 3.5 The learned-clause store

The clauses are in flat arrays, CSR style, as the propagator tables are:

| array | shape | dtype | holds |
|---|---|---|---|
| `clause_lits` | `(C_LITS, 2)` | int32 | the literals of all the clauses, concatenated: `[var_side, value]` |
| `clause_start` | `(C + 1,)` | int32 | for each clause, its first literal; the clause ends where the next one starts |
| `clause_lbd` | `(C + 1,)` | int32 | the LBD of each clause (step 21: the activities wait for question 2 of 8.2, and the compaction needs no deleted flag) |
| `clause_used` | `(C + 1,)` | uint8 | 1 for each clause that set a literal or failed in the walk since the last reduction (step 23, 6.4 "By use") |
| `watch_head` | `(2 * domain_nb,)` | int32 | for each `var_side`, the first watch of the literals that a change of this bound can make false |
| `watches` | `(W, WATCH_WIDTH)` | int32 | linked watch entries: `[CLAUSE, VALUE, NEXT]` |
| `unit_lits` | `(U, 2)` | int32 | the learned clauses with one literal: `[var_side, value]`; they have no watches (4.7) |

**Which bound wakes which watch.** A literal `[x >= v]` becomes false when the *upper* bound of `x` goes below `v`.
Thus its watch is in the list of `(x, MAX)`. A literal `[x <= v]` becomes false when the lower bound goes above `v`;
its watch is in the list of `(x, MIN)`. The `VALUE` of a watch lets the solver skip a watch without reading the
clause: if the literal is not false yet, the solver goes to the next watch. Step 23 replaces these lists with one
list for each value of a bound (4.8): on large domains, the walk of one list was 89% to 93% of the time.

**Growth.** Learned clauses are added during the search. The arrays grow by doubling when full, with a new status
`SOLVER_CLAUSES_FULL`, as the other arrays do. The reduction (Part 6.4) compacts the store at once: it moves the
clauses that it keeps down, so no clause is marked as deleted.

**Why the learned clauses are not propagators.** A clause is a constraint, so it could be a propagator, as the model
clauses of a FlatZinc model are (`_post_clause`). For the learned clauses, the store is better for five reasons:

1. **Wake-up.** The engine wakes a propagator on each `MIN` or `MAX` change of each of its variables. A clause can
   only become unit or fail when one of its literals becomes false: `[x >= 5]` only when `x.max` goes below 5. With
   two watched literals, the solver visits a clause only for its two watches, and the `VALUE` of a watch skips the
   clause with one compare. The events of NuCS have no threshold, so a clause propagator would run on each bound
   change of each of its variables, and most of these calls would do nothing.
2. **The cost of a call.** The engine spends about 110 ns around each propagator call: the queue, the statistics,
   the gather, the dispatch and `update_domains` (`engine-per-call-overhead.md`). A watch visit is a few loads, and a
   CDCL solver makes millions of them.
3. **Static tables.** `Problem` builds `propagator_variables`, `offsets`, `triggers` and the state blocks once. The
   search adds a clause at each conflict, and the reduction (6.4) deletes half of them at a conflict interval. As
   propagators, each addition and each deletion would rebuild these tables and make the trigger lists longer, and the
   trigger lists are on the hottest path of the engine. The store grows and is compacted without a change to these
   tables.
4. **No work on backtrack.** The two watches of a clause stay correct after a backtrack, so nothing goes on the
   trail. A clause propagator with trailed state would put its state on the undo trail at each call.
5. **The weights of dom/wdeg.** The weights are kept for each propagator. With learned clauses as propagators, the
   failures of the clauses would go into dom/wdeg, and a variable would get more weight because it is in more
   learned clauses. The activities of 3.6 are kept separately for this reason.

A middle way is one propagator that holds the whole store, as `PropNogoods` does in Choco. In NuCS, that propagator
would need to know which bounds changed, to visit only their watches. NuCS gives no delta to a propagator, and a
delta was measured slower (0.75–0.80× for `count_eq` on magic_sequence, `ARCHITECTURE.md`). The clause queue of
4.1 is a delta for the clauses only, and the propagators do not pay for it.

The model clauses stay propagators: there are few of them, they do not change, and they wake as the other
propagators do. Chuffed and CP-SAT divide the clauses in the same way.

### 3.6 Activities

| array | shape | dtype | holds |
|---|---|---|---|
| `variable_activity` | `(domain_nb + 2,)` | float64 | the activity of each variable, then the increment and its growth |

The layout and the decay are those of `propagator_weights` (`weights.py`): the increment grows by `1 / decay` at each
conflict, and a rescale divides all the cells when the increment passes `1e100`. The activities are not trailed and
not reset at a restart.

## Part 4 — The algorithms

### 4.1 The propagation loop `lcg_algorithm`

`lcg_algorithm` is `bc_algorithm` with three changes:

1. **Before the call of a propagator**, it keeps the current `itrail_top` as the `REASON_POS` of the call.
2. **In the write-back**, each moved bound adds a row to `itrail` with `REASON_PROPAGATOR`, the propagator and
   the `REASON_POS`.
3. **The clause queue runs first.** Each moved bound whose `watch_head` is not empty goes into a clause queue. Before
   the loop pops the next propagator, it empties the clause queue: it visits the watches of each queued bound and
   propagates the clauses (4.4). Clause propagation is cheap and often fails early, so it has the highest priority,
   as the SAT part has in LCG solvers ([feydy2009]).

When a propagator returns `PROP_INCONSISTENCY`, the loop returns the conflict with the failed propagator and the
current `itrail_top`, so that the analysis can ask for the explanation of the failure.

### 4.2 Decisions

In the LCG mode, each decision is **one literal** on its own decision level. The domain heuristics stay as they are.
Their results map to literals:

| heuristic result | decision literal(s) |
|---|---|
| `LE` at `v` | `[x <= v]` |
| `GT` at `v` | `[x >= v + 1]` |
| `EQ` at `v`, `v` = min | `[x <= v]` |
| `EQ` at `v`, `v` = max | `[x >= v]` |
| `EQ` at `v`, other `v` | `[x <= v]` on one level, then `[x >= v]` on the next level |

The choice point keeps its undo trail mark (`CHOICEPOINT_UTRAIL_MARK`). It parks **no alternative**: the learned clause
replaces the refutation (1.7).

**The second literal of an interior `EQ`.** The propagation of `[x <= v]` can change `x` before the solver opens the
next level. Then:

- if `[x >= v]` is already true (`x` is fixed to `v`), the solver opens no second level;
- if `[x >= v]` is false (the propagation lowered `x.max` below `v`), the solver opens no second level, and asks the
  heuristics for a new decision.

The solver does not apply `x = v` at once and park the two alternatives, as `branch` of `BacktrackSolver` does: the
first level must end at a fixpoint of the propagation of `[x <= v]`, or a conflict that needs only `[x <= v]` has no
literal at the level of the conflict, and the 1UIP analysis finds no UIP (4.5). This also lets one failure of
`[x <= v]` refute `v` and the values below `v` (on tsp at step 6: 45,509 failures instead of 54,924).

**The order of the two literals.** `[x <= v]` comes first so that the search visits the values in the order of
`BacktrackSolver`: `v`, then the values below `v`, then the values above `v`. With the parked alternatives (step 6),
a backtrack to the second level applies `[x <= v - 1]`, and a backtrack to the first level applies `[x >= v + 1]`.
With the learned clauses (step 10), a conflict under the second level, with the decision `[x >= v]` as UIP, gives a
clause that asserts `[x <= v - 1]` at the first level, so the values below `v` come next there too. The values above
`v` come when a later conflict refutes `[x <= v]` itself, so the search stays complete. (The first version of this
design put `[x >= v]` first: the search then visits the values above `v` before the values below it.)

### 4.3 Explanations

A propagator can give an `explain` function to `register_propagator`:

```python
SIGN_EXPLAIN = int64(
    int32[:, ::1],  # domains: the bounds of the propagator's variables at REASON_POS
    int32[::1],  # parameters
    int64,  # var_idx: the variable of the literal, as an index into the propagator's variables; -1 for a failure
    int64,  # side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    int64,  # value
    int32[:, ::1],  # out: the explanation, one row [var_idx, side, value] for each literal
)  # returns the number of rows written in out
```

Rules:

- The explanation must be correct for the **weakest** literal that the analysis asks for. The analysis can ask for
  `[x >= 4]` when the propagator set `[x >= 6]`. A weaker literal often has a shorter explanation.
- The literals of the explanation must be true in `domains`. The engine checks this in the debug mode (7.3).
- With `var_idx == -1`, the function explains a failure: the literals in `out` must not all hold.
- The explanation can use only the bounds at `REASON_POS`, never a bound that the same call set. A propagator that
  loops inside one call must take this into account (5.2).
- The function does not get the hint suffix of the propagator state: the hints do not change the result by
  contract. A function that calls the propagator logic uses a scratch copy of the block, with the trailed prefix
  (Tier B) at zero: Part 2 explains why that call is correct on any box.

**The fallback explanation.** A propagator without `explain` gets `explain_naive`. For each of its variables, it
writes `[x >= min]` if `min` is above the root minimum, and `[x <= max]` if `max` is below the root maximum. This is
correct for every sound propagator. The reason: the propagator removed no solution of its constraint in the box
`domains`. Thus, in every state inside that box, the constraint forces the same literal (or the same failure). The
naive explanation needs no monotonicity and no idempotence. It is only long.

**The cost of a lazy explanation.** To explain a row, the engine rebuilds the bounds of the propagator's variables
at `REASON_POS`, and calls `explain`. This happens only during conflict analysis, and only for the rows that the
analysis visits.

A walk on the `PREV` chains to rebuild these bounds costs the length of each chain, for each variable of the
propagator. For a large linear constraint, or for the objective, whose chain is long, the analysis can then cost
more than the search. The analysis walks `itrail` down (4.5), so a cheaper method is possible:

- keep a scratch copy of the bounds, equal to `state` when the analysis starts;
- each time that the walk passes a row, write back into the copy the value that the bound had before the row: the
  `VALUE` of its `PREV` row, or the root value if `PREV` is `-1`;
- to explain a row, also undo in the copy the rows of the same call that are below it (they start at its
  `REASON_POS`), call `explain`, then apply these rows again.

Each row of the implication trail then costs O(1) for the walk, and each explanation costs the number of rows of its own
call. The first version can use the chains. Change to the scratch copy if the analysis time shows the need.

### 4.4 Clause propagation

For a queued bound `(x, side)`, the solver walks the watch list of `(x, side)`. For each watch:

1. If the watched literal is not false (compare `VALUE` with the bound), go to the next watch.
2. Else, look in the clause for another literal that is not false. If there is one, move the watch to it.
3. Else, if the other watched literal is false, the clause fails: a conflict with `REASON_CLAUSE`.
4. Else, the other watched literal must become true: `tighten_at` sets it, with `REASON_CLAUSE`.

The explanation of a change by a clause is the negation of the other literals of the clause. It needs no `explain`
function.

Step 23 replaces this walk: a bound change visits only the watches of the values that it makes false (4.8).

### 4.5 Conflict analysis

Input: a nogood (from `explain(-1)` of the failed propagator, or from a failed clause). Output: a learned clause and
an assertion level.

```
analyze(nogood):
    level = current decision level
    for each literal in nogood: add(literal)
    walk the rows of itrail from itrail_top - 1 down:
        if the row makes true a marked literal of the current level:
            if it is the only marked literal of the current level that is left:
                the first UIP is this literal; stop
            unmark it, and add(each literal of its explanation)
    learned clause = negation of the marked literals
    assertion level = highest level among the literals other than the UIP, or 0

add(literal):
    find the row that made the literal true: the FIRST row of the chain of its bound with a value at least as strong
    if the row has level 0, or REASON_ROOT: drop the literal (it is always true)
    merge it with a marked literal of the same bound: keep the stronger one
    mark it
```

Two points are specific to bound literals:

- **The row of a literal is the first row that made it true**, not the last change of the bound. `[x >= 3]` became
  true at the first row of the chain of `(x, MIN)` with a value of at least 3. A later row that set `[x >= 5]` has
  nothing to do with `[x >= 3]`. Using the wrong row gives wrong levels, and wrong assertion levels.
- **Several literals on one bound merge into one.** In a nogood, `[x >= 2]` and `[x >= 3]` together mean `[x >= 3]`.

**A conflict can have no literal of the current level.** Example: the nogood `{[obj >= f]}` of 4.7, when `obj`
became fixed at a lower level. The 1UIP walk above needs at least one literal of the current level. Thus the
solver first backjumps to the highest level among the literals of the nogood, and then does the analysis at that
level. If all the literals of the nogood are at level 0, the problem has no (more) solutions.

The analysis also bumps the activity of every variable that it marks (Part 6).

### 4.6 Backjumping

After the analysis, with assertion level `L`:

1. `utrail_undo` to `choicepoints[L, CHOICEPOINT_UTRAIL_MARK]`: the undo trail size just before the decision of
   level `L + 1`. This restores `state` to the end of level `L`, as a backtrack does. The mark of the choice point
   that opened level `L` (index `L - 1`) is one level too low: it would also undo the decision of level `L`.
2. Pop the rows of `itrail` down to `choicepoints[L, CHOICEPOINT_ITRAIL_MARK]`, and fix `itrail_last` (3.3).
3. Set `choicepoint_top` to `L`.
4. Add the learned clause to the store, with watches on the asserting literal and on the literal of level `L`. A
   clause with one literal goes into `unit_lits` instead (4.7).
5. Set the asserting literal (the negation of the UIP) with `tighten_at`, with `REASON_CLAUSE`.
6. Propagate.

If the learned clause is empty, or its asserting literal fails at level 0, the problem has no (more) solutions.

### 4.7 Optimization and enumeration

- **Optimization.** When a solution with objective `f` is found (minimization), the bound `[obj <= f - 1]` holds for
  the rest of the search. It cannot be a row of level 0. A write made deep in the tree is on the undo trail, and a
  backtrack removes it. For this reason, `backtrack` today applies the bound again at each choice point that the
  search resumes (`tighten_objective` in `choicepoints.py`). The LCG mode resumes no alternative. Thus it applies
  the bound again after each backjump, and after each restart (as `_tighten_objective_at_root` does). Each
  application adds a row with `REASON_ROOT` at the current level. The analysis drops such a row as it drops a
  level-0 fact (4.5), and a backjump below it removes it.

  The current node violates the bound: this is a conflict with the nogood `{[obj >= f]}`. This nogood can have no
  literal of the current level; 4.5 gives the rule for that case. The normal analysis then learns why `obj` was so
  large, and jumps back. This replaces both `OPTIM_RESET` and `OPTIM_PRUNE`: the bound is a fact, and the analysis
  decides how far to go back.
- **Enumeration.** After a solution, the solver adds the nogood of the decision literals of the current path, and
  analyses it as a conflict. Enumeration stays complete, and no solution comes twice. Restarts stop at the first
  solution, as today.
- **Restarts.** A restart is a backjump to level 0. The learned clauses and the activities stay. But the level-0
  facts that the search learned do not stay. `_reset_to_root` (`tree_search_solver.py`) calls `choicepoint_init`,
  which writes `problem.initial_domains` back into `state`. The propagation at the root finds again the facts that
  come from the propagators and from the clauses with two or more literals. It does not find the clauses with one
  literal: they have no second watch, and nothing wakes them. Thus the LCG mode keeps them in `unit_lits` (3.5), and
  applies them again after each reset, before the root propagation. Without this, the solver of 1.11 forgets
  `v = 0` at the first restart.

### 4.8 Watches by threshold (step 23)

This section replaces the watch lists of 3.5 and the walk of 4.4. It is a design: step 23 builds it.

**Why.** The profile of the two instances that gate 4 loses to `BacktrackSolver` puts 89% (atp-stage2 annotated)
and 93% (tdtsp `-f`) of the time of the LCG mode in the walk of 4.4 (`clause_store.py`, `propagate_clauses`). A
count of the watch visits, by case, in 120 s (2026-12-09, a scratch copy of 0dfecca7 with counters):

| watch visits | atp-stage2 annotated | tdtsp `-f` |
|---|---|---|
| total; for each bound change | 38.9 G; 328 | 41.2 G; 664 |
| the literal is not false (step 1 of 4.4) | 45.2% | 66.7% |
| the literal was false before this bound change ("parked"), and the clause is true | 42.3% | 27.1% |
| the literal becomes false at this bound change | 12.5% | 6.3% |
| of these, a move, a unit literal or a failure (steps 2 to 4 of 4.4) | 1.24% | 0.06% |
| length of a list, weighted by the visits; maximum | 7,049; 28,457 | 2,563; 12,475 |

One list for each bound mixes the literals of all the values. A bound change from `old` to `new` makes false only
the literals with a value between them, but the walk reads all the list. The second loss is particular to bound
literals. In SAT, a false literal stays false until a backtrack, so its list is not visited again. Here, each new
change of `x.max` visits the list of `x.max` again, with all the watches that earlier changes made false. A blocking
literal (MiniSat) removes neither loss: the skip of step 1 comes before any test of the clause.

**The principle.** Each value of a watched literal gets a *node* with its own watch list. The nodes of a bound are in
a list in the order in which they become false. A bound change visits only the nodes that it makes false, so each
watch is visited once, when its literal becomes false, as in SAT. This is what a Boolean variable for each literal
gives in Chuffed ([chu-thesis], the lazy literals of an integer variable), with no Boolean variable (3.2).

**The key of a node.** The literal `[x >= v]` is false when `x.max < v`, that is when `-v < -x.max`. The literal
`[x <= v]` is false when `x.min > v`, that is when `v < x.min`. Thus each node has a *key*: the value of its literal
on the `MIN` side of the bound, the negated value on the `MAX` side; and each bound has a key: `x.min`, or `-x.max`.
A node is false when its key is lower than the key of its bound, and a bound change only makes the key of the bound
larger. The list of a bound is in increasing order of the keys, which is the order in which the nodes become false,
and the two sides use the same code.

**Arrays.**

| array | shape | dtype | holds |
|---|---|---|---|
| `bound_head` | `(2 * domain_nb,)` | int32 | for each bound, its first node, `-1` when it has none; it replaces `watch_head` |
| `nodes` | `(N, NODE_WIDTH)` | int32 | `[KEY, NEXT, WATCH]`: the key, the next node of the same bound, the first watch of the node |
| `node_top` | `(1,)` | int64 | the number of nodes in use |
| `bound_start` | `(2 * domain_nb + 1,)` | int32 | after a rebuild (below), the nodes of bound `b` are the rows `bound_start[b]` to `bound_start[b + 1] - 1`, in the order of the keys |
| `watches` | `(W,)` | int32 | for each watch, the next watch of the same node; the column `VALUE` goes, because the node holds the value |
| `clause_lits` | `(C_LITS, 3)` | int32 | a third column `LIT_NODE`: the node of the literal, `-1` when the literal has had no watch since the last rebuild |
| `itrail` | `(L, ITRAIL_WIDTH + 1)` | int32 | a column `ITRAIL_NODE`: after the walk of the row, the last node of the bound that is false at the value of the row, `-1` when no node is false |

**The walk of a row.** For a row of bound `b`, with the key `k` of its new value:

1. The start: the node after `itrail[PREV, ITRAIL_NODE]`. When `PREV` is `-1`, or `ITRAIL_NODE` of `PREV` is `-1`,
   the start is `bound_head[b]`.
2. While the node is false (`KEY < k`): visit each watch of the node, with steps 2 to 4 of 4.4. Step 1 goes: each
   watch of a false node is false. Then go to the next node.
3. Set `ITRAIL_NODE` of the row to the last node of step 2, or to the node of `PREV` when step 2 visits none.

Each node that the row makes false is between the node of `PREV` and the first node that is not false, so the walk
visits each of them, and only these. When the walk stops at a failure or when the implication trail is full, it
writes nothing in `ITRAIL_NODE`. The next call visits the row again from the start, as it does today (a second visit
changes nothing that the first one did).

**Backtracks: no work.** The start of a walk comes from the row of `PREV`. A backjump pops the rows, and the rows
that stay have their `ITRAIL_NODE`. This is why the cursor is a column of `itrail` and not an array for each bound:
an array would have to go on the undo trail.

**New nodes.** A node is made when a literal gets a watch and its value has no node in the list of its bound:

- **Lookup.** A binary search on the keys of `bound_start[b]` to `bound_start[b + 1] - 1` gives the last node
  whose key is not larger than the key of the literal. Then the lookup follows `NEXT` over the nodes made since the
  last rebuild. When a node has this key, it is the node; else, a new node goes in the list after the last node with
  a lower key, or at `bound_head[b]`.
- **The order of the cursors stays correct.** A new node that is not false goes after each node that is false, so a
  walk that starts after the node of `PREV` reaches it. A new node that is false (the second watch of a clause that
  `attach_clause` adds, 4.6) can go after the node of `PREV`: then the next walk visits it again. This is correct,
  and rare.
- **One lookup for each literal, not for each move.** The node of a literal goes into `LIT_NODE` at its first watch,
  and `swap_lits` moves it with the literal. A watch that moves back to a literal that had a watch finds its node
  with no lookup.
- **Nodes are not deleted between two rebuilds.** A node whose watches all moved stays in its list. A walk crosses it
  with one test.

**The reduction rebuilds the nodes** (6.4). After the compaction, the solver collects the two watched literals of
each clause that it keeps, sorts them by bound and by key, and makes one node for each different value: the nodes of
a bound get consecutive rows, in the order of the keys, and `bound_start` is the result. The watches are linked in
their nodes, `LIT_NODE` is set for the watched literals and is `-1` for the others, and each row of `itrail` gets
its `ITRAIL_NODE` again, with a binary search. The reduction can run at any level (6.4), so the rows of the trail
need their nodes. The rebuild also removes the nodes with no watch, and puts the nodes of a bound in consecutive
rows: after a rebuild, a walk reads memory in order. A new search empties the nodes as it empties the watches today.

**Growth.** `nodes` has as many rows as `clause_lits`, and grows with it (step 23 departs from the first version of
this paragraph, which grew `nodes` when it was full). A node is made only for a literal of the store that gets a
watch and has no node, and the rebuild makes at most one node for each watched literal: thus the nodes never outnumber
the literals of the store, and a walk, which can make a node, never finds `nodes` full in the jitted loop, where no
array can grow. Memory: 12 bytes for each row of `clause_lits` in `nodes`, 4 bytes more for each literal of the store
and for each row of `itrail`, and 4 bytes less for each watch.

**The prediction.** The walk keeps only the visits of the literals that become false: 12.5% of the visits on
atp-stage2 and 6.3% on tdtsp, plus one test for each node that it crosses with no watch. If a visit costs what it
costs today, the time of a node falls to 0.11 + 0.89 × 0.125 = 0.22 of what it is on atp-stage2 (4.5 times faster),
and to 0.07 + 0.93 × 0.063 = 0.13 on tdtsp (8 times). If a visit costs two times more, these become 3 times and
5.5 times. The lookups cost little: in a second count (the same scratch copy, a flag for each literal that had a
watch since the last reduction), 5.1 M of 473 M moves on atp-stage2 (1.1%) and 0.78 M of 2.2 M moves on tdtsp go to
a literal with no node, plus two for each new clause: about 0.06 and 0.02 lookups for each bound change, against 328
and 664 visits today. At the end of the runs, the nodes are fewer than the watches: 45,312 nodes for 164,688 watches
on atp-stage2, 66,129 for 103,776 on tdtsp.

**What stays for later.** Most of the visits that stay are of clauses that are already true: 11.3% of 12.5% on
atp-stage2, 6.2% of 6.3% on tdtsp. A blocking literal in each watch would skip them without a read of the clause.
Add it only if the profile after this step shows that these visits cost much. *Tried, and slower* (step 23,
2026-12-11): see the record of step 23.

**Rejected.**

- **One list for each bound, sorted by value.** The walk stops at the first literal that is not false, but each move
  of a watch must then find its place in a list of thousands of watches.
- **A blocking literal only.** It does not remove the visits of step 1, 45% and 67% of the visits.
- **Move a parked watch to a literal that is not false.** It removes some of the parked visits, at most 42% and 27%,
  at the cost of a scan of the clause for each one, and none of the visits of step 1.
- **One node for the two literals of a threshold** (`[x >= t]` and `[x <= t - 1]`, one Boolean variable in Chuffed).
  It makes fewer nodes when the two sides have watches on the same threshold, but the walk of each side then crosses
  the nodes of the other side.
- **A dictionary from values to watch lists.** No dictionary in the jitted code (`write-numba-friendly-python-code`),
  and a dictionary gives no order, so a walk could not find the values between `old` and `new`.

**Tests.**

- A test on random stores and random trails, with backtracks: after each call of `propagate_clauses`, compare the
  watches that it visited with those that the walk of 4.4 visits and that are false; check that the list of each
  bound is in increasing order of the keys, that each watch is in the node of its literal, and that `ITRAIL_NODE` of
  each row that the walk visited is the last node that is false at the value of the row.
- A rebuild in the middle of a trail: the same checks after `reduce_clause_store`.
- The LCG tests at the solver level as they are (the same answers as `BacktrackSolver`, `tsp_find_best`). The order
  of the visits changes, so the reasons and the learned clauses can change, and the trees can change too: compare
  the answers, not the node counts.

**Measure.** The choices per second and the conflicts per second on atp-stage2 annotated and tdtsp `-f`; the time to
the proof on tsp gr17 and gr21; the 16 gate instances at 120 s against gate 4, with the rule of 7.1. Count the visits
again with the scratch counters: they must fall to the shares above. **Stop rule:** if the choices per second do not
grow by 2 times on the two instances, profile again before the pull request.

### 4.9 A search in O(log n) on the chain of a bound (step 23)

This section is a design: step 23 builds it after 4.8.

**Why.** After 4.8, a profile of tdtsp `-f` puts about 75% of the time in `first_row` (`conflict_analysis.py`). It
finds the row that made a literal true by a walk down the chain of its bound (`PREV`, 3.3), from the last row. A count
of these walks, in 120 s (2026-12-11, a scratch copy of ea576eb5 with counters):

| `first_row` | atp-stage2 annotated | tdtsp `-f` |
|---|---|---|
| calls from `mark_literal` (each literal of each explanation) | 112 M | 241 M |
| steps for each call, mean | 20 | 90 |
| calls of one step | 73% | 41% |
| calls of 128 steps or more | 5% | 16% |
| steps on the rows at or above `pos` (written after the explained call) | 90% | 80% |
| calls from `attach_clause`; steps for each call | 24 M; 4 | 9 M; 16.5 |

Almost all the steps come from a few long walks. The literal is true on a segment of the chain that starts at the last
row, because the bound only gets tighter along the path; `first_row` gives the oldest row of this segment, and the
walk crosses all the segment. The answer does not depend on `pos`: the 80% to 90% of the steps above `pos` are rows
of the segment, and a start at `pos` would not remove them. On atp-stage2, `first_row` is about 13% of the time.

`bound_at` (`explanations.py`) walks the same chains: it gives the value of a bound at `pos` by a walk down to the
first row below `pos`. It is 1.7% of the time on tdtsp and 2.8% on atp-stage2.

**The principle.** Each row gets a second pointer down its chain, a *jump*, as in the skew-binary random-access lists
of [myers1983]. Along a chain, the value of the bound gets weaker and the row number gets lower at each step down, so
"the literal is true at this row" and "this row is at or above `pos`" are each true on a segment that starts at the
last row. A search for the end of such a segment jumps when the target of the jump is still in the segment, and else
goes down one row: this takes O(log n) steps on a chain of n rows.

**Columns.** Two new columns of `itrail`:

| column | holds |
|---|---|
| `ITRAIL_JUMP` | a row lower on the chain of the same bound, `-1` past the first row of the chain |
| `ITRAIL_SPAN` | the number of steps down the chain that the jump crosses |

**The push.** For a new row of a bound whose last row is `p` (its `PREV`):

1. When `p` is `-1`, the jump is `-1` and the span is 1.
2. Else, with `j` the jump of `p`: when `j` is not `-1` and the spans of `p` and `j` are equal, the jump is the jump
   of `j`, and the span is `1 + span(p) + span(j)`.
3. Else, the jump is `p`, and the span is 1.

This is the rule of [myers1983], with the spans in place of the depths: a push reads two rows, `p` and `j`, and needs
no column for the depth. The jumps then cover the chain as the digits of a skew-binary number. A simulation of the
rule (2026-12-11, chains of up to 100,000 rows) gives the same answers as the linear walk, and a search across a
segment of `s` rows takes at most `3 log2(s) + 2` steps, and less than `2 log2(s) + 2` on average.

**The search.** With "true" for the test of the segment (the literal is true at the value of the row, or the row is at
or above `pos`):

```
found = -1
row = itrail_last[var_side]
while row >= 0 and true(row):
    found = row
    jump = itrail[row, ITRAIL_JUMP]
    row = jump if jump >= 0 and true(jump) else itrail[row, ITRAIL_PREV]
```

The rows between a row and its jump are all in the segment when the jump is, so the search can cross them. `first_row`
returns `found`. `bound_at` uses the test "at or above `pos`", then reads the value of the row below `found`.

**No other work.** `itrail_push` writes the two columns; all the rows of the LCG mode go through it. A backtrack pops
rows, and the rows that stay keep their jumps, which point lower: there is nothing to undo. The reduction does not
move rows. The trail grows by doubling, which copies the columns.

**The cost of a push.** The push reads the row `p` and the row `j`. On tdtsp, where the chains are long, `p` is often
a recent row, but `j` can be far, and a read of `j` can miss the cache at each bound change. This is the first
measurement of the build: a probe by duplication of the push (`design/benchmarking.md`) on atp-stage2, where the
search gains less.

**The prediction.** A call of `s` steps takes about `min(s, 2 log2(s) + 2)` steps. From the histograms of the count:
2.3 G steps to about 0.3 G on atp-stage2 (8 times fewer), 21.6 G to about 1.3 G on tdtsp (16 times fewer). If a step
costs what it costs today, the time falls to about 0.25 + 0.75 / 16 = 0.30 of what it is on tdtsp (3.3 times faster)
and to about 0.87 + 0.13 / 8 = 0.89 on atp-stage2 (1.1 times), less the cost of the push.

**Rejected.**

- **A start at `pos`.** The answer does not depend on `pos` (above), and the rows at or above `pos` are in the
  segment: a start at `pos` would still need a search to find the row below `pos`.
- **A cache for each analysis**, with the last answer of each bound. It helps only when the analysis asks about the
  same bound again, which the count did not measure, and not `attach_clause` or `bound_at`.
- **An array of the history of each bound.** A bisection on it would be O(log n) too, but each bound would need its
  own array that grows, and each backtrack would have to cut each array that it changes.
- **Boolean variables for the literals** (Chuffed). The row of a literal is then where its Boolean variable is set, in
  O(1). This is a change of the design of 3.2, for one function.

**Tests.**

- A test on random chains, with pushes and pops: after each change, the jump and the span of each row agree with the
  rule above, and the span of each row is the difference of the depths on the chain.
- The searches against the linear walks, for random literals and random `pos`: `first_row` and `bound_at` give the same
  rows and values.
- The LCG tests at the solver level as they are. The search gives the same rows as the walk, so the trees must not
  change: compare the counters on the examples, with the same tree (`SOLVER_CHOICE_NB` and the calls of each
  propagator).

**Measure.** The same trees, so the A/B of `scripts/ab_benchmark.py` applies to the examples, and two runs in
alternate order on atp-stage2 annotated and tdtsp `-f` (the counters must be the same as before). **Stop rule:** tdtsp
2 times faster, and no loss of more than 5% on atp-stage2 or on tsp gr17, where the chains are short.

## Part 5 — Explanations, propagator by propagator

The order comes from the calls that NuCS makes on the 7 problems that need learning (`stats_medium_nucs.json`, f3fd7dd;
each problem weighs 1), with one exception: the linear group is at rank 3, above `REGULAR`. One explanation covers
the whole group and every clause of a model (`_post_clause`), and it is the explanation that the literature
documents best:

| rank | propagator | share | used by | explanation |
|---|---|---|---|---|
| 1 | `EQ_C_IMP` (`b -> x = c`) | 1.40 | sdn-chain (97%), mcm (42%) | trivial |
| 2 | `LEQ_C_IMP` (`b -> x <= c`) | 1.19 | rect-euler (81%), saeling (37%) | trivial |
| 3 | `LINEAR_EQ_C`, `LINEAR_GEQ_C`, `SUM_GEQ_C`, `LINEAR_LEQ_C` (and `SUM_LEQ_C`, not in the share) | 0.9 together | saeling, mcm, rect-euler, and every clause of a model | standard linear explanation; `LINEAR_EQ_C` needs both bounds of each term (5.2) |
| 4 | `REGULAR` | 1.00 | nonogram (100%) | hard; fallback first, then an MDD-style explanation ([gange-mdd]) or a decomposition |
| 5 | `LINEAR_NEQ_C` | 0.67 | gcc-benchmark (67%) | simple on bounds |
| 6 | `ELEMENT_L_EQ`, `ELEMENT_EQ` | 0.43 | orthorio (39%) | no dedicated paper; derive it from the decomposition |
| 7 | `MEMBER` | 0.24 | gcc-benchmark | trivial |
| 8 | `EQ_C_REIF`, `LEQ_C_REIF`, `NEQ_C_IMP` | 0.39 together | orthorio, saeling | trivial |
| 9 | `MUL_EQ`, `GCC` | 0.31 together | mcm, gcc-benchmark | fallback first |

The counters of gate 1 changed this order (step 14 of 7.0): `EQ_REIF` joins the first group, and `MUL_EQ` comes
after the linear group. Step 15 gives the order that the work follows.

### 5.1 Reified and half-reified comparisons with a constant

These are the most called propagators in the 7 problems, and their explanations have one or two literals.

`LEQ_C_IMP`, `b -> x <= c`:

| inference | explanation |
|---|---|
| `[x <= c]` | `[b >= 1]` |
| `[b <= 0]` | `[x >= c + 1]` |
| failure | `[b >= 1]` and `[x >= c + 1]` |

`EQ_C_IMP`, `b -> x = c` (on bounds, `x != c` can be inferred only at a bound):

| inference | explanation |
|---|---|
| `[x >= c]` and `[x <= c]` | `[b >= 1]` |
| `[b <= 0]` | `[x >= c + 1]`, or `[x <= c - 1]`, whichever holds |
| failure | `[b >= 1]` and (`[x >= c + 1]` or `[x <= c - 1]`) |

The full reifications (`_REIF`) add the inferences in the other direction (`[x <= c]` forces `[b >= 1]`, and so on),
each with a one-literal explanation.

### 5.2 Linear inequalities

For `sum(a_i * x_i) <= c`, the propagator sets the upper bound of `x_j` (for `a_j > 0`) from the minimal contribution of
the other terms. The explanation of `[x_j <= v]` is, for each other term `i`:

- `[x_i >= min_i]` if `a_i > 0`,
- `[x_i <= max_i]` if `a_i < 0`,

where `min_i`, `max_i` are the bounds at `REASON_POS`. The terms whose bound is the root bound are dropped (they are
level-0 facts). The failure has the same explanation over all the terms.

The LCG papers explain this case with examples ([ohrimenko2007], examples 9 and 10). Conflict analysis in MIP
solvers uses the same idea ([achterberg]).

**Lifting.** When the slack allows, a weaker bound of some `x_i` still forces the literal. A weaker bound gives a
weaker, more general explanation. That is the *finesse* option of Chuffed. Step 15 measured it and did not adopt
it: on the instances where `LINEAR_EQ_C` gives the most literals, the clauses are almost as long, and the conflicts
are up to 0.62 times as fast (7.0, step 15).

`SUM_GEQ_C`, `SUM_LEQ_C` and the clauses of FlatZinc (`_post_clause`) are the case with all `a_i = 1` over 0/1
variables. For a clause, the explanation is exactly the other literals of the clause.

**`LINEAR_EQ_C` and the propagators that loop inside one call.** `LINEAR_EQ_C` is two inequalities, but its
propagator does not apply them one after the other. It loops inside one call (`linear_eq_c_propagator.py`) until
neither side changes a bound. Thus it can raise `min_k` with the `>=` side, and then use the new `min_k` in the
`<=` side to lower `max_j`. The implication trail gets one row for each bound at the end of the call, and an explanation
can use only the bounds at `REASON_POS` (4.3). The new `min_k` is not true at `REASON_POS`. Thus the rule above, with
one bound for each other term, is **not correct** for `LINEAR_EQ_C`: the explanation of `[x_j <= v]` must also
contain the literals that raised `min_k`, which are upper bounds of the other terms. There are two options:

- explain from the box at `REASON_POS`, with both bounds of each term that the loop used: correct, but longer;
- record a row for each step of the loop, each with its own `REASON_POS` inside the call: shorter explanations,
  but more rows and a change to `update_domains`.

Stage 2 starts with the first option, and measures the mean length of the clauses before it tries the second. The
same problem applies to every propagator that loops inside one call. The brute-force test of 7.2 finds this error.

**A third option: remove the loop.** Six propagators are idempotent because they loop inside one call:
`linear_eq_c`, `mul_eq`, `element_l_eq_alldifferent`, `gcc`, `circuit_chains` and `subcircuit`. Without the loop, a
propagator does one pass and is registered with `idempotent=False`, so the engine calls it again after each call
that changed a bound. Each call then reads only the bounds at its `REASON_POS`, and a one-step explanation is
correct. The cost of this change was measured on 2026-11-02 (base `7bf10c7`), with the protocol of
`design/benchmarking.md`: each variant against the base, 5 to 10 repetitions in random order, a random-length
environment variable for each run, and `queens` as the control. Each FlatZinc model ran for a fixed budget of
failures, so both builds did the same work. All the trees were the same in both builds.

| propagator | subject | calls of the propagator | time, without / with the loop |
|---|---|---|---|
| `linear_eq_c` | kitchen | +78% | **1.30** |
| `linear_eq_c` | atp-stage2 | +66% | **1.13** |
| `linear_eq_c` | gbac | +8% | **1.08** |
| `linear_eq_c` | tdtsp | +21% | 1.00 |
| `gcc` | sports `-n 10`, `SMALLEST_DOMAIN` | +16% | **1.08** |
| `gcc` | gcc-benchmark | +0.3% | 0.98 |
| `mul_eq` | nside | +0.1% | 0.98 |
| `mul_eq` | gbac | +1% | 0.97 |
| `mul_eq` | multiple-constant-multiplication | +77% | 1.01 |
| `element_l_eq_alldifferent` | quasigroup `-n 12`, `SMALLEST_DOMAIN` | +2% | 0.99 |
| `circuit_chains` | tsp gr24 | +15% | 0.98 |
| `circuit_chains` | atp-stage2 | +0.3% | 1.00 |
| `subcircuit` | orthorio | +4% | 1.00 |

The loop pays when the propagator often changes a bound, because the engine round trip of the extra call costs
more than one more pass inside the call. Thus:

- `linear_eq_c` and `gcc` keep their loop, and use the first option above.
- `mul_eq`, `element_l_eq_alldifferent`, `circuit_chains` and `subcircuit` can do one pass in the LCG mode: no
  difference is above the 5% floor of `design/benchmarking.md`. Their explanations then explain one pass only.
  For `circuit_chains`, this keeps the one-rule explanations of [francis-circuit]. The steps did not use this
  option: `mul_eq` (step 15) and `circuit_chains` (step 22) keep their loop, and explain by deletion a literal that
  only a later pass gives. `circuit_chains` explains the other literals by its rules on the bounds that the call
  read. The one-pass option stays the answer if the deletion costs too much (step 22).

With dom/wdeg, the trees were not the same: the order of the propagation decides which propagator gets the failure
weight. On quasigroup and sports with their default dom/wdeg search, the trees without the loop were 2 and 3 times
smaller. This is an effect of the heuristic, not of the cost of the loop, and the table does not use these runs.

### 5.3 The other propagators of the list

- **`LINEAR_NEQ_C`**, `sum(a_i * x_i) != c`: on bounds, it infers only when all the variables but one are fixed and
  the forbidden value is at a bound of the last one. The explanation: the fixed values of the others (two literals
  each), and the bound of the last variable that touches the forbidden value.
- **`MEMBER`**, `x in S`: it moves a bound of `x` past the values that are not in `S`. The explanation of
  `[x >= w]` is `[x >= s + 1]`, where `s` is the largest value of `S` below `w`. If no value of `S` is below `w`,
  the constraint alone forces the literal, and the explanation is empty. The bound before the move would also be
  correct, but it is stronger, so the learned clause would be less general. The same rule explains the upper bound.
- **`ELEMENT_EQ` / `ELEMENT_L_EQ`**, `z = a[i]`: the bounds of `z` come from the bounds of the elements in the range
  of `i`, and the bounds of `i` come from the elements that cannot equal `z`. The explanation: the bounds of `i`, and
  the bounds of the elements that the inference used. There is no dedicated paper; write the explanation from the
  decomposition of `element` into implications (`i = k -> z = a[k]`), and check it with the brute-force test.
- **`ARG_MAX` / `ARG_MIN`**, `i` is the first index of the maximum of the `x_j` (`explain_arg_extremum`, in
  `arg_max_propagator.py`; `ARG_MIN` is `ARG_MAX` through the negation of the values). Let `first` be the first `x_j`
  with the largest minimum. A position `k` is not a candidate because of `[x_first >= t]` and `[x_k <= t - 1]`, or
  `[x_k <= t]` when `first` comes before `k`, with the smallest `t` that excludes all the positions of the
  explanation: the literals on the `x_k` are then as weak as possible. The explanation of `[i >= v]` is the lower
  bound of `i` that the call read and the positions from it to `v`; `[i <= v]` is symmetric. A cap `[x_j <= w]`, for
  an `x_j` out of the candidates `lo` to `hi`, is explained by the bounds of `i` (as above) and `[x_k <= w]`, or
  `[x_k <= w + 1]` when `j` comes before `k`, for each candidate `k`. For a fixed `i`, `[x_i >= w]` is explained by
  `i` and `[x_first >= w]`, or `[x_first >= w - 1]` when `first` comes before `i`. A failure is always a box with no
  candidate: a cap never empties a domain. The propagator is one pass, so each rule uses only the bounds that the call
  read.
- **`REGULAR`**: the propagator works on a layered graph of the automaton, which is an MDD. The explanation of MDD
  propagators is in [gange-mdd]. The exact explanation follows the paths that the bounds cut. Start with the fallback, and measure nonogram. If the fallback is too
  weak, compare an exact explanation with a decomposition of `regular` into clauses at model build. Step 15 writes
  the exact explanation (7.0).
- **`MUL_EQ`, `GCC`, `ALLDIFFERENT`**: fallback first. The bounds-consistent `alldifferent` has a known explanation
  based on Hall intervals ([downing-alldiff]). Step 15 explains each of the three (7.0).
- **The globals where NuCS is strong**: `circuit_chains`, `disjunctive`, `cumulative`. NuCS wins atp-stage2 and
  tdtsp with them. In the LCG mode, they keep their propagation, with the fallback explanation at first. Later
  stages can add the explanations of the literature: circuit ([francis-circuit]), the unary resource, which is
  `disjunctive` ([vilim-unary]), and cumulative ([schutt-cumulative], [schutt-ttef]). Step 15 explains `disjunctive`
  and step 22 explains `circuit_chains`; `cumulative` waits for a measurement that shows the need (step 23).

## Part 6 — Search with learning

### 6.1 Activity

A new variable heuristic `VAR_HEURISTIC_ACTIVITY` chooses the unbound decision variable with the highest activity.
Ties go to the smallest domain, then to the first variable. The conflict analysis bumps the activity of each
variable that it marks (4.5).

`SIGN_VAR_HEURISTIC` gives the heuristics the activities in a new argument, `variable_activity`, after
`propagator_weights` (Part 8, question 2). The activities do not go in the array of the weights.

### 6.2 Value choice

Phase saving, adapted to bounds: for each variable, the solver keeps the value that it had in the last solution, or
when it was last bound. The new domain heuristic `DOM_HEURISTIC_SAVED_VALUE` splits toward that value: `EQ` at the
saved value, or the nearest bound. Without a saved value, it splits at the middle. This is close to
solution-based phase saving, which Chuffed offers as `--sbps`.

`SIGN_DOM_HEURISTIC` gives the heuristics the saved values in a new argument, `saved_values`, after `variable`: the
rule of question 2 of Part 8 for the activities.

### 6.3 Restarts and the free search of `fzn-nucs`

The restarts exist (`restarts.py`). With learning, they help more than without it: each descent starts with all
that the earlier descents learned. `fzn-nucs -f --no-lcg` uses dom/wdeg, last-conflict and Luby 500 (the `-f` of
NuCS before step 26). In the LCG mode, the default of `-f` since step 26, `-f` uses the activities and the saved
values, and keeps last-conflict and Luby 500: step 19 measured the scales 100, 500, 2,500 and 10,000, with and
without last-conflict, and this pair won.

### 6.4 Clause database reduction

After a number of conflicts, the solver deletes half of the clauses that it can delete, those with the highest LBD first
([glucose]): the first reduction comes after 2,000 conflicts, and each interval is 300 conflicts longer than the one
before it. Glucose also keeps the clauses with an LBD of at most 2 (the "glue" clauses). NuCS did so until step 23;
now it keeps a glue clause only while the search uses it ("By use" below).

**At a conflict interval, not at a restart** (step 21 departs from the first version of this section). At a restart,
only the rows of level 0 are left, and the analysis never explains them (4.5): no clause is a reason, and a reduction
needs no test. But the MiniZinc challenge does not allow restart annotations, and none of the 16 medium instances has
one: on the annotated arm of gate 1, a reduction at the restarts would never run. Thus the reduction runs between two
conflicts, at any level, as in MiniSat and Glucose, and it needs three more rules:

- **Locked clauses.** A clause that is the reason of a row of the implication trail (`REASON_CLAUSE`) is kept: the
  analysis can still read it.
- **New numbers.** The compaction moves the clauses down, so the rows with `REASON_CLAUSE` get the new numbers of their
  clauses. The reduction runs only when no conflict is pending, because a pending conflict can name a clause.
- **The nogoods of the decisions.** The clause of a nogood of the decisions, such as the nogood of a solution in an
  enumeration, is the only record that the search found the solution. A learned clause is implied by the constraints and
  by these nogoods, so the search can learn it again; a nogood of a solution is not. A reduction that deleted one let
  the search find the solution again (queens 8 with the median value: 93 solutions). These clauses are stored with an
  LBD of 0 (`KEPT_CLAUSE_LBD`), which the reduction keeps with or without a mark of use ("By use" below). The test is on the kind of the conflict, so the clauses of
  the other nogoods of the decisions are kept too: a dead end where no search claims a variable, and an analysis with
  no asserting clause. The constraints imply them, but they are rare.

The watches are linked again after each reduction: each clause keeps its two watched literals at its first two
positions, so the clause propagation continues from `clause_head` as before.

**By use** (step 23; built with the variant H, see the record of step 23). The walk of the clauses is 40% of the time of tdtsp `-f` and 28% of atp-stage2 after
4.8 and 4.9 (the *Correction* of step 23). Three counts in 120 s (2026-12-11, a scratch copy of 0dc85083 with counters)
give its cause:

- **The same watches, again and again.** 99.9% of the nodes that a walk crosses were crossed in an earlier descent;
  92.5% (atp-stage2) and 98.4% (tdtsp) of the visits find the clause true; and 98.7% and 99.1% of these visits are
  of a watch that the walk skipped 8 times or more since it was linked.
- **Not clauses that are true for good.** The other watched literal became true at the root for 3.2% and 0.3% of
  these visits, at the current level for 32% and 62%, at a level between for 64% and 38%: the propagation sets the
  same facts again in each descent. Thus to delete the clauses that are true at the root (`simplify` in MiniSat) would
  remove little, and so would a move of the watch of a true clause to another literal.
- **Clauses that the search does not use.** Before each reduction, for each clause, the visits that found it true and
  its uses (a literal that it sets, or a failure) since its watches were linked:

  | clauses | atp-stage2: clauses / skips / uses | tdtsp `-f`: clauses / skips / uses |
  |---|---|---|
  | LBD 1-2 (glue, never deleted), unused | 42.8% / 43.1% / 0% | 55.8% / 64.3% / 0% |
  | LBD 1-2, used | 0.4% / 0.4% / 8.3% | 9.4% / 8.4% / 74.7% |
  | LBD 3-5, unused | 53.4% / 54.0% / 0% | 18.0% / 16.1% / 0% |
  | LBD 3-5, used | 1.3% / 0.9% / 91.5% | 2.8% / 1.9% / 18.4% |
  | LBD 6 and more, unused | 2.0% / 1.6% / 0% | 12.5% / 7.9% / 0% |
  | **all the unused clauses** | **98.6% of the skips** | **88.3% of the skips** |

  An unused clause is skipped about 1,000 to 1,300 times in a window. The unused glue clauses, which no reduction
  deletes, take 43% and 64% of the skips. With bound literals, an LBD is small more often than in SAT: one propagation
  can set many literals at one level. Glue is a weak sign of use here.

**The policy.** A reduction keeps what the search uses, and deletes what it does not use first, as the used mark of
CaDiCaL ([cadical]) does:

1. **The mark.** `clause_used`, one byte for each clause, next to `clause_lbd`, grows and moves with it. The walk of
   4.4 sets it when the clause sets a literal or fails; `attach_clause` does not, because each new clause sets its
   literal once at the backjump. The walk only writes it, at 0.1% to 1.4% of the visits, and never reads it: the rows
   of `watches` do not get wider, which #267 found costly.
2. **Kept:** the locked clauses, the nogoods of the decisions (LBD 0), and the glue clauses that are marked.
3. **Candidates:** all the others, the glue clauses with no mark included. The order of deletion: the clauses with no
   mark first, then the highest LBD, then the oldest, as today.
4. **How many**, two variants, measured in the same build:
   - **H**: half of the candidates, as today. Only the order and the glue rule change.
   - **U**: each candidate with no mark, except the clauses learned since the last reduction, which have not had a
     full window yet.
5. **After the reduction**, the marks of the kept clauses are cleared: each window starts again.

**Rejected.**

- **An activity for each clause** (MiniSat, Chuffed): a float, a bump in each analysis, a decay. The counts show that
  one bit separates the clauses: on atp-stage2, 1.3% of the clauses give 91.5% of the uses.
- **A lower glue threshold only.** It keeps the unused clauses of LBD 1, and deletes used clauses of LBD 2.
- **The mark in a bit of `clause_lbd`.** It saves one array, but one array would then hold two meanings; the walk
  needs one more parameter in both cases.

**The prediction.** The skips on the unused clauses are the upper bound: 98.6% and 88.3% of the skips, so most of the
walk, 28% and 40% of the time. H removes less than U: it deletes the same number of clauses as today, and only
changes which ones. The trees change, because a deleted clause can be needed again later and is then learned again.

**Tests.** The unit tests of the reduction (step 21) for the new rules: an unused glue clause goes, a marked one stays,
the marks are cleared, the order of deletion, the protection of the new clauses in U; the walk sets the mark at an
assertion and at a failure, and `attach_clause` does not. `test_same_answers_with_frequent_reductions` with each
variant.

**Measure.** The choices per second on atp-stage2 annotated and tdtsp `-f` (120 s, two runs in alternate order), the
size of the store, and the census above again; then the 16 gate instances with the two arms. The trees change, so a
loss that comes from another tree counts as at the earlier gates (Yan, 2026-12-11). **Stop rule:** keep the variant
that is at least 1.1 times faster on both instances and whose gate is not worse than `lcg` (no more losses than
wins); if neither variant passes, record the result and keep the glue rule.

## Part 7 — Stages, tests and measurements

### 7.0 Implementation steps

The steps below divide the stages of 7.1 into commits or PRs. Each step has a check that must pass before the next
step starts. `BacktrackSolver` does not change at any step.

Steps 4 to 8 do not change the search. While the tree stays the same, the best test of a new mode is that it gives
*the same* counters as the old mode. Step 9 is the first step that changes the tree: it propagates the learned
clauses, which remove nodes, but the search still backtracks in the classical way, so the answers stay those of
`BacktrackSolver`. Step 10 changes the search itself, with the backjumps. At that step, the implication trail, the
explanations, the analysis and the store already have their tests. (Until 2026-11-15, this paragraph said steps 4 to
9; step 9 asked for the clauses to be propagated, and the decision of that date kept step 9.)

#### Phase 0 — Preparation

1. **Answer the open questions that block the work.** All are answered except question 2 of 8.2 (the activities),
   which waits until Phase 4. The benchmark data is in `~/dev/mzn-challenge/2026/` ([Why LCG](#why-lcg)). Before
   a run of `rerun_arm.py`, check that `minizinc --solvers` lists the current NuCS version: the harness calls
   `minizinc --solver nucs`, so a registration that points to an old install measures old code.
2. **Record a baseline.** Run the current `BacktrackSolver` on the 16 medium instances and on the examples. Record
   the nodes, the time and the results. Choose a control model for the A/B runs (7.4).
   *Done on 2026-11-03, at commit 613c74d:* the files and the control are in 7.4.

#### Phase 1 — Record the reasons, with the search unchanged

3. **Add the literals module.** It holds the encoding `(var_side, value)`, the negation, and the tests "true" and
   "false" on `state` (3.2).
   *Check:* unit tests.
   *Done on 2026-11-03:* `nucs/solvers/lcg/literals.py` (`lit_negate`, `lit_is_true`, `lit_is_false`, all
   `inline="always"`, because `lcg_algorithm` will be compiled with `_nrt=False` as `bc_algorithm` is) and
   `tests/solvers/lcg/test_literals.py` (curated cases and a brute-force test on all the boxes in `[-3, 3]`).
4. **Add an `LcgSolver` that is a copy of `BacktrackSolver`.** It gets its own `run_search_loop` and its own
   `lcg_algorithm`, which are exact copies of the current code at this step.
   *Check:* on all the examples, every counter is the same as with `BacktrackSolver`. Each later step then shows as
   a small diff against this copy.
   *Done on 2026-11-04:* `TreeSearchSolver` (`nucs/solvers/tree_search_solver.py`) is the new base class of
   `BacktrackSolver` and `LcgSolver` (`nucs/solvers/lcg/lcg_solver.py`). It holds the Python part of the search: the
   state, the restarts, the optimization modes, the growth of the arrays and the time accounting. Its only abstract
   method is `_run_search_loop`, and each subclass gives its compiled loop there. `BacktrackSolver` adds only its
   consistency algorithm. `LcgSolver` adds nothing else: it has no `consistency_algorithm` parameter, because
   `run_search_loop` calls `lcg_algorithm` directly, not through the table of consistency algorithms. Thus the rule
   of step 7 that `LcgSolver` takes no custom consistency algorithm is already true. `lcg_algorithm` is not registered
   as a consistency algorithm: from step 5, its signature is not `SIGN_CONSISTENCY_ALG`. A later step that must change
   the shared Python part adds a hook to `TreeSearchSolver` (for example, the growth of a new array at step 5), and a
   subclass never overrides a concrete method. The compiled code of `BacktrackSolver` does not change. All the LCG code
   is in the subpackage `nucs/solvers/lcg/`, and its tests are in `tests/solvers/lcg/`: no other module of `nucs`
   imports it, so `BacktrackSolver` cannot depend on it. The modules of `BacktrackSolver` are in the subpackage
   `nucs/solvers/backtrack/`, and what the two solvers share is at the top of `nucs/solvers/`: `tree_search_solver.py`
   (with the statuses and the search control) and `propagation_steps.py` (the steps of one propagator call,
   which `lcg_algorithm` took from `bc_algorithm.py`). The move of the modules of `BacktrackSolver` changes their import
   paths: it is a major version. On the 22 examples at their default arguments (golomb with
   `--consistency-algorithm BC`), every counter is the same as with `BacktrackSolver`, which itself gives the counters
   of the baseline (7.4). magic_square is the exception that 7.4 expects: its unseeded `RANDOM_VALUE` changes the tree,
   and only its solution count is the same.
5. **Add the implication trail** (3.3, 3.4). The arrays `itrail`, `itrail_top`, `itrail_last` and the first row of each level. The
   status `SOLVER_ITRAIL_FULL`, with the array doubled when full. The write-back of `lcg_algorithm`, the
   decisions and the objective bound write the rows, and a backtrack pops them. The search still uses the parked
   alternatives.
   *Check:* a debug function replays `itrail` from the root and compares the result with `state` at each node.
   The counters stay the same as in step 4. Measure the drop in nodes per second.
   *Done on 2026-11-06:* `nucs/solvers/lcg/implication_trail.py` holds the rows, `itrail_push`, `itrail_pop`,
   `itrail_root` and the replay check `itrail_check`. The level of a row is `choicepoint_top`, so a ternary
   decision has an empty first level, and `level_start` has one cell for each row of the stack of choice points.
   (On 2026-11-07, `level_start` became the column `CHOICEPOINT_ITRAIL_MARK` of the stack of choice points, and
   `ITRAIL_LEVEL` became `ITRAIL_CHOICEPOINT`, so that the code has one name for a level; the names of the two trails
   became `utrail_*` and `itrail_*`.)
   `lcg_algorithm` writes the rows in `update_domains_with_reasons`, a copy of `update_domains`. The decision rows are
   written after `branch`, which does not change. `LcgSolver` has its own copy of `backtrack`, which pops the rows and
   gives the parked alternative `REASON_DECISION` and the objective bound `REASON_ROOT`. Two changes to
   `TreeSearchSolver`: `_backtrack` is abstract (each solver gives its own), and the hook `_record_root` runs after
   each return to the root and after the objective bound at the root. `LcgSolver` grows `itrail` itself, in
   `_run_search_loop`: no propagation step has a fixed number of rows, so `lcg_algorithm` checks the room before each
   propagator call (2 × arity, plus 2 for the next decision or backtrack), returns `PROBLEM_ITRAIL_FULL` with the
   propagator still in the queue, and the next call continues the propagation. `LcgSolver(debug=True)` runs the replay
   check at each node. The tests run it on the five cases of the step-4 test, on growth of the implication trail and of
   the stack, and on a hand-built implication trail with one mutation for each rule.
   The debug check found a bug at once: `inverse` made a domain larger instead of failing (fixed in the same change;
   see the CHANGELOG). The fix changes the trees of tsp (35,269 choices instead of 45,208) and quasigroup (301 instead
   of 201), for `BacktrackSolver` too. Thus these two baselines of 7.4 are now those of the fixed build. Without the
   fix, both solvers still give the baseline counters.
   On the 22 examples, every counter of `LcgSolver` is the same as with `BacktrackSolver` (magic_square excepted, 7.4).
   Nodes per second, `LcgSolver` against `BacktrackSolver` on the same build, median of 7 runs in alternate order with
   a random padding of the environment: tsp 271 / 267 ms (1.015), langford 252 / 250 ms (1.008), golomb (BC) 256 /
   252 ms (1.016), all with the same trees. The drop is under 2%, below the 5% floor of `design/benchmarking.md`.
6. **Add the decisions as literals** (4.2). Each level has one literal and one choice point. An interior `EQ` uses
   two levels, with the rules of 4.2. The alternatives stay parked.
   *Check:* the solution counts and the optima are the same as with `BacktrackSolver`.
   *Done on 2026-11-07:* `nucs/solvers/lcg/decisions.py` holds `decision_literal` (the map of 4.2), `decide`
   (one literal on a new choice point, which parks the negation of the literal) and `take_pending_lit`. The second
   literal of an interior `EQ` waits in the array `pending_lit` of `LcgSolver`, which survives the returns of the
   compiled loop to Python: `decision_literal` writes it, `take_pending_lit` reads it, and a backtrack and a return
   to the root clear it. `branch` does not change: only
   `BacktrackSolver` uses it now. The order is `[x <= v]` first (4.2), not the order of the first version of 4.2.
   `STATS_IDX_SOLVER_CHOICE_NB` counts the decision literals. On the 22 examples, the answers are the same as with
   `BacktrackSolver`, and every counter is the same on the 20 examples that make no interior `EQ` decision.
   magic_square (unseeded `RANDOM_VALUE`) and tsp (`MIN_COST`) make such decisions. On tsp (gr17), the optimum and
   the 53 improving solutions are the same, with 45,563 choices instead of 35,269, 45,563 backtracks instead of
   54,978 (each choice is now binary), 45,509 failures instead of 54,924 (a failure of `[x <= v]` also refutes the
   values below `v`), and 1% more propagator calls.
7. **Add the explanations** (4.3). The signature `SIGN_EXPLAIN`, and the optional `explain` argument of
   `register_propagator`. `explain_naive`, and the rebuild of the bounds at `REASON_POS` from the chains.
   `LcgSolver` takes no custom consistency algorithm (true since step 4). It accepts the Tier B propagators (Part 2): the debug mode
   and the tests call them on a scratch copy of the block, with the trailed prefix at zero.
   *Check:* the brute-force explanation test of 7.2, run on `explain_naive` for every propagator. The debug mode of
   7.3.
   *Done on 2026-11-12:* `SIGN_EXPLAIN`, `EXPLAIN_FCTS`, `call_explain` and the parameter `explain_fct` of
   `register_propagator` are in `nucs/propagators/propagators.py`; `explain_naive` is in
   `nucs/propagators/explanations.py`, because no module outside `nucs/solvers/lcg/` can import the LCG code.
   `nucs/solvers/lcg/explanations.py` holds `bound_at` (the bound at a row, from the chains), `explain_propagator`
   (the bounds at `REASON_POS`, then the call of `explain`), `explanation_literals` and the debug check
   `check_explanations`. Four points are different from 4.3 and 7.3:
   - `explain_naive` writes the two bounds of each variable, and `explanation_literals` removes the literals that are
     true at the root, for each explain function. Thus `SIGN_EXPLAIN` needs no root domains.
   - `lcg_algorithm` writes the propagator that failed into `failed_propagator` (4.1; `pending_conflict` since the
     simplification after step 10), so that the debug mode can check the explanation of each failure. The step adds
     no other work to the propagation loop.
   - A propagator can have a variable twice: in magic_sequence, `count_eq` has `x[i]` in its list and as its
     count. The two copies are one variable, so the check intersects the copies after each call and enumerates only
     the tuples in which the copies are equal. Without this, the debug mode reported a correct explanation as
     suspicious on magic_sequence(16). Each row also records the index of the copy that the call narrowed
     (`ITRAIL_REASON_VAR_IDX`, 3.4), and `explain` gets this index; the debug mode checks that it names the variable of
     the row.
     **Fixed in the engine of both solvers (2026-11-12, #210 and #211 on `main`):** the write-back did not intersect
     the copies, and the triggers registered the watcher of the first copy only. When the propagator narrowed the
     copies to bounds with an empty intersection, it did not fail, and a wrong solution could come out (`count_eq`
     on `[x0, x1, x2, x1]`, x0 = 0, x1 in [0, 1], x2 = 1 gave (0, 0, 1)). Now `Problem.init` marks these propagators
     (`INFO_COPIES` of `propagator_infos`, since #213), their write-back intersects the copies and fails on an empty
     intersection (`update_domains_of_copies`; in `lcg_algorithm`, `update_domains_of_copies_with_reasons`, which
     writes the rows),
     and a variable wakes the propagator on the watchers of all its copies. A write-back of copies can fail after
     it wrote rows, so `failed_propagator` also holds the position of the call (`FAILED_POS`, now `CONFLICT_POS`),
     and the failure is explained with the bounds at that position.
   - The debug mode checks two literals for each row: the literal of the row, and the weakest literal that the row
     sets (the analysis can ask for it). It stops the search at an explanation that is wrong or not true at
     `REASON_POS`, and also at a suspicious one: in the tests, a suspicious explanation must be looked at.
   The brute-force test of 7.2 is in `PropagatorTest.assert_sound_against_brute_force`, so it runs in the 13 test
   files that use this helper; the 15 other brute-force tests have their own loops, and do not check the
   explanations yet. With `explain_naive`, this is not a gap: the naive explanation is correct when the propagator is
   sound, and these tests check that. Step 15 gives each exact explanation its own brute-force test. The helper also
   calls the propagator on a sub-box of the test box: on the test box,
   the first call reads the root box, and any explanation is then correct. With an explain function that writes
   nothing, 17 of the 86 brute-force tests fail. The debug mode runs in each test of `LcgSolver` with
   `debug=True`, and on magic_sequence(16) for the Tier B state of `count_eq`. The counters do not change.

#### Phase 2 — Learn the clauses (stage 1)

8. **Run the 1UIP analysis in shadow mode** (4.5): the first-row lookup, the merge of literals on the same bound,
   the case with no literal of the current level, and an explicit stack instead of recursion. The classical search
   calls the analysis at each failure, but does not use its result.
   *Check:* the hand-built trail of 1.11 gives `[v <= 0]` at level 0. On small models, each clause that the shadow
   analysis learns is valid against the solutions that brute force finds. In shadow mode, a clause can be checked
   while it has no effect on the search, so an error in the analysis shows before it can remove a solution.
   *Done on 2026-11-15:* `nucs/solvers/lcg/conflict_analysis.py` holds `analyze_conflict`, with `first_row` (the
   first-row lookup), `mark_literal` (the merge, and the drop of the literals whose first row has level 0 or
   `REASON_ROOT`) and `explain_and_mark`. `run_search_loop` calls it after each failure of a propagator, and the search
   does not use the clause. `LcgSolver(debug=True)` logs the clauses, with the number of solutions found when each
   one was learned (`learned_clauses`). Four points are different from 4.5 and from this step:
   - No stack of literals to explain, and no recursion. The marks are flat arrays (`MARK_ROW` and `MARK_VALUE` for
     each bound), and the walk follows the implication trail down, so the order of the trail is the order of the
     work. The only stack is the list of the marked bounds, which the analysis reads at the end and then clears.
   - Until step 10, a backtrack writes the parked alternative as a `REASON_DECISION` row on a level that already has
     a decision. Such a row has no explanation, so the analysis keeps its literal. The clause then has more than one
     literal of the level of the conflict: it is valid, but it asserts nothing (assertion level -1). On queens 8
     (enumeration), 176 of the 304 clauses assert a literal; on random problems with domains of 4 values, 15 of 550,
     because most conflicts come just after an alternative. Step 10 removes the alternatives, and this case with them.
   - An alternative at choice point 0 is a row of level 0, so the analysis drops it as a root fact. The clause is
     then valid for the solutions that the search has not found yet, which is the rule of the clause test of 7.2.
   - The analysis asks `explain` for the marked literal, which can be weaker than the literal of the row (4.3).
   *Check:* the hand-built trail of 1.11 gives `[v <= 0]` at level 0, and the search of 1.11 learns it as its first
   clause (at level 5, because the search splits `y` four times). Hand-built trails check each rule. On queens 6
   (enumeration), queens 10 (first solution, with dom/wdeg, last-conflict and restarts), golomb 5 (optimization in
   both modes, and with interior `EQ` decisions) and 100 random problems with copies, each clause keeps the solutions
   that it must keep. Each of six broken analyses (no first-row lookup, no merge test, `REASON_ROOT` kept, a UIP
   despite a kept decision, explanations cut to one literal, the UIP not negated) fails these tests. Check such a
   break with an empty Numba cache: `run_search_loop` is cached on the date of `lcg_solver.py`, so a change to
   `conflict_analysis.py` alone does not reach it, and the solver-level tests then test the old analysis. The
   counters of `BacktrackSolver`, `LcgSolver` and `LcgSolver(debug=True)` do not change.
   *Cost:* the analysis makes `LcgSolver` 3.5 to 4.1 times slower than at step 7, with the same trees (median of 7
   runs in alternate order with a random padding of the environment; the control `BacktrackSolver` moved by 0.1%):
   tsp gr17 302 / 1,225 ms, langford (3, 12) 267 / 933 ms, golomb 9 (BC) 43 / 151 ms. The count of the work, without
   the JIT, on langford (3, 9): a conflict asks for 51 explanations of rows of 11 variables on average, so it makes
   1,126 calls of `bound_at` (847 chain steps) and 1,040 first-row lookups (1,838 chain steps). The chains are short
   (1 to 2 steps for each lookup): the cost is the number of literals of the naive explanations, not the length of the
   chains. The scratch copy of 4.3 would remove only the `bound_at` part, and the exact explanations of stage 2 come
   after gate 1. Gate 1 (step 14) asks for at least half of the current nodes per second with the naive explanations,
   so measure the analysis again after step 10, which changes the trees, before that gate.
9. **Add the clause store** (3.5, 4.4). The arrays `clause_lits`, `clause_start`, `clause_info`, `watch_head`,
   `watches` and `unit_lits`. The status `SOLVER_CLAUSES_FULL`. The clause queue, which `lcg_algorithm` empties
   before it pops the next propagator. The `REASON_CLAUSE` rows, and the explanation of a row that a clause set.
   *Check:* unit tests on clauses that the test adds by hand. In shadow mode, the learned clauses are stored and
   propagated, but the search still backtracks in the classical way.
   *Done on 2026-11-15:* `nucs/solvers/lcg/clause_store.py` holds the store, `propagate_clauses`, `attach_clause`
   and `apply_units`. `lcg_algorithm` propagates the clauses before it pops each propagator. A clause that fails is a
   conflict: `failed_propagator` gets a third cell, `FAILED_CLAUSE` (now a conflict of kind `CONFLICT_CLAUSE`). The
   analysis explains a failed clause and a `REASON_CLAUSE` row by the negations of the other literals of the clause
   (`explain_clause_and_mark`). The search still backtracks in the classical way, so the solutions and the optima are those of `BacktrackSolver`, and the
   clauses remove nodes: on ais 9 (enumeration), 609 choices instead of 972; on golomb 8 (`OPTIM_RESET`), 582
   instead of 633. With no reset to the root, the clauses seldom apply again: queens 9, langford (3, 10),
   magic_sequence 20 and golomb 8 (`OPTIM_PRUNE`) keep the choices of `BacktrackSolver`. Two causes: the naive clauses
   are long, and the classical backtrack loses implications. A clause asserts its literal at the current level `k`,
   while its other literals can be false since a lower level `j`. After a backtrack to a level between `j` and `k`,
   the clause is unit again, but no row comes on the bound of its false watch, so no watch fires (the "missed lower
   implications" of chronological backtracking). This loses pruning, never a solution: when the last free literal
   becomes false, its watch fires and finds the conflict. Step 10 asserts at the assertion level, and the case goes
   away. Points different from 3.5,
   4.4 and 4.7:
   - **No separate clause queue.** The implication trail is the queue: each row is a bound that changed, and
     `clause_head` is the first row whose watches the propagation has not visited, as the propagation head of a SAT
     solver. Thus the rows of the decisions, of a backtrack and of the root are in the queue with no extra work. A
     backtrack moves the head down to the top of the trail.
   - **A watch is `[VALUE, NEXT]`.** Clause `c` owns the watches `2c` and `2c + 1`, which watch its literals 0 and
     1, so a watch needs no `CLAUSE` column: the clause is `watch >> 1`.
   - **No `clause_info` yet.** The LBD, the activity bucket and the deleted flag serve steps 12 and 21; each comes
     with its step.
   - **A new clause gets its watches after the backtrack** (`attach_clause`), at the choice point where the search
     resumes, not at the conflict. There it watches two literals that are not false, or the false ones that became
     false last, and it sets its literal when it is unit. When all its literals are false there, the choice point
     violates the clause, and the search backtracks again: it can happen when the conflict was below the current
     level.
   - **The unit clauses are applied again at each choice point that a backtrack resumes**, with `REASON_ROOT`, as the
     objective bound is, and at each reset to the root (4.7). A choice point where one is false is popped. Thus a
     backtrack writes up to `ITRAIL_STEP_ROW_NB` = 3 rows (the alternative, the objective, and the literal of the new
     clause or the new unit clause) and one row for each older unit clause; the reserve of the implication trail
     and the headroom of the undo trail grow with the number of unit clauses.
   - **The empty clause ends the search**: no solution is left.
   - **A new search empties the store** (the hook `_start_search` of `TreeSearchSolver`). A clause is valid only in
     the search that learned it: during an enumeration it can remove the solutions found before it, and during an
     optimization the solutions that are not better than the best one.
   *Check:* `tests/solvers/lcg/test_clause_store.py` tests the watches, the propagation, the stop and restart on a
   full implication trail, the reset that applies the unit clauses, and a new search; three hand-built trails of
   `test_conflict_analysis.py` test the explanation of the clauses. Each of six broken versions fails the tests, with
   an empty Numba cache: asserting with two free literals, asserting the negation, an empty explanation of a clause
   row, a store kept between searches, no move of the head on a backtrack, and no unit clause at the root. The
   brute-force tests have little power against a clause that is too strong: with naive explanations, a clause names
   the bounds of most variables, and few solutions satisfy the rest of the nogood. An empty explanation of each
   clause row gave no invalid clause on ais 7 and 8, queens 7, and 300 random problems; only the hand-built trails
   catch it. `BacktrackSolver` keeps all its counters.
   *Cost:* against step 8, with the same protocol (median of 7 runs in alternate order, random padding of the
   environment; the control `BacktrackSolver` moved by at most 0.8%): tsp gr17 1,256 / 5,505 ms (4.38 times, with
   46,836 choices instead of 45,563: last-conflict is adaptive, and the clauses change the order of its decisions),
   langford (3, 12) 955 / 2,650 ms (2.78 times, the same 18,632 choices), golomb 9 (BC) 154 / 180 ms (1.16 times,
   2,957 choices instead of 3,331). The cause is the size of the store: each conflict adds a clause of about 53
   literals (the naive explanations name almost every bound), and no clause is deleted. After langford, the store
   holds 18,630 clauses on 72 bounds, so each list has about 500 watches on average, and each row of the trail walks
   the whole list of its bound. The two unit clauses cost nothing. The reduction of 6.4 (step 21) and the exact
   explanations of stage 2, which give shorter clauses, are the answers; the measurement shows the need of 6.4
   before gate 1.
10. **Add the backjumps** (4.6). This step changes the search. The learned clause replaces the parked alternatives,
    with the mark at index `L`. An empty clause means that there is no (more) solution.
    *Check:* the solution counts and the optima are the same as with `BacktrackSolver`, with the JIT on and with the
    JIT off. The learned clauses are valid.
    *Done on 2026-11-15:* `learn_and_backjump` (`nucs/solvers/lcg/lcg_solver.py`) analyzes a conflict, stores the
    clause, jumps back to its assertion level (`backjump`), applies the bound of the objective again there, with
    `REASON_ROOT`, and sets the asserting literal: with `REASON_ROOT` at level 0 for a unit clause, with
    `REASON_CLAUSE` through `attach_clause` for a longer one. A conflict is a small array `[KIND, DATA, VALUE, POS]`:
    a propagator, a clause, a literal, or the decisions of the path (`CONFLICT_*`, `analyze_conflict`). The check of
    this step needs enumeration and optimization, and the parked alternatives that these used are gone. Thus the
    enumeration and the optimization of step 11 are in this step:
    - **Enumeration.** After a solution, the nogood is the set of the decisions of the path. Its negation blocks the
      path and asserts the negation of the last decision one level up.
    - **Optimization.** After a solution, the nogood is `[obj >= best]` (when minimizing), and the bound is applied
      again after each backjump. The analysis starts from the *reason* of this literal, not from the literal: one
      literal at its level is its own UIP, so the clause would be the bound itself, a unit clause, and the search
      would jump back to the root after each solution, as `OPTIM_RESET` does. The first version did so: tsp gr17 made
      147,988 choices instead of 46,836, in 9.4 times the time. `OPTIM_RESET` stays as it is: a return to the root
      keeps the clauses, as a restart does.
    - The restarts of step 11 were done at step 9: `_record_root` builds the implication trail again and applies the
      unit clauses.
    Other points:
    - A dead end where no search can claim a variable blocks the path of its decisions.
    - An analysis that meets a wrong explanation gives no clause: the debug mode stops; else the search learns the
      nogood of the decisions, which is always valid.
    - A conflict whose clause has no room in the store waits in `pending_conflict`, and the search grows the store and
      continues it.
    - A unit clause now asserts at level 0, where no backjump undoes it, so a backjump does not apply the unit clauses
      again: `ITRAIL_STEP_ROW_NB` goes back to 2 (the bound of the objective and the asserting literal), and the
      reserves no longer grow with the unit clauses.
    - `decide` still parks the negation of the decision on its choice point; nothing reads it. (Removed by the
      simplification below.)
    *Check:* the solutions (in any order) and the optima are those of `BacktrackSolver` on the tests of `LcgSolver`, on
    100 random problems of several small constraints (enumeration, and minimization in both modes) against brute force,
    and on queens 9, ais 9, langford (3, 10), magic_sequence 20 and golomb 8. Each solution that `optimize` yields
    improves on the previous one. Each of four broken versions fails the tests, with an empty Numba cache: no bound of
    the objective after a backjump, a nogood of the decisions without the last one, an objective nogood off by one, and
    a pending conflict that is not resumed.
    *Cost and tree:* against step 9 (median of 7 runs in alternate order, random padding of the environment; the
    control `BacktrackSolver` moved by at most 0.2%): tsp gr17 5,373 / 5,266 ms (0.98; 48,034 choices instead of
    46,836), langford (3, 12) 2,605 / 2,634 ms (1.01; the same 18,632 choices), golomb 9 (BC) 177 / 162 ms (0.92;
    2,732 choices instead of 2,957). With the naive explanations, each backjump goes back one level only: 380 of 380
    on langford (3, 9), 616 of 616 on ais 9, 82 of 82 on golomb 7. A naive explanation names the bounds of all the
    variables of the propagator, and one of them always changed at the level just below. Thus the tree gets smaller
    only through the clauses that the store propagates. The long backjumps of 1.11 need short explanations: gate 1
    can show a smaller tree only on the instances where the propagation of the clauses prunes, and the exact
    explanations of stage 2 are what makes the jumps longer.
    *Simplified on 2026-11-16:* `decide` parks no alternative: an LCG choice point holds only the marks of the two
    trails. `lcg_algorithm` writes the conflict of a failure into `pending_conflict` (`set_conflict`), so
    `failed_propagator` and its `FAILED_*` cells are gone.
11. **Add enumeration, optimization and restarts** (4.7). Enumeration: the blocking nogoods. Optimization: the
    objective bound is applied again after each backjump. Restarts: `itrail` is reset, and `unit_lits` is applied
    again after each `_reset_to_root`.
    *Check:* the clause test of 7.2, with its three cases. The examples with restarts.
    *Done with steps 9 and 10 (2026-11-15):* the restarts at step 9, the enumeration and the optimization at step 10,
    because the check of step 10 needs them. The clause test of 7.2 runs its three cases since step 8, and the tests of
    `LcgSolver` run a search with restarts (quasigroup, Luby, with dom/wdeg and last-conflict) since step 4.
12. **Add the statistics.** The conflicts, the mean length of the learned clauses, the mean LBD, and, for each
    propagator, the number of rows that the analysis explains.
    *Done on 2026-11-20:* the counters are in an array of their own, `LcgSolver.lcg_statistics` (`STATS_LCG_*` in
    `nucs/statistics.py`), so that the array of `BacktrackSolver` and its propagation loop do not change.
    `get_statistics_as_dictionary` adds them to those of `TreeSearchSolver`:
    - `LCG_CONFLICT_NB`: the conflicts that the analysis turned into a clause, the nogoods of the solutions included;
    - `LCG_LEARNED_LIT_NB` and `LCG_LEARNED_LBD_SUM`: totals, not means, because the dictionary holds integers. The
      means are these totals divided by `LCG_CONFLICT_NB`;
    - `LCG_BACKJUMP_LEVEL_NB`: the levels that the backjumps removed, from the level of the search: chronological
      backtracking would remove 1 for each conflict. The design did not ask for it; it measures the finding of
      step 10;
    - `LCG_PROPAGATOR_EXPLANATION_NB`, then `LCG_PROPAGATOR_EXPLANATION_NB_<ALGORITHM>`: the explanations that the
      analysis asked of the propagators, by algorithm and not by propagator, as the filtering counters do;
      `LCG_CLAUSE_EXPLANATION_NB`: those that it asked of the learned clauses. They measure the work of the
      analysis, so they include an analysis that gives no asserting clause and starts again on the decisions.
    The analysis computes the LBD when it builds an asserting clause, with one stamp for each level
    (`level_stamps`). The cell of level 0 holds the last stamp, because no clause has a literal of level 0, and
    `_grow_choicepoints` makes the stamps grow with the stack of the choice points. The empty clause counts as a
    conflict with an LBD of 0. The user documentation of these labels comes with step 25.
    *Check:* the LBD of each case of the analysis tests, with a new case of 3 literals on 2 levels; on queens 6, the
    counters against the log of the debug mode, with exact values. A broken LBD (one level for each literal), a
    stamp that does not change, and stamps that do not grow with the stack fail the tests.
    *Cost and tree:* against #225 (median of 5 runs in alternate order, random padding of the environment): tsp gr17
    1.012, langford (3, 12) 1.006, golomb 10 (BC) 1.003, with the same choices; the control `BacktrackSolver` 0.997 to
    1.000. All under the 5% floor.
    *What they show:* with the naive explanations, the learned clauses are long and the jumps are short:

    | instance | choices | conflicts | mean length | mean LBD | mean jump | explanations, most asked first |
    |---|---|---|---|---|---|---|
    | tsp gr17 | 48,034 | 47,174 | 58.4 | 13.05 | 1.02 | `element_eq` 1.47M, `sum_eq` 834k, `circuit_chains` 280k |
    | langford (3, 12) | 18,632 | 18,633 | 52.5 | 4.64 | 1.00 | `add_c_eq` 727k, `alldifferent` 418k |
    | golomb 10 (BC) | 16,816 | 16,749 | 76.9 | 4.85 | 1.00 | `sum_eq` 1.54M, `alldifferent` 277k |

    The analysis explains about one row of a clause for each conflict. The algorithms with the most explanations are
    the first candidates for the exact explanations of stage 2 (step 15).
13. **Make the mode available in FlatZinc.** An option of `fzn-nucs` selects `LcgSolver`. Run the differential tests
    against Gecode and Chuffed on small random instances (7.2).
    *Done on 2026-11-25:* `fzn-nucs --lcg` (declared in `nucs.msc`, so `minizinc --solver nucs --lcg` works) and the
    parameter `lcg` of `nucs.fzn.runner.run` select `LcgSolver`; the annotated search, `-f` and the restart options do
    not change. `tests/fzn/test_differential.py` makes small random MiniZinc models: 4 or 5 variables with one small
    domain, 2 to 4 constraints of 11 kinds (linear, reified, arithmetic, `all_different`, `element`, the counts,
    `table`, `lex_lesseq`/`increasing`/`value_precede`, `disjunctive`/`cumulative`, `regular`, and `circuit`,
    `subcircuit` or `inverse` on variables of their own), a random search annotation (7 kinds, one with Luby restarts)
    and, in one case of three, a linear objective. For each model, NuCS with and without `--lcg` must give the set of
    solutions, or the optimum, of each reference solver; the NuCS output goes through the output model of MiniZinc, so
    the variables that the compilation fixed count. `LcgSolver` in debug mode must also give the solution count, or the
    optimum, of `BacktrackSolver` on the same FlatZinc: this count is on all the variables, so a solution found twice is
    an error. The reference solvers get the model without its restart annotation (Gecode does not end an enumeration
    that restarts). When they disagree, or when no answer can be trusted (no solver accepts the model, or Chuffed alone
    does), the seed is skipped, before NuCS runs: Chuffed 0.13.2 is wrong on some models, most of them with a `div` or a
    `mod`, and rejects a `div` or a `mod` on a variable whose sign is not fixed; the Gecode of the MiniZinc 2.10.1
    bundle of the CI rejected two models that Gecode 6.4.0 solves. With `s = t`, Gecode accepts t in `value_precede` and
    the decomposition of MiniZinc does not, so the models use two values. The test runs 40 seeds (8 without the JIT); a
    wider sweep calls `_assert_agrees_with_the_references` on more seeds. Each NuCS run has a budget of 60 s, so a
    search that does not end fails its seed.
    *Results:* on 5,000 seeds, **no wrong answer of `LcgSolver`**, with the debug mode on each seed; 30 seeds skipped
    (Chuffed). The sweeps found two bugs of NuCS, both on `main` and in both solvers, and fixed there: `value_precede`
    declared entailment while a position before the fixed s could still be t (#227, 7 of 2,000 seeds; one seed showed
    it with LCG only, because the LCG tree reaches the wrong entailment another way), and a FlatZinc model with no
    variable stopped with a Numba typing error (#228, 1 of 5,000). They come to `lcg` with the next merge of `main`.
    *Check:* a too-strong clause (the last literal of each learned clause dropped) fails seed 36 of the test and 49 of
    400 seeds of a sweep; the debug mode alone does not find it, because it checks the explanations and the trail, not
    the clauses.
14. **Gate 1** (7.1).
    *Done* (2026-12-01, at 618248c2): the 16 medium instances, 120 s, four arms in the order `BacktrackSolver`, LCG,
    LCG `-f`, `BacktrackSolver` `-f`, after a run that warms the Numba cache. The files are
    `results_medium_nucs_618248c2{,_lcg,_flcg,_f}.csv` and `stats_medium_nucs_618248c2{,_lcg,_flcg,_f}.json`.
    *Node rate:* **fails**. The choices per second of LCG are 0.03 to 0.77 of those of `BacktrackSolver`, with a median
    of about 0.2 (tdtsp 0.03, gbac 0.05, community 0.06, mcm 0.06).
    *Trees, on the instances that both runs solve:* filters has the same tree (44 choices; 35 with `-f`). With `-f`,
    LCG proves tdtsp in 149,694 choices instead of 2,450,315 (40 s instead of 85 s of wall time). In the annotated arm,
    `BacktrackSolver` proves tdtsp and atp-stage2, and LCG does not.
    *sdn-chain* (the question of 7.1): in the annotated arm, LCG proves the optimum 12 in 6.5 s (735,761 choices, 3,049
    conflicts). `BacktrackSolver`, Gecode and Choco find no solution in 120 s; Chuffed with the annotations needs 80,212
    nodes and 1,093 failures. Thus the naive explanations give a smaller tree on sdn-chain. The conflicts are 2.8 times
    those of Chuffed, so the two levels of an `EQ` decision (question 3 of 8.2) show no problem. With `-f`, LCG does
    not solve sdn-chain.
    *Best objective, on the other instances:* in the annotated arm, LCG is better on 2 (nside, sdn-chain), worse on 6,
    and the same on 8. With `-f`, LCG is better on 7 (atp-stage2, community, gbac, kitchen, saeling, surface-based-tsp,
    tdtsp), worse on 4 (mcm, nside, rect-euler, spot5 by 0.5%), and the same on 5. On surface-based-tsp, LCG `-f`
    finds 9,250, the first solution of NuCS on this instance. The restarts help LCG: a new path lets the clauses apply
    again, while the annotated order goes down the same path.
    *Cause of the low node rate:* the learned clauses are long. The mean length is 4,818 literals on community (97% of
    the explanations from `EQ_REIF`), 4,078 on nside (34,734 with `-f`; `MUL_EQ` first), 925 on gbac, 620 on
    sdn-chain, and 597 on spot5 with a mean LBD of 573: such a clause is almost the nogood of the decisions, it seldom
    propagates, and its backjump goes back one level. The clauses are shorter than 100 literals on atp-stage2,
    filters, gcc-benchmark, rect-euler, saeling and tdtsp.
    *Decision* (Yan, 2026-12-01): stage 2 starts, because exact explanations make the clauses shorter, and the long
    clauses are the cause of the low node rate. Step 15 uses the order that the counters of the gate give.
    *Trap:* on tdtsp with `-f`, `SOLVER_ELAPSED_TIME_MS` is much less than the wall time in both solvers (29 s for
    85 s; 3.8 s for 40 s), as in the `-f` run of September. Use the wall time there.

#### Phase 3 — Exact explanations (stage 2)

15. **Write one `explain` function for each propagator, in the order that gate 1 gives.** First the reified
    comparisons: `EQ_C_IMP`, `LEQ_C_IMP`, `EQ_C_REIF`, `LEQ_C_REIF`, `NEQ_C_IMP`, and `EQ_REIF` (not in the Part 5
    table: 97% of the explanations of community). Then the linear group, with both bounds of each term for
    `LINEAR_EQ_C` (5.2): `LINEAR_EQ_C` is among the three propagators that explain the most on 13 of the 16 instances.
    Then `MUL_EQ` (nside, mcm, gbac). Then `REGULAR` (measure the fallback on nonogram first), `ELEMENT_L_EQ`,
    `RELATION`, `LINEAR_NEQ_C` and the rest of the table. Each function has its own brute-force test and its own
    measurement of the clause length. The count of explained rows from step 12 can change the order: a propagator that
    runs often but seldom sets a literal that the analysis visits gains little from an exact explanation.
    *Done, the reified comparisons* (2026-12-01): `explain_eq_c_reif`, `explain_neq_c_reif`, `explain_eq_reif`,
    `explain_neq_reif` and `explain_leq_c_reif`, with one to five literals (5.1). Each half reification uses the
    function of its full reification, because it makes a part of the same inferences. The helpers
    `explain_reified_eq_c` and `explain_reified_eq`, in the modules of `EQ_C_REIF` and `EQ_REIF`, take the literal
    of b that means the equality, so `NEQ` is `EQ` with b inverted and imports the helper. `LEQ_C_IMP` is
    `b -> x <= y + c`, not the `b -> x <= c` of 5.1.
    *Check:* `PropagatorTest.assert_explanations_against_brute_force` calls the propagator on each sub-box of a small
    root box, also on those where b is 0 (the one sub-box of `assert_sound_against_brute_force` always fixes b to 1),
    and checks each explanation against the solutions of the root box. `assert_explain` holds each rule to its rows,
    so an explanation that is too long fails too. Seven mutants (a literal dropped, a literal too weak) fail both.
    *Measure* (30 s for each run, LCG, annotated and `-f`, against 07fdf8f1, alternate order): on sdn-chain
    (annotated), 107,717 choices and 737 conflicts instead of 735,761 and 3,049, and the optimum in 0.6 s instead of
    3.2 s (mean LBD 20 instead of 40). Elsewhere, the mean clause length almost does not change (community 4,816 to
    4,803; spot5 597 to 597; kitchen 242 to 242), and on rect-euler it goes from 35 to 60, on a different tree.
    *Finding:* the count of explanations of step 12 does not give the right order. A temporary counter of the
    literals of the explanations, for each algorithm, shows that `LINEAR_EQ_C` gives 97% of the literals on
    community (`EQ_REIF` 2%, for 97% of the explanations), 99% on spot5 and 97% on kitchen: one explanation of a
    linear objective has thousands of literals. Thus the linear group comes next, and the order of the rest of the
    table must come from the literals, not from the explanations.
    *Done, the linear group* (2026-12-01): `explain_linear`, in `linear_leq_c_propagator.py`, explains `LINEAR_LEQ_C`,
    `LINEAR_GEQ_C`, `LINEAR_EQ_C`, `SUM_LEQ_C`, `SUM_GEQ_C`, `SUM_EQ_C` and `SUM_EQ` with the rule of 5.2, one bound
    of each other term, without lifting. A `LINEAR_TERMS_*` constant tells how to read the factors and the constant.
    For an equality, the side that bounds the variable in the direction of the literal gives the explanation; for a
    failure, the side that the bounds violate. For the loop of `LINEAR_EQ_C`, the design gave two options; this is a
    third one: the function computes the bound that the side gives from the bounds that the call read, and uses the
    one-bound rule only when this bound forces the literal (or when the side fails). Else the loop used a bound that
    the call changed, and the function falls back to the naive explanation. On the small boxes of the tests, with
    factors 2 and 3, 17% of the explanations of `LINEAR_EQ_C` fall back.
    *Check:* the brute-force test on each sub-box and the rows of each rule, for the seven propagators. Seven mutants
    fail them, also the one that removes the fallback. A first version of the test was not run at all: its methods
    were added below a module function of the test file, so they were nested in that function. Count the collected
    tests after a change of this kind.
    *Measure* (30 s for each run, LCG, annotated and `-f`, against 663d5681, alternate order), the mean clause length,
    then the choices per second:

    | instance | length, annotated | length, `-f` | choices per second |
    |---|---|---|---|
    | kitchen | 242 to 33 | 280 to 39 | 1.67x, 1.50x |
    | community | 4,803 to 2,471 | 4,622 to 2,285 | 2.09x, 2.01x |
    | gbac | 924 to 409 | 937 to 420 | 1.23x, 1.55x |
    | atp-stage2 | 26 to 20 | 28 to 20 | **13.2x**, 3.01x |
    | saeling | 26 to 25 | 94 to 42 | 0.23x, 1.28x |
    | rect-euler | 60 to 48 | 60 to 42 | 0.81x, 1.82x |
    | tdtsp | 96 to 80 | 135 to 104 | 1.05x, 1.14x |
    | spot5 | 598 to 590 | 304 to 278 | 1.52x, 1.48x |

    atp-stage2 (annotated) reaches 7,986,771 instead of 8,063,950 (the optimum is 7,985,080); tdtsp `-f` proves its
    optimum in 29 s; saeling (annotated) finds a solution (187), which no annotated LCG run found before; community
    is better in both arms. On saeling, the lower node rate of the annotated arm comes with the first solution: the
    search is probably in another part of the tree. On spot5, the length does not change and the LBD (575) is almost the
    length: its clauses are almost the nogoods of the decisions.
    *The order after the linear group* (the temporary counter of the literals, 20 s, the 16 medium instances, both
    arms). The propagator that gives the most literals, by instance:

    | propagator | instances, share of the literals |
    |---|---|
    | `ELEMENT_L_EQ`, `ELEMENT_L_EQ_C`, `ELEMENT_EQ` | surface-based-tsp 93-97%, tdtsp 66-74%, orthorio 65-70%, sdn-chain `-f` 99%, mcm 12% |
    | `GCC` | gcc-benchmark 95-99%, mcm 34-35% |
    | `MAX_EQ` | nside `-f` 96% (1,771 literals for each clause), filters 21-28%, rect-euler `-f` 18%, gbac 4-5% |
    | `MUL_EQ` | mcm 24-35%, gbac 4-7% |
    | `LINEAR_EQ_C`, an objective | community 95-96%, spot5 98-99%, kitchen 88-89%, gbac 52-66%: only lifting (5.2) can make these explanations shorter |
    | `BIN_PACKING_LOAD`, `REGULAR`, `DISJUNCTIVE`, `ALLDIFFERENT` | gbac 23-32%; nonogram 100%; atp-stage2 15-44%; orthorio 21-25% |

    Thus step 15 continues with the element group, then `GCC`, `MAX_EQ` and `MUL_EQ`; lifting of the linear
    explanations comes after, with a measurement on community and spot5.
    *Done, the element group* (2026-12-01): `explain_element`, in `element_l_eq_propagator.py`, explains
    `ELEMENT_L_EQ`, `ELEMENT_L_EQ_C` and `ELEMENT_EQ` (5.3) from the bounds that the call read. An index j of the range
    of i is cut when l_j and v have no common value: `[l_j >= v_max + 1]` and `[v <= v_max]`, or `[l_j <= v_min - 1]`
    and `[v >= v_min]`; for a constant list, only the literal of v, at the weakest value that all the cut indices
    allow. A bound of i: the bound of i that the cut starts from, and why each index that is cut is cut. A bound w of
    v: the bounds of i, and for each index of the range, `[l_j >= w]` (or `<=`), or why the index is cut. A bound of
    l_j: `[i >= j]`, `[i <= j]` and the bound of v. A failure: the bounds of i, and why each index is cut. The bounds
    `i >= 0` and `i <= n - 1` need no literal: the constraint implies them; a range of i outside the list fails with
    `[i <= -1]` or `[i >= n]`. `ELEMENT_L_EQ` and `ELEMENT_L_EQ_C` can fix i and then write l_j in the same call; then
    the bounds that the call read do not fix i, and the explanation falls back to the naive one. The `_ALLDIFFERENT`
    variants keep the naive explanation.
    *Check:* the brute-force test on each sub-box (with values of i outside the list) and the rows of each rule. Eight
    mutants fail them. The brute-force test found two errors of the first draft: the bounds of i were inverted for a
    literal of i, and the marker "no literal of v" (`v_min - 1`) was a value that a constant list can need.
    *Trap:* the explain function of a module that imports an inline helper keeps the old helper in the Numba cache
    when only the module of the helper changes. Clear the cache (`rm -rf .numba/cache`) after a change of a helper.
    *Measure* (30 s for each run, LCG, annotated and `-f`, against 2a053474, alternate order):

    | instance | length, annotated | length, `-f` | result |
    |---|---|---|---|
    | tdtsp | 80 to 72 | 104 to 60 | annotated: **the optimum in 4.4 s** (37,999 choices), not proved before; `-f`: proved in 18.9 s instead of 28.5 s |
    | sdn-chain | 531 to 456 | 644 to 119 | `-f`: **the optimum in 2.9 s**, no solution before |
    | surface-based-tsp | 107 to 75 | 95 to 78 | 3.75x and 2.60x the choices per second; `-f`: 8,910 instead of 10,126 |
    | orthorio | 300 to 186 | 258 to 192 | about the same choices per second; no solution in both |
    | mcm | 147 to 149 | 76 to 99 | no change: the element group gives 12% of its literals |

    On tdtsp, the annotated search of `LcgSolver` is now faster than `BacktrackSolver` (10.4 s and 2.1M choices).
    *Done, `GCC`* (2026-12-02): `explain_gcc` explains a bound of x with one interval of values and the bounds that
    the call read. The upper capacities: the other variables whose domain is inside `[a, v - 1]` fill its upper
    capacity (a Hall interval), so `[x >= v]`, with `[x >= a]` for `a <= x_min`; the explanation is `[y >= a]` and
    `[y <= v - 1]` for as many variables as the capacity. The lower capacities: at most the lower capacity of
    `[v, b]` minus 1 other variables can take a value in it, so x must; the explanation is, for each other variable
    that cannot, `[y <= v - 1]` or `[y >= b + 1]`. The searches stay in the span of the domains. The four passes of
    one call can chain: when no interval explains the literal, the explanation falls back to the naive one (1.3% of
    the explanations on random boxes). A value outside the values of the constraint has the lower capacity 0 and no
    upper capacity, which keeps the explanations correct for any such value.
    *A failure keeps the naive explanation,* by measurement. A search for the interval with the fewest literals (too
    many variables inside, or too few that can reach it) costs O(m * (n + m)): on mcm (one `gcc` of 13 variables
    over 512 values), it made the conflicts 0.77 times as fast; on gcc-benchmark (m = 12), its explanations gave
    longer clauses than the naive ones (90 against 66), because the solver drops the root bounds of a naive
    explanation. A first version searched all the intervals in O(m * m * n).
    *Check:* the brute-force test on each sub-box for four capacity tables (an alldifferent, lower capacities, a
    capacity of 0, two values) and the rows of each rule; six mutants fail them.
    *Measure* (30 s for each run, against 1e364e10, alternate order), the conflicts per second, then the mean clause
    length: gcc-benchmark 1.05x and 87 to 66 (annotated), 1.13x and 77 to 61 (`-f`); mcm 1.33x and 149 to 141
    (annotated), 0.92x and 99 to 81 (`-f`). No instance found a solution in either version.
    *Done, `MAX_EQ`* (2026-12-02): `explain_extremum`, in `max_eq_propagator.py`, explains `MAX_EQ` (y = max(x_i))
    from the bounds that the call read, and `MIN_EQ` through the negation of all the values. `[y >= w]`: one x_k with
    `[x_k >= w]`. `[y <= w]`: `[x_i <= w]` for each i. The cap `[x_i <= w]`: `[y <= w]`. The only x_c that can reach
    the minimum of y, `[x_c >= w]`: `[y >= v]` and `[x_i <= v - 1]` for each other i, with the smallest `v >= w` that
    the bounds of the other x_i allow. A failure: an x_k above y (`[x_k >= y_max + 1]`, `[y <= y_max]`), or all the
    x_i below y (`[x_i <= y_min - 1]`, `[y >= y_min]`). The propagator reads only the bounds of the start of the call:
    on random boxes, no explanation of 12,038 falls back to the naive one.
    *Check:* the brute-force test on each sub-box and the rows of each rule, for both propagators; eight mutants fail
    them, also one that does not negate the values for `MIN_EQ`.
    *Measure* (30 s for each run, against 43a2914e, alternate order): on nside `-f`, where `MAX_EQ` gave 96% of the
    literals, the mean clause length goes from 1,800 to 72, at 1.17x the choices per second, and the objective from
    2,531 to 2,658 (a maximum); annotated, 17 to 13 and 4,555 to 4,575. filters: 41 to 2 and 36 to 0.7, the same
    optimum in the same time. rect-euler `-f`: 42 to 30, and 4,385 to 3,853 (a minimum). gbac and rect-euler
    (annotated): about the same, `MAX_EQ` gives 3-5% of their literals.
    *Done, `MUL_EQ`* (2026-12-02): `explain_mul_eq` explains by deletion. From the six bounds that the call read, each
    bound in turn is widened to the bound of int32, which says nothing since every value lies inside it, and stays
    widened when the propagator, run on the box, still forces the literal (or fails). The bounds that are left are the
    explanation, and no one of them can be removed. The propagator is the test, so its loop inside a call needs no
    special case, and no explanation falls back to the naive one. For three variables, this costs six more calls of
    the propagator: about 0.3 microseconds more than the naive explanation, with three allocations for each
    explanation (three for each of the seven tests made it 0.6).
    *Check:* the brute-force test on each sub-box of three root boxes (0 inside and outside the factors) and the rows
    of four cases; six mutants fail them.
    *Measure* (30 s for each run, against ca7b3a4b, alternate order): mcm `-f` finds a solution (12, the value of
    Chuffed), the first one of LCG on mcm, at 1.17x the conflicts per second, with longer clauses (81 to 104); mcm
    annotated: 0.75x the conflicts per second, 140 to 132. gbac: 401 to 374 and 408 to 385, at 0.95x and 1.04x.
    nside: the same, `MUL_EQ` gives few of its literals after `MAX_EQ`. One-step rules for each case of the signs,
    with the deletion as the fallback, could remove the cost on mcm.
    *The order after the six groups* (2026-12-03, the counter of the literals, 20 s, the 16 medium instances). The mean
    clause length, annotated and `-f`, after the linear group and now, and the propagators that give the most
    literals now:

    | instance | after the linear group | now | the most literals now |
    |---|---|---|---|
    | atp-stage2 | 20, 20 | 20, 20 | `DISJUNCTIVE` 15-44%, `NEQ_C_REIF` 17-26%, `ALLDIFFERENT` 10% |
    | community | 2,479, 2,378 | 2,479, 2,379 | `LINEAR_EQ_C` 95-96% |
    | filters | 41, 36 | 2, 1 | `CUMULATIVE` 48-50%, `DIFFN` 28-45% |
    | gbac | 410, 420 | 374, 385 | `LINEAR_EQ_C` 57-71%, `BIN_PACKING_LOAD` 24-36% |
    | gcc-benchmark | 86, 77 | 65, 60 | `GCC` 75-95%, `LINEAR_NEQ_C` 2-20% |
    | kitchen | 32, 39 | 32, 39 | `LINEAR_EQ_C` 88-89% |
    | mcm | 146, 80 | 125, 99 | `MUL_EQ` 14-34%, `COUNT_EQ` 17-43% |
    | nonogram | 265, 138 | 265, 136 | `REGULAR` 100% |
    | nside | 18, 1,771 | 14, 72 | `LINEAR_EQ_C` 98% |
    | orthorio | 299, 253 | -, 181 | `ALLDIFFERENT` 73% |
    | rect-euler | 46, 33 | 45, 28 | `LEQ_C_IMP` 23-48%, `LINEAR_EQ_C` 4-44% |
    | saeling | 25, 43 | 24, 42 | `LINEAR_EQ_C` 25-30%, no propagator above 25% |
    | sdn-chain | 531, 644 | 456, 119 | `SUM_GEQ_C` 77-79% |
    | spot5 | 590, 305 | 590, 284 | `LINEAR_EQ_C` 98-99% |
    | surface-based-tsp | 101, 92 | 74, 79 | `SUM_EQ_C` 40-71%, `LINEAR_EQ_C` 15-20% |
    | tdtsp | 80, 97 | 72, 60 | `ELEMENT_L_EQ` 18-31%, `ALLDIFFERENT` 14-18%, `DIV_C_EQ` 16% |

    (orthorio annotated: no count, the run failed. nside `-f` and spot5 `-f`: from the A/B of `MAX_EQ` and of the
    lifting.) The propagators that have the naive explanation and give the most literals are now `ALLDIFFERENT`
    (orthorio, tdtsp, atp-stage2), `REGULAR` (nonogram), `BIN_PACKING_LOAD` (gbac), `DISJUNCTIVE` (atp-stage2) and
    `COUNT_EQ` (mcm). Step 15 continues in this order.
    *Not adopted, the lifting of the linear explanations* (2026-12-03, branch `lcg-step15-lifting`, not merged). The
    explain functions got the root bounds of the variables. `explain_linear` computed the room, the largest slack that
    still forces the literal minus the slack at `REASON_POS`. It then moved the terms with the smallest cost to their
    root bound (no literal), and weakened the bounds of the other terms. The brute-force tests passed, and seven
    mutants failed them. *Measure* (30 s for each run, against b985d7a6, alternate order), the mean clause length
    and the conflicts per second:

    | instance | annotated | `-f` |
    |---|---|---|
    | community | 2,473 to 2,412, 0.66x | 2,291 to 2,365, 0.62x |
    | spot5 | 590 to 590, 0.96x | 284 to 293, 0.82x |
    | gbac | 374 to 363, 0.97x | 385 to 376, 0.94x |
    | surface-based-tsp | 75 to 76, 0.96x | 78 to 101, 0.75x |
    | kitchen | 33 to 33, 0.98x | 39 to 42, 0.90x |

    The clauses are almost as long, and the conflicts are slower. The cause: the conflict analysis asks almost
    always for the literal that the propagator wrote, at the bound that it wrote. Then the room is
    `a_j - 1 - (slack mod a_j)`, which is 0 when `a_j = 1`. An objective `sum(a_i * x_i) = z` over 0/1 variables
    needs each term that is at 1, thus no term can go. When there is room, the sort of the costs over thousands of
    terms costs more than the shorter clauses give back. A shorter clause for the objective needs another idea,
    for example to not learn the clauses that the objective explains.
    *Done, `ALLDIFFERENT`* (2026-12-03): `explain_alldifferent`, in `alldifferent_propagator.py`, explains on the
    shifted values `s_y = y + o_y` (the offsets), and a bound `[x <= v]` with the same rule on the negated values
    ([downing-alldiff]). `[x >= v]`: a Hall interval `[a, b]` with `a <= x_min` and `b >= v - 1`, which `b - a + 1`
    other variables fill; the explanation is `[x >= a]`, and `[y >= a]` and `[y <= b]` for these variables, with the
    smallest b first, then the largest a. A failure: an interval with more variables inside than values, and the
    bounds of `b - a + 2` of them. Both passes of the propagator read the ranks of the bounds at the start of the
    call, and adjacent Hall intervals make a Hall interval: on random boxes, no explanation of 17,754 falls back to
    the naive one, with 4.4 literals against 12.2. An interval of the other variables has at most `n - 1` values,
    thus the search tries at most `n` values of b and `n` of a, in O(n * n), with a count array and no sort.
    *Check:* the brute-force test on each sub-box of three root boxes (also with offsets) and the rows of each rule;
    ten mutants fail them. Queens 6 learns 154 literals instead of 162.
    *Measure* (30 s for each run, against b985d7a6, alternate order), the mean clause length and the conflicts per
    second:

    | instance | annotated | `-f` |
    |---|---|---|
    | orthorio | 186 to 191, 0.64x | 192 to 134, 0.76x |
    | tdtsp | 72 to 64, 0.99x, the optimum in 4.5 s | 60 to 55, 1.20x, proved in 19.0 s instead of 19.4 s |
    | atp-stage2 | 20 to 17, 1.01x | 20 to 14, 0.44x, 8,100,689 instead of 8,061,959 |
    | kitchen (control) | 33 to 33, 1.00x | 39 to 39, 0.99x |

    The cost of the explanation alone is small. A variant that computes the explanation and then returns the naive
    one has the same tree as the base: 0.99x and 1.02x on atp-stage2, 0.94x and 0.96x on orthorio. Thus the low
    rates of atp-stage2 `-f` and orthorio come from the search, which the new clauses send to another part of the
    tree, and one run of 30 s does not tell if that part is worse. Gate 2 measures it on 120 s runs.
    *Done, `REGULAR`* (2026-12-03): `explain_regular`, in `regular_propagator.py`, explains on the layered graph of the
    automaton ([gange-mdd]). `[x_i >= v]`: each edge of the layer i with a symbol below v leaves a state that the initial
    state does not reach, or goes into a state that does not reach acceptance, with the bounds that the call read. The
    explanation keeps these states dead, layer by layer away from i: at the layer j, an edge from a dead state to a live
    state must be cut by a bound of `x_j`, which is as weak as it can be; each other edge leads to a state that becomes
    dead. A state that is farther than j from the initial state, or farther than n - j from acceptance, is on no
    accepted word whatever the bounds are, and needs no literal; the sweeps stop when no dead state is left. A failure:
    the same rule keeps the initial state dead from the layer 0. *Departure:* the explanation allocates its marks
    ((2n + 6) * (Q + 1) bytes) and its lists (O(Q * S)), because the explain signature gives no state block and `out`
    has only 6n cells; the allocation is 90 ns of a call. For the same reason, each call computes again the
    predecessors and the distances, which depend only on the automaton: O(Q * S), about 375 ns of the 1.6 µs below.
    A cache of them needs a state block in the explain signature.
    *Check:* the brute-force test on each sub-box of three automata (a nonogram row, three symbols with interior values,
    values out of the alphabet), a test that no explanation falls back to the naive one, and the rows of six rules; 21
    mutants fail them.
    *Cost:* a row of 35 cells with 26 states, on random boxes: 1.6 µs for each explanation, with 3.7 literals against
    70 for the naive one. A first version, which walked all the states at each layer and did not drop the far states,
    cost 3.4 µs. Its cost-only variant (the same tree as the base) ran nonogram at 0.68x and 0.73x conflicts per
    second: on nonogram, the conflict analysis asks `REGULAR` for 35 explanations for each conflict.
    *Measure 1* (30 s, nonogram `hard_0`, against 404e0317): the mean clause length 270 to 118 (annotated) and 142 to
    62 (`-f`), the LBD 27.1 to 21.2 and 21.9 to 13.6, the conflicts per second 0.71x and 0.81x, the choices per second
    0.77x and 0.95x; kitchen (control) 1.02x and 1.03x. Each conflict now gives fewer conflicts for each choice, and the
    conflict rate does not tell if the search is better. No version solves `hard_0` in 120 s.
    *Measure 2*, the time to the solution (60 s for each run, the 15 nonograms of 2011, 2012 and 2026 that compile,
    one run for each version, alternate order), in seconds, "-" when not solved:

    | instance | annotated | `-f` |
    |---|---|---|
    | 2011 non_awful_1 | -, - | - to 4.9 |
    | 2011 non_fast_3 | 13.8 to 1.2 | 26.7 to 5.3 |
    | 2011 non_fast_6 | 35.0 to 0.48 | - to 0.035 |
    | 2011 non_med_1 | - to 1.7 | 2.3 to - |
    | 2011 non_med_3 | - to 2.0 | 0.046 to 0.034 |
    | 2012 non_awful_3 | - to 9.1 | 0.51 to 0.21 |
    | 2012 non_awful_5 | - to 1.7 | 0.16 to 0.10 |
    | 2012 non_fast_11 | 0.37 to 0.21 | - to 0.39 |
    | 2012 non_fast_4 | 6.5 to 0.89 | 0.19 to 0.24 |
    | 2012 non_fast_8 | 0.36 to 0.19 | - to 5.1 |
    | 2026 easy_01 | 0.03 to 0.02 | 0.04 to 0.03 |
    | 2026 medium_05 | 0.82 to 0.14 | 15.9 to 8.0 |
    | 2026 hard_01, hard_02, hard_03 | -, - | -, - |

    The new explanation is faster on 11 instances of 15 annotated, and slower on none; on 10 with `-f`, and slower on
    two. The search `-f` is not deterministic: two more runs of 2011 non_med_1 `-f` solve it with neither version. The
    annotated search follows the same order of the choices with both versions, thus it measures the clauses alone.
    *Done, `BIN_PACKING_LOAD`* (2026-12-04): `explain_bin_packing_load`, in `bin_packing_load_propagator.py`. One bin
    alone is a subset-sum: each item is in the bin, out of it, or a candidate. Exact subset-sum reasoning on one bin,
    from the bounds that the call read, proves each rule of the propagator for that bin (a failure, a bound of the
    load, an item out, an item in). The explanation of a bin starts from the bounds of the load and the status of
    each item, and removes each of them that the bin does not need: a bound of the load becomes 0 or the total weight,
    which the constraint implies, and an item in or out becomes a candidate. `[bin_i >= x]`: one bin u >= x that the
    item must be in, else each bin from the lower bound of the item to x - 1, which the item cannot be in. A bound of
    a load, or a failure: one bin, else the total weight (when each item is in a bin, the loads add up to it), with
    the bound of each other load that its bin alone proves, and the explanation of that bin. The bounds go into a
    table with the strongest bound for each variable and side, thus at most 2n rows. The propagator also chains the
    bins in one call (a bin reads the items that an earlier bin fixed); a literal that only this chain gives falls
    back to the naive explanation: 1.6% of 70,805 literals on gbac-like boxes (9 bins, the weights of gbac), and 1.8%
    of the failures, with 7.9 rows. Without the bounds of the other loads that their bins prove, 12% fell back. The
    explanation of one bin builds the subset sums up to item_nb + 3 times: above `EXPLAIN_WORK_CAP` (2^18 for
    bin_nb * (item_nb + 3) * item_nb * (W + 1)), and when a weight is negative, the explanation is the naive one. The
    37 constraints of gbac stay below the cap (the largest needs 173,502).
    *Check:* the brute-force test on each sub-box of three roots (two bins, values out of the bins, three bins), a test
    that no explanation falls back with one bin (no chain), and six rule cases; 20 mutants fail them.
    *Measure* (30 s for each run, against 48949b04): gbac, the mean clause length 374 to 348 (annotated) and 385 to
    342 (`-f`), the conflicts per second 1.03x and 0.97x, the objective 25,983 to 25,983 and 27,071 to 27,003; kitchen
    (control) 1.00x and 0.98x. The gain is small: `LINEAR_EQ_C` gives most of the literals of gbac.
    *Done, `DISJUNCTIVE`* (2026-12-06): `explain_disjunctive`, in `disjunctive_propagator.py`. On the bounds that the
    call read, the explanation searches the rules of the unary resource ([vilim-unary]) for the instance with the
    fewest tasks: a failure by an overload (the tasks inside [a, b] need more than b - a); `[s_i >= v]` by the edge
    finding (Omega and i inside [a, b] do not fit unless i is last, thus i starts after the tasks of Omega from a2),
    the detectable precedences (each task with lst_k < est_i + p_i is before i) or the not-first (i and the tasks that
    complete by b do not fit if i is first); `[s_i <= v]` by the same rules on the mirrored box, where the start of k
    is -s_k - p_k. Each rule writes the weakest bounds that its window needs. The propagator chains its six rules in
    one call, each on the bounds that the rules before it wrote; a literal that no rule gives from the start box is
    explained by deletion, as for `MUL_EQ`: each bound is widened to the bound of int32 and stays widened when one call
    of the propagator still gives the literal (`write_kept_bounds` in `explanations.py` writes the kept bounds for both).
    The rules cost O(n^3) (the edge finding takes the tasks of a window by decreasing est, thus each a2 and its tail in
    one pass) and the deletion calls the propagator 2n times: above 32 tasks, the explanation is the naive one.
    *First version, deletion only:* the clauses of atp-stage2 were 35% shorter, but one explanation cost 19 µs (8
    tasks, 15 calls of the propagator), the analysis asks `DISJUNCTIVE` for 1.76 explanations for each conflict, and a
    conflict costs about 55 µs: 0.66x conflicts per second, annotated. With the rules, one explanation costs 1.2 µs (6.1
    µs with 16 tasks, 26 µs with 32), and the deletion explains 5.5% of the literals and 7% of the failures (8 tasks,
    random boxes); the rows stay at 3.6.
    *Check:* the brute-force test on each sub-box of three roots (three tasks; a long task among short ones; four unit
    tasks), six rule cases (one for each rule, also on the mirrored box, and an overload), and the naive explanation
    above the cap; 21 mutants fail them. The first search took an empty window (b < a) as an overload, with an empty
    explanation; the brute-force test found it.
    *Measure* (30 s for each run, against 7eb30ff9): atp-stage2, the mean clause length 16.6 to 10.9 (annotated) and
    13.9 to 13.9 (`-f`), the LBD 5.0 to 4.5 and 4.1 to 4.7, the conflicts per second 0.91x and 1.09x, the same
    objectives (7,986,771 and 8,100,689); kitchen (control) 1.00x and 1.00x.
    *Done, `COUNT_EQ`* (2026-12-07): `explain_count_eq`, in `count_eq_propagator.py`, for sum_k (x_k == a) = c. Each
    rule of the propagator reads the bounds of the start of the call, thus each literal has a direct explanation, in
    O(n) and with no allocation: `[c >= v]` by v x_k fixed to a; `[c <= v]` by n - v x_k that exclude a (one bound
    each, `[x_k >= a + 1]` or `[x_k <= a - 1]`); a failure by `[c <= m]` and m + 1 x_k fixed to a, or `[c >= m]` and
    n - m + 1 x_k that exclude a; x_i off a by `[c <= m]`, m other x_k fixed to a and the bound of x_i at a; x_i on a
    by `[c >= m]` and n - m other x_k that exclude a.
    *Check:* the brute-force test on each sub-box of two roots, a test that no literal of these sub-boxes falls back to
    the naive explanation, and eight rule cases; 15 mutants fail them.
    *Measure:* mcm is the only one of the 16 instances with `count_eq` (13 constraints). HIGHPASS_15, 30 s against
    682a40b4: the clause length 131 to 122 (annotated) and 102 to 61 (`-f`), the conflicts per second 0.95x and 1.05x;
    with `-f` the base finds 12 after 10 to 20 s in each of four runs, the new explanation in none, also in 120 s.
    Kitchen (control) 1.00x and 0.98x. The five mcm instances of 2026, 60 s for each run, a solution or "-":

    | instance | annotated: base, exact, variant | `-f`: base, exact, variant |
    |---|---|---|
    | CHEN99_28B | -, -, - | 9, -, - |
    | HIGHPASS_15 | -, 12, - | 12, -, 12 |
    | JOHANSSON08_28 | -, -, - | -, -, - |
    | LOWPASS_9 | 12, -, - | -, 12, - |
    | XU07_28 | -, -, - | the optimum 8 in 8.4 s, 52 s, 3.0 s |

    The variant keeps the naive explanation for the bounds of the x_k, and the exact one for the counter and the
    failures; on XU07 `-f`, the naive explanation of the failures only gives 38 s, of the counter only 11.7 s. XU07
    `-f` is deterministic (8.4 s and 52 s in each of three runs). The choice of the x_k (the first, the last, or all of
    them) does not change the result. The clauses are shorter and the conflict rate does not move, thus the
    differences come from where the clauses send the free search: on mcm, each change of the clauses sends it to
    another part of the tree. Neither version is a clear gain; the exact one loses 3 solutions for 2. The exact one is
    kept here, and gate 2 measures it.
16. **Gate 2** (7.1).
    *Done* (2026-12-07, at 5dcd7b63): the 16 medium instances, 120 s, the two LCG arms (annotated, then `-f`), after a
    run of 15 s on each instance in each arm that warms the Numba cache. The files are
    `results_medium_nucs_5dcd7b63_{lcg,flcg}.csv` and `stats_medium_nucs_5dcd7b63_{lcg,flcg}.json`. The
    `BacktrackSolver` arms are those of gate 1: from 618248c2 to 5dcd7b63, `nucs/solvers/backtrack`, `nucs/fzn` and
    `nucs/heuristics` do not change. The comparison rule: a proof is better than no proof, then the better objective,
    then the shorter time; two proofs with less than 1 s between them are a tie. With this rule, Chuffed with the
    annotations against `BacktrackSolver` is 7 / 4 / 5 (the 8 / 4 / 4 of the table above comes from the run of
    September).
    *Clause length:* **passes**. The mean length (`LCG_LEARNED_LIT_NB` / `LCG_CONFLICT_NB`) is shorter on 13 of the
    15 annotated instances that have the statistics at both gates (atp-stage2 has none at gate 1), and on 16 of 16
    with `-f`. The geometric mean of the ratio (now / gate 1) is 0.38 annotated and 0.28 with `-f`. Examples: nside
    4,078 to 14 (34,734 to 86 with `-f`), kitchen 239 to 33, filters 46 to 2, gbac 925 to 348, community 4,818 to
    2,459, sdn-chain 620 to 456 (645 to 119 with `-f`). spot5 stays at 597 to 589. The two longer ones are on other
    trees: mcm 152 to 160, rect-euler 36 to 62.
    *Results against Chuffed with the annotations:* **pass**. Chuffed against LCG is 11 / 4 / 1 at gate 1 and
    4 / 8 / 4 now. Chuffed wins gbac, kitchen, orthorio and surface-based-tsp. LCG wins atp-stage2 (the optimum
    7,985,080, without the proof that `BacktrackSolver` gives in 53 s), nside, saeling (187, the first annotated
    solution of NuCS) and tdtsp (proved in 5 s; `BacktrackSolver` 11 s, Chuffed 113 s). On mcm, LCG finds the optimum
    12, the first annotated solution of NuCS, as Chuffed does. LCG against `BacktrackSolver` is 5 / 6 / 5 annotated.
    *Against gate 1:* LCG now is better on 10 instances, the same on 6 and worse on none, in each arm. With `-f`, LCG
    proves sdn-chain in 5 s (no solution at gate 1), proves tdtsp in 18 s instead of 40 s, and finds 195,797 on
    community instead of 87,937. LCG `-f` against `BacktrackSolver` `-f` is 11 / 4 / 1 (the loss: mcm, where
    `BacktrackSolver` finds 12). Chuffed `-f` against LCG `-f` is 10 / 1 / 5: this is the gate of stage 3. (This step
    first gave 9 / 2 / 5. Gate 3 counted again with the same rule and found sdn-chain to be a win of Chuffed, not a
    tie: the two proofs take 2.3 s and 5.3 s.)
    *Node rate* (not a criterion of this gate): the median ratio of the choices per second to `BacktrackSolver` goes
    from 0.13 to 0.15 annotated and from 0.25 to 0.28 with `-f`. It is above 1 on sdn-chain (5.97 annotated), and with
    `-f` on nside, spot5 and sdn-chain (1.66 to 1.84). Shorter clauses alone do not bring the rate back to half.
    *Trap:* the `err` column of the results shows the deprecation warnings of MiniZinc 2.10.1
    (`strictly_decreasing.mzn`, `mzn_deprecate`) on the UNKNOWN rows; they are not errors of NuCS.

#### Phase 4 — Search (stage 3)

17. **Add the activities** (3.6, 6.1). The array `variable_activity` (answer question 2 of 8.2 first), the bump in
    the analysis, and the decay. Then `VAR_HEURISTIC_ACTIVITY`.
    *Done* (2026-12-07): `variable_activity` is a new argument of `SIGN_VAR_HEURISTIC`, after `propagator_weights`
    (question 2 of 8.2). `TreeSearchSolver` allocates it with the layout of the weights, by `weights_init`; the
    parameter `activity_decay` of `LcgSolver` (default `ACTIVITY_DECAY_DEFAULT` = 0.95, the `var_decay` of MiniSat)
    sets its growth. `weights_bump` is now `weights_add` then `weights_grow`, because a conflict adds the increment to
    many variables but grows it once. `analyze_conflict` calls `bump_activities` when it finds a UIP: each variable of
    a marked bound, those of the final nogood and those that the walk replaced (`MARK_DONE`), gets the increment once,
    even when its two bounds are on the stack. An analysis with no UIP, or with a wrong explanation, raises nothing.
    The nogood of the decisions (after a solution of an enumeration, at a dead end, or again after an analysis with no
    UIP) raises nothing either: it blocks a path, and says nothing about the variables. The nogood of the objective
    after a solution raises the variables of its reason, as the failure of the new bound does in Chuffed.
    `VAR_HEURISTIC_ACTIVITY`
    (`activity_var_heuristic.py`) chooses the highest activity, then the smallest domain, then the first variable.
    Under `BacktrackSolver` the activities stay equal: the heuristic then gives the tree of
    `VAR_HEURISTIC_SMALLEST_DOMAIN` (a test checks it on queens 8).
    *Check:* a test of the analysis gives the raised variables of six hand-built trails (a walk, replaced rows, the
    two bounds of a variable in both orders, no UIP, a wrong explanation) and the growth of the increment; a test of
    the heuristic gives its choices on six boxes, and a test of the nogood of the decisions gives no raise. Six
    mutants fail them: a bump for each bound, a bump without a UIP, a bump on the nogood of the decisions, a growth
    for each variable, no tie on the domain, the last variable on a tie.
    *Speed of `BacktrackSolver`* (against fedfcec2, 6 runs in alternate order): the same trees, and the same time
    within 1% on queens 11 (smallest domain), quasigroup kind 6 n = 11 (dom/wdeg) and golomb 10.
    *First look* (one run each, `LcgSolver`, no saved values yet): golomb 9 needs 4,193 choices with the activity,
    2,150 with the first variable, 4,559 with the smallest domain and 6,298 with dom/wdeg; queens 9 (all the
    solutions) 1,435, against 1,428 to 1,485. Step 19 measures the free search on the medium instances.
18. **Add the saved values** (6.2): `DOM_HEURISTIC_SAVED_VALUE`.
    *Done* (2026-12-07): `saved_values` (int64, one cell for each variable, `SAVED_VALUE_NONE` before the first
    value) is a new argument of `SIGN_DOM_HEURISTIC`, after `variable`, by the rule of question 2 of 8.2: a domain
    heuristic saw only the domains, the variable and its parameters. `TreeSearchSolver` allocates it and writes each
    solution into it, in both solvers. `LcgSolver` also writes the variables that a backjump or a restart unbinds:
    `save_bound_values` reads the rows of the implication trail above the mark, before they are removed, and saves
    each variable of a row that is bound (the value that it had when it was last bound, as in SAT phase saving). The
    restart goes back to the root in Python, so the search loop saves the values before it returns `SOLVER_RESTART`.
    `DOM_HEURISTIC_SAVED_VALUE` (`saved_value_dom_heuristic.py`) decides `EQ` at a saved value inside the domain,
    `LE` at the lower bound or `GT` below the upper bound at a value outside it (one literal, not the two levels of an
    interior `EQ`), and `LE` at the middle without a saved value.
    *Check:* the heuristic on six boxes; the first solution of both solvers follows the saved values, also a negative
    one through the compiled pointer, and a solution is saved; `save_bound_values` on a hand-built trail; a search
    that restarts at its first failure has saved the values of its backjump and of its restart. Seven mutants fail
    them (no save at a backjump, at a restart, at a solution; a save of an unbound variable; `EQ` at the lower bound;
    `GT` at the upper bound, which explores an empty branch and never ends; no split at the middle).
    *Speed* (against b591dc04, 6 runs in alternate order): the same trees, and the same time within 0.4% with
    `BacktrackSolver` (queens 11, quasigroup kind 6 n = 11, golomb 10) and `LcgSolver` (golomb 10, queens 10 all
    solutions), where the backjumps now read the rows that they remove.
    *First look* (one run each, `LcgSolver`, golomb 9, optimum 44 in all): the first variable with `MIN_VALUE` needs
    2,150 choices and with the saved values 2,506; the activity needs 4,193 and 4,519, and 8,735 with Luby restarts
    (scale 100). Golomb, with its ordered marks, favours the static order; step 19 measures the free search on the
    medium instances.
19. **Change the free search** (6.3). `fzn-nucs -f` in the LCG mode uses activity, saved values and Luby restarts.
    Measure the scale of the restarts.
    *Done* (2026-12-08): `free_search_heuristics(model, lcg)` gives the same two searches (the annotated variables,
    then the others) with `VAR_HEURISTIC_ACTIVITY` and `DOM_HEURISTIC_SAVED_VALUE`. Last-conflict and Luby 500 stay
    the defaults of `-f`, in both modes, because they won the measure below: `search_options` does not change.
    *Measure* (the 16 medium instances, 60 s, one run for each arm, `rerun_arm.py`): the reference is `-f --lcg` at
    aee54d30 (dom/wdeg, last-conflict, Luby 500). Wins / ties / losses against the reference, and against the
    chosen arm:

    | arm | against the reference | against Luby 500 with last-conflict |
    |---|---|---|
    | Luby 100 | 7 / 3 / 6 | 1 / 4 / 11 |
    | Luby 500 | 8 / 3 / 5 | 4 / 4 / 8 |
    | Luby 2,500 | 8 / 3 / 5 | 4 / 4 / 8 |
    | Luby 10,000 | 8 / 3 / 5 | 4 / 4 / 8 |
    | Luby 500, last-conflict | **9 / 3 / 4** | — |
    | Luby 2,500, last-conflict | 7 / 3 / 6 | 4 / 4 / 8 |
    | Luby 10,000, last-conflict | 7 / 3 / 6 | 4 / 4 / 8 |

    Without last-conflict, the scale changes little (most differences are below 1%). Last-conflict is the larger
    factor: at 2,500 it wins 9 / 4 / 3 against the same arm without it. On atp-stage2, without last-conflict, the
    activities give no solution in 60 s: 16k conflicts instead of 182k, and each conflict walks about 630 rows that a
    learned clause explains (0.8 with dom/wdeg). Last-conflict gives 300k conflicts and 8,092,491.
    The chosen arm against the reference: community-detection 368,143 instead of 195,797, gbac 2,481 instead of 26,920,
    kitchen 443 instead of 426, mcm the optimum in 56 s (no solution before), orthorio 68 (no solution before),
    rect-euler 3,299 instead of 3,766, surface-based-tsp 8,714 instead of 8,910, atp-stage2 and saeling a little
    better. It loses spot5 (284,399 instead of 186,332), nside (2,119 instead of 3,798), tdtsp (12,565 and no proof,
    instead of the optimum in 18 s) and sdn-chain (proof in 15 s instead of 6 s).
    *Check:* the free search of the LCG mode has the activities and the saved values, and the runner passes the
    mode; `-f --lcg` proves an optimum. Two mutants (the runner does not pass the mode; the free search ignores it)
    fail them.
20. **Gate 3** (7.1).
    *Done* (2026-12-08, at aeaea554, which is c666feab with `main` merged by #259): the 16 medium instances, 120 s,
    the `-f --lcg` arm, after a run of 15 s on each instance that warms the Numba cache. The files are
    `results_medium_nucs_aeaea554_flcg.csv` and `stats_medium_nucs_aeaea554_flcg.json`. The comparison rule is that of
    gate 2. The `BacktrackSolver` `-f` arm is that of gate 1 (`618248c2_f`): from 618248c2 to aeaea554, the free
    search of `BacktrackSolver` does not change (step 19 changes only the LCG mode), and the fix of `!=` (#232) changes
    only the values at an int32 limit.
    *Results against Chuffed `-f`:* **pass**. Chuffed `-f` against LCG `-f` goes from 10 / 1 / 5 at gate 2 to
    8 / 2 / 6. LCG wins community-detection (368,143 against 329,330), gbac (2,094 against 9,073), kitchen (443
    against 442), mcm (the optimum 12 in 57 s; Chuffed finds 12 with no proof), rect-euler (3,299 against 6,854) and
    saeling (177 against 186). orthorio (60) and filters are ties. Chuffed wins atp-stage2 (8,092,379 against
    8,092,491), gcc-benchmark (UNSAT in 9 s; LCG has no answer), nonogram (3 s against 77 s), nside (5,022 against
    2,119), sdn-chain (2 s against 15 s), spot5 (201,385 against 281,317), surface-based-tsp (8,358 against 8,714) and
    tdtsp (9,330 against 12,565).
    *Against gate 2:* LCG `-f` is better on 8 instances, the same on 2 and worse on 6. The wins: community-detection,
    gbac, kitchen, mcm, nonogram (the first `-f` solution of NuCS), orthorio (no solution before), rect-euler and
    surface-based-tsp. The losses are the losses of step 19 at 60 s: nside (2,119 instead of 4,748), spot5 (281,317
    instead of 183,319), tdtsp (12,565 and no proof, instead of the optimum in 18 s), sdn-chain (15 s instead of 5 s),
    and also atp-stage2 (8,092,491 instead of 8,061,959) and saeling (177 instead of 176).
    *Against `BacktrackSolver` `-f`:* LCG `-f` is 10 / 2 / 4 (11 / 4 / 1 at gate 2). The losses: atp-stage2, nside,
    spot5 and tdtsp, where `BacktrackSolver` proves the optimum in 85 s. Step 26 makes LCG the default of `-f`: tdtsp,
    nside and spot5 are the instances to watch before that.
    *Node rate* (not a criterion of this gate): the median ratio of the choices per second to `BacktrackSolver` `-f`
    goes from 0.28 to 0.55. It is above 1 on atp-stage2, filters, sdn-chain and spot5. The activities change the tree,
    so this ratio does not separate the cost of a node from the shape of the tree.
    *Trap:* the first run of this gate was not valid. The laptop was on battery, and it went to sleep during the run:
    the solvers stopped, but the wall clock of the time limit did not, and the wall times went from 180 s to 2,875 s.
    `rerun_arm.py` does not keep the computer awake. Run it under `caffeinate -i`, on mains power, and check that no
    wall time is much more than the limit. `scripts/compare_solvers.py` does both of these.

#### Phase 5 — Scale (stage 4)

21. **Reduce the clause store** (6.4): delete the clauses by LBD at a restart, then compact the store.
    *Done on 2026-11-30, at a conflict interval and not at a restart* (6.4 gives why, and the three rules that this
    needs). `clause_lbd` holds the LBD of each clause, which `store_clause` writes; it replaces the `clause_info` of
    3.5, because the activities wait for question 2 of 8.2 and the compaction needs no deleted flag. The compiled loop
    returns `SOLVER_REDUCE_CLAUSES` between two conflicts when the conflicts reach
    `store_top[STORE_REDUCTION_CONFLICT_NB]`, and `LcgSolver._reduce_clause_store` calls `reduce_clause_store` and sets
    the next limit, as for `SOLVER_CLAUSES_FULL`: the hot loop gets only one compare. Two new counters:
    `LCG_REDUCTION_NB` and `LCG_DELETED_CLAUSE_NB`.
    *Check:* a unit test pins each rule (the half with the highest LBD, the oldest first among equal LBDs, the glue and
    the locked clauses kept, the new numbers of the reasons, the watches linked again); breaking the lock, the
    renumbering or the new watches fails it. The answers of `test_same_answers_with_frequent_reductions` (a reduction
    after 4 conflicts, then every 1 more) are those of `BacktrackSolver` in debug mode. The differential sweep of step
    13 with the same intervals, on 3,000 seeds, found the deleted nogoods of the solutions (37 seeds gave a solution
    twice); after the fix, no seed fails.
    *Cost and tree* (median of 5 runs in alternate order, random padding of the environment, against #231): tsp gr17
    6,126 to 2,337 ms (2.62x, 48,045 choices instead of 48,034), langford (3, 12) 2,932 to 1,505 ms (1.95x, same
    choices), golomb 10 (BC) 2,553 to 1,565 ms (1.63x, same choices); the control `BacktrackSolver` 1.000. At the end of
    the search, 8,391, 5,475 and 3,480 clauses are left instead of 47,167, 18,599 and 16,739, and `clause_lits` stays at
    524,288 rows instead of growing to 4.2M, 1.0M and 2.1M. The trees do not change, or change little: as step 9 found,
    the naive clauses seldom apply again, and the gain is the cost of their watches. `LcgSolver` is still 5.6 to 8 times
    slower than `BacktrackSolver` on these three instances, so gate 1 (at least half the node rate) needs the exact
    explanations of stage 2.
22. **Explain the strong globals** (5.3): `circuit_chains`, `disjunctive` and `cumulative`.
    *Done for `circuit_chains`* (2026-12-08). `disjunctive` was done by step 15 (#248). `cumulative` goes to step 23:
    of the 16 gate instances, only filters (5 constraints) and rect-euler (3) post it, filters is proved in less than
    1 s with clauses of 2 literals, and `CUMULATIVE` is not among the propagators that give the most literals on
    rect-euler (step 15). `cumulative_var` is posted by nside only, where `LINEAR_EQ_C` gives 98% of the literals.
    `explain_circuit_chains` (in `circuit_chains_propagator.py`) uses the rules of the propagator on the bounds that
    the call read. A label j is not a possible successor of node i when it is not the label of a node, or j = i (no
    literal), when the predecessor of j is fixed to another node (the two literals that fix it), or when i ends a
    fixed chain from j that does not span each node (the literals that fix the chain). [x_i >= v] is explained by the
    lower bound that the call read and the reason of each label below v; a failure by a self-loop, two nodes fixed to
    the same successor, a short fixed cycle, or a node with no possible label. The propagator loops in one call until
    a pass fixes no new successor, thus a literal can come from a successor that the same call fixed: the rules on the
    read bounds do not see it, and a deletion, as in `mul_eq`, explains it, with the propagator as the test. The
    propagator and the explanation share `scan_fixed_successors`, an `inline="always"` step.
    *Check:* the explanations of each sub-box of four nodes (labels from 0) and of three nodes (labels from 1, with
    bounds outside the labels) against the solutions; nine cases that pin the rows of each rule and of the deletion;
    `LcgSolver` in debug mode finds the optimum of the first 9 cities of gr17. Five mutants fail them (no chain
    literals, no own bound, an empty deletion, one node of the short cycle, empty explanations of the literals).
    *Cost for `BacktrackSolver`* (`scripts/ab_benchmark.py`, 6 runs, against da8f88c4): tsp gr17 1.001, gr21 0.999,
    the control queens 12 1.000, the same trees: no measurable difference.
    *Results of `LcgSolver`* (the search of `scripts/benchmark.py`, median of 3 runs in alternate order, against
    da8f88c4): tsp gr17 5,217 to 1,489 ms (3.50x; 123,206 to 41,912 choices), gr21 8,189 to 2,231 ms (3.67x; 136,005
    to 40,779 choices), the same optima. The mean clause length changes little (40.8 to 41.7, 55.6 to 48.8): the
    clauses have as many literals, but each names only the fixed successors that cut, so they apply again more often.
    atp-stage2 (120 s, one run in each arm): annotated, the same objective (the optimum 7,985,080) and almost the
    same tree (24 fewer choices of 1,034,573); with `-f`, 8,061,959 instead of 8,092,491, clauses of 9.7 literals
    instead of 12.4, but 0.63x the conflicts per second. The tree is not the same, so one run does not tell if the
    deletion has a cost there. Before gate 4, count the explanations by deletion against those by the rules on
    atp-stage2 and tsp, and measure their time. If the deletion is frequent and slow, use the one-pass option of 5.2
    in the LCG mode.
    *The count* (2026-12-08, at 6287c186, in a scratch copy where extra parameters of `circuit_chains` count the
    explanations; their sum is `LCG_PROPAGATOR_EXPLANATION_NB_CIRCUIT_CHAINS`). On atp-stage2 (120 s), the two
    circuits have 9 nodes: the deletion explains 35 of 1,956 literals and failures annotated (1.8%), and 590 of 73,893
    with `-f` (0.8%); its propagator calls are 0.02% of all the calls. Thus the deletion does not cause the 0.63x
    conflicts per second of `-f`: the tree does. On tsp gr17, the deletion explains 11,549 of 140,659 (8.2%), with
    392,666 propagator calls, 1.9 times the calls of `circuit_chains` in the search. *Its time*, by the probe by
    duplication of `design/benchmarking.md` (the deletion run two times; the same tree in the 16 runs, median of 4 in
    alternate order): tsp gr17 1,530 to 1,763 ms (15.2%), gr21 2,279 to 2,891 ms (26.9%). A deletion costs about
    2n^2, a rule about n, thus the cost grows with the circuit. The deletion is not frequent on the gate instances,
    so gate 4 does not need a change; a cheaper fallback goes to step 23.
23. **Index the watches by value** (4.8). The profile after gate 4 puts 89% to 93% of the time of the two lost
    instances in the walk of 4.4, and only 1.24% and 0.06% of its visits do work. This item is not optional.
    *Done* (2026-12-09, at 4cd5174b): as 4.8 gives, with one departure (the growth of `nodes`, 4.8). A new test
    compares the propagation with a fixpoint of the clauses by brute force, along random descents, backtracks and
    reductions, and checks the watches, the order of the nodes and the node of each row; it fails on three broken
    walks. The order of the visits changes, so the trees change a little (tsp gr17: 41,855 choices against 41,912,
    the same optimum). Against `lcg` (7fd3c92c), 120 s, two runs in alternate order:

    | | before | after | ratio |
    |---|---|---|---|
    | atp-stage2 annotated | 8,600 choices/s, no proof | 27,200 choices/s, the optimum proved in 93 s | 3.2× |
    | tdtsp `-f` | 2,900 choices/s | 8,000 choices/s | 2.8× |
    | tsp gr17, gr21 (wall time to the proof) | 1.77-1.90 s, 2.49-2.51 s | 1.54 s, 2.23-2.25 s | 0.85, 0.90 |

    The stop rule (2× on the two instances) passes. atp-stage2 is at the low end of the prediction (3× to 4.5×),
    tdtsp under it (5.5× to 8×). A new profile of tdtsp `-f` gives the cause: the walk of the watches takes less than
    0.5% of the time, and `first_row` takes about 75%. It finds the row where a literal became true by a walk down the
    `PREV` chain of its bound (3.3), for each literal that the analysis marks and that `attach_clause` ranks, and on
    tdtsp the time variables change in many small steps along one path. This is the next item: a search in O(log n)
    on the chain, with a jump pointer in each row (4.9, with the count of the walks). On atp-stage2, a profile at
    ea576eb5 spreads the time: `disjunctive` about 26%, the loop about 23%, `first_row` about 13%, the walk of 4.8
    about 11%, mostly on clauses that are already true (the blocking literal of 4.8 is for these), and the reference
    counts of the code outside the loop about 10%.
    *The gate instances* (16, 120 s, `rerun_arm.py` after a run of 15 s that warms the cache, on mains power, under
    `caffeinate -i`; `results_medium_nucs_4cd5174b_step23_{lcg,flcg}.csv`). Annotated: 10 / 6 / 0 against gate 2
    (`618248c2`) and 1 / 1 / 0 against gate 4. `-f`: 6 / 4 / 6 against gate 3 (`aeaea554`), 1 / 1 / 0 against gate 4.
    The base `7fd3c92c` gives the results of gate 3 again on the six instances that `-f` loses
    (`results_medium_nucs_7fd3c92c_six_flcg.csv`), so step 23 causes them. They come from other trees, not from slower
    nodes: on gbac, kitchen, orthorio, rect-euler and sdn-chain, step 23 makes 1.2 to 1.9 times more choices in the
    same time, and the objectives are 0.5% to 22% worse (kitchen 441 against 443, gbac 2,550 against 2,094); sdn-chain
    needs 1.21 times more choices for its proof (21.2 s against 15.4 s). spot5 takes another path: the base learns
    clauses of 577 literals on average (LBD 431) and makes 33 propagator calls for each choice, step 23 learns
    clauses of 284 literals (LBD 60) and makes 500 calls for each choice (285,305 against 281,317). The wins of `-f`
    (atp-stage2, community-detection 456,448 against 368,143, the proofs of multiple-constant-multiplication in 36 s
    against 57 s and nonogram, nside, saeling) come from the same cause. The order of the visits changes the reasons,
    so the learned clauses, so the activities, and the free search with restarts amplifies each change.
    *The search of 4.9 done* (2026-12-11, at d5971f89): as 4.9 gives, in two commits, so that the cost of the push
    has its own measurement. The push alone (601adb59, nothing reads the columns, the same counters): 1% to 2% slower
    (tdtsp `-f` 2.3% fewer choices in 120 s, tsp gr17 and gr21 1.3% and 0.9%; atp-stage2 within the noise of the
    order of the runs). The debug replay checks the jump and the span of each row. New tests: the jumps cross exactly
    their spans along random pushes and pops, and `first_row` and `bound_at` give the answers of the linear walks; each
    fails on a broken version (a blind jump, a jump below `pos`, a wrong span, no skew-binary jump). Against `lcg`
    (944d16eb), two runs in alternate order, **the same counters** on atp-stage2 and on tsp:

    | | before | after | ratio | prediction |
    |---|---|---|---|---|
    | atp-stage2 annotated (wall time to the proof) | 89.0, 92.1 s | 80.8, 82.4 s | 1.11× | 1.1× |
    | tdtsp `-f` (choices in 120 s) | 991k, 979k | 2,304k, 2,278k | 2.33× | 3.3× |
    | tsp gr17, gr21 (wall time to the proof) | 1.53-1.66 s, 2.23-2.24 s | 1.56-1.59 s, 2.26-2.27 s | about 1.01, 1.013 | 1 |

    The stop rule passes: tdtsp more than 2 times faster, and no loss of more than 5%. tdtsp is under the prediction.
    The cause is not the search: a profile of tdtsp `-f` at d5971f89 puts `first_row` at 2.9% of the time (75% before)
    and `bound_at` at 0.3%. A probable cause is that the 2.3 times more choices of a run of 120 s reach a later part of
    the same tree, where a choice costs more. The rest of the time is now: the loop of `lcg_algorithm`, with no line
    in the debug information, 36%; `element_eq` and `element_l_eq` about 23%; the walk of 4.8 about 11%, mostly the
    test of the other watched literal, which a blocking literal removes (4.8); the `min` and `max` of Numba about 6%;
    the reference counts about 6%.
    *The blocking literal of 4.8: tried, slower, not kept* (2026-12-11, f681d0b0 on a branch that is deleted). Each
    watch kept a copy of the other watched literal of its clause (`[NEXT, OTHER_VAR_SIDE, OTHER_VALUE]`), and the walk
    tested the copy before it read the clause. The copy was always the literal of the partner watch (`watch_literal`
    and `rebuild_nodes` wrote it), not any literal of the clause as in MiniSat, so the trees did not change. Against
    `lcg` (62974d47), two runs in alternate order, the same counters: atp-stage2 annotated 0.92× (82.0, 82.4 s to the
    proof, then 90.2, 88.1 s), tdtsp `-f` 0.95×, tsp gr17 and gr21 0.99×; the prediction was 1.03× to 1.06×. Two
    profiles of atp-stage2, read with each module that the loop inlines padded with 10,000 × k lines of comments (an
    inlined line keeps the name of the file of the caller, so `lcg_algorithm.py:459` could be the walk or the
    write-back; the padding makes the line number tell the module), and each sample given the last line that
    `llvm-objdump -l` prints before its instruction (see *Correction* below): the walk of the clauses is 27.6% of the
    time, and its test of the other watched literal 11.2%. With the copy, this test takes 13.8% of the time of the
    base, more than the read of the clause; the share of `lcg_algorithm` stays at 38.9% of a run that is 8% longer, so
    the loss is spread over all the run. A probable cause, not proven: a watch row of 12 bytes in place of 4 makes
    `watches` three times larger, and the larger working set costs everywhere. A copy in an array of its own keeps
    `NEXT` at 4 bytes, but it is not a sure gain: a test through a copy was slower here than a test through the clause.

    *Correction* (2026-12-11). The shares of the time by source line in the records of step 23 used
    `llvm-dwarfdump --lookup`, which gives line 0 for most of the instructions of the walk of the clauses inlined in
    `lcg_algorithm`. A sample is now given the last line that `llvm-objdump -l` prints before its instruction. At
    14c26bbe, the walk of the clauses (4.4, 4.8) is 40.3% of the time of tdtsp `-f` and 28.4% of atp-stage2: the test
    of the other watched literal 21.4% and 11.7%, `while watch >= 0` 8.4% and 4.8%, the loop over the nodes 5.0% and
    3.8%; the walk of the triggers (`update_propagators`) 7.1% and 2.8%; the lines of `lcg_algorithm` itself 1.2% and
    2.5%. This replaces "the walk of 4.8 about 11%" and "the loop of `lcg_algorithm` with no line, 36%" above: most of
    that 36% is the walk. The first version of the record of the blocking literal, with the same method, gave its
    test 3.8% and a loop that went from 1.5% to 5.8%; both were wrong. The measurements (the ratios of the A/B runs)
    do not change.
    *The reduction by use of 6.4: done, variant H* (2026-12-11, at 81a247f7). After 4.8 and 4.9, the visits of the
    walk were mostly to clauses that the search did not use: 98.6% of the skips on atp-stage2 and 88.3% on tdtsp, of
    which the glue clauses that no reduction deleted took 43% and 64% (6.4, "By use"). The build is as 6.4 gives: the
    mark `clause_used`, set by the walk at an assertion and at a failure; the order of deletion (no mark, then the
    highest LBD, then the oldest); a glue clause kept only with a mark; the marks cleared after each reduction.
    New tests: an unused glue clause goes and a marked one stays, the order of deletion, a nogood of the decisions
    kept with no mark, the marks cleared; the walk marks a clause at an assertion and at a failure, and
    `attach_clause` and a move of a watch do not. The two variants were measured in one build: 81a247f7 has the
    two variants and runs H, and U ran with the same code and U as the default (the solver tests with frequent
    reductions ran with each variant). Against `lcg` (29d460f0), three runs in rotated order, all the counters the
    same in each run of a commit:

    | | `lcg` | H | U |
    |---|---|---|---|
    | atp-stage2 annotated (wall time to the proof) | 82.3, 81.8, 81.6 s | 68.6, 67.6, 68.6 s: 1.19× | 86.3, 86.2, 85.7 s: 0.95× |
    | its conflicts to the proof | 2.55M | 2.64M | 2.96M |
    | its clauses in the store at the proof | 180k | 79k | 67k |
    | tdtsp `-f` (choices in 120 s) | 2.28M, 2.30M, 2.29M | 3.14M, 3.15M, 3.15M: 1.37× | 2.84M, 2.87M, 2.88M: 1.25× |
    | its clauses in the store at 120 s | 216k | 94k | 79k |
    | tsp gr17, gr21 (wall time to the proof) | 1.54-1.67 s, 2.23-2.24 s | 1.57-1.59 s, 2.26-2.27 s | 1.62-1.65 s, 2.30-2.33 s |

    H passes the stop rule of 6.4 for the speed and U fails it: U makes each conflict cheaper, but deletes so many
    clauses that atp-stage2 needs 16% more conflicts for its proof (relearned clauses), and the proof is slower.
    The trees change on all three models, as 6.4 predicts. The tsp times are under 5%: no measurable difference.
    The census of 6.4 was not done again; the number of clauses in the store shows the effect. U is not kept, and its
    code is removed.
    *Gate* (120 s, after a run of 15 s that warms the cache, on mains power; the files
    `results_medium_nucs_81a247f7_byuse_{lcg,flcg}.csv`). The reference is `lcg` (29d460f0, files
    `results_medium_nucs_29d460f0_{all,five,rest}_{lcg,flcg}.csv`), with the rule of 7.1 (a proof, then the objective,
    then the time):

    - **Annotated: 1 win, 15 ties, 0 losses.** The win: the proof of atp-stage2 in 68 s against 82 s.
    - **`-f`: 6 wins, 4 ties, 6 losses.** Wins: kitchen 448 against 441, nonogram solved in 30 s against 76 s,
      saeling 175 against 176, sdn-chain proved in 17 s against 21 s, surface-based-tsp 8,684 against 8,714, tdtsp
      11,446 against 12,563. Losses: atp-stage2 8,034,490 against 8,022,880, community-detection 317,476 against
      456,448, gbac 4,052 against 2,550, the proof of multiple-constant-multiplication in 56 s against 37 s (1.18 times
      more choices, at 0.79 times the rate), nside 2,119 against 2,120, rect-euler 3,328 against 3,325.

    All the losses come from other trees: H deletes other clauses, and the free search with restarts amplifies each
    change. The stop rule passes, with no margin on `-f` (as many losses as wins).
    *The profile after the reduction* (2026-12-13, at fffa3f3d, the method of the *Correction* above; the samples
    outside the jitted code are left out of the total). tdtsp `-f`: the walk of the clauses 21% of the time (40%
    before), of which the test of the other watched literal 10%; `element_eq` and `element_l_eq` together 28% to 30%;
    `analyze_conflict` 11%, mostly the loop of `first_row` (3.3%) and the read of the row that it finds (3.5%); the
    reference counts (`NRT_incref`, `NRT_decref`) 9%; the walk of the triggers 6.5%. atp-stage2 annotated (from 60 s
    to 90 s, a later window than before, so the two shares do not compare well): the walk of the clauses 34%, of which
    the test of the other watched literal 15%; `disjunctive` 21%; the reference counts 12%; `linear_eq_c` 4%.
    *Correction* (2026-12-13). With `NUMBA_DEBUGINFO=1`, Numba gives the functions that it lowers the attribute
    `noinline` (`numba/core/lowering.py`). The scalar `min` and `max` of Numba 0.68 are overloads (`ol_min`,
    `ol_max`), so in a profile with debug information they are real calls; in a normal build, LLVM inlines them (the
    machine code of `bc_algorithm` and `compute_domains_element_eq` on `main` has no call to them). Thus "the `min`
    and `max` of Numba about 6%" in the record of the search of 4.9 is an artifact of the profile: that time belongs
    to their callers, mostly the write-back of the domains in `lcg_algorithm`. A change that replaced them by
    comparisons was built and not kept. The functions that Numba inlines on its own IR (`inline="always"`) are not
    changed by the debug information.
    *The census of 6.4 again* (2026-12-13, a scratch copy of fffa3f3d with the counters of 6.4, 120 s; a clause is
    *old* when it was kept by the last reduction, *new* when it was learned after it). The other counts do not change:
    99.9% of the nodes that a walk crosses were crossed before, and 92% (atp-stage2) and 97% (tdtsp) of the visits are
    skips. The skips of atp-stage2:

    | clauses | clauses / skips / uses |
    |---|---|
    | LBD 1-2, unused, old | 38.6% / 43.0% / 0% |
    | LBD 1-2, used | 0.6% / 0.6% / 49.4% |
    | LBD 3-5, unused, old | 16.6% / 17.8% / 0% |
    | LBD 3-5, unused, new | 37.2% / 33.5% / 0% |
    | LBD 3-5, used | 2.0% / 1.2% / 49.0% |
    | LBD 6-10 | 3.2% / 3.1% / 1.6% |

    The unused clauses still take 97.7% of the skips (98.6% before H). Among the clauses with no mark, H deletes the
    highest LBD first, so the unused glue clauses go last, and nearly all of them stay: the old unused glue clauses
    take 43% of the skips on atp-stage2 and 44% on tdtsp. To remove these skips, a reduction must delete the old
    unused clauses first. U did so, and the proof of atp-stage2 needed 16% more conflicts, to learn the deleted
    clauses again: 0.95×. A variant that keeps the half of H but deletes the old unused clauses first would delete
    about 49% of the store of atp-stage2, against about 55% for U, so it is likely to give the result of U. A glue
    clause that is not used in one window is used again later; CaDiCaL also keeps its glue clauses with no test of
    use. Thus the reduction has no large lever left on the walk: on atp-stage2, it is near the floor of the design
    of 4.4 and 4.8, and the remaining lever is a cheaper visit, which #267 found slower.
    *Step 23 is closed* (2026-12-13). From step 22 (6287c186) to fffa3f3d: the proof of atp-stage2 annotated in 68 s
    (about 480 s before), and tdtsp `-f` 2.8 × 2.33 × 1.37, about 9 times more choices per second.
    Then **do the optional work only if the measurements show the need:** the explanation of `cumulative`
    ([schutt-cumulative], moved from step 22); a cheaper fallback for the later passes of `circuit_chains` (step 22:
    15-27% of the time on tsp), which explains the fixing of a successor in an earlier pass by its own rule, or one
    pass in the LCG mode (5.2); clause minimization (question 6 of 8.2), the
    scratch copy of the bounds for the explanations (4.3).
    *Not done* (2026-12-13): the profile after the reduction shows none of them among the costs of atp-stage2 and
    tdtsp; they stay as options. Its largest costs are the walk of the clauses (above), `element_eq` on tdtsp, a
    propagator of all of NuCS, and the reads of the implication trail in `first_row` and `mark_literal` (11% of
    tdtsp).
24. **Gate 4** (7.1). Also measure the memory on long runs.
    *Done* (2026-12-08, at 6287c186): atp-stage2 and tdtsp, the two LCG arms, 120 s with the harness of the earlier
    gates (`rerun_arm.py`, after a run of 15 s that warms the cache; on mains power, under `caffeinate -i`), then
    600 s with `fzn-nucs` on the FlatZinc files and the RSS read every 10 s. The files are
    `results_medium_nucs_6287c186_gate4_{lcg,flcg}.csv` and `stats_medium_nucs_6287c186_gate4_{lcg,flcg}.json`.
    "No loss" does not name its reference, thus the gate gives both, written before the run:

    | | atp-stage2 annotated | atp-stage2 `-f` | tdtsp annotated | tdtsp `-f` |
    |---|---|---|---|---|
    | LCG now | 7,985,080 | 8,061,959 | the optimum in 5.2 s | 12,565 |
    | LCG before stage 4 (gates 2, 3) | 7,985,080: tie | 8,092,491: win | the optimum in 4.6 s: tie | 12,565: tie |
    | `BacktrackSolver` (gate 1) | the optimum in 53 s: loss | 8,066,620: win | the optimum in 11 s: win | the optimum in 85 s: loss |

    *Against LCG before stage 4:* **pass**, with no loss and one win (atp-stage2 `-f`, from step 22). *Against
    `BacktrackSolver`:* 2 / 0 / 2. Stage 4 causes neither loss: LCG did not prove atp-stage2 in 120 s at gate 2
    either, and the loss on tdtsp `-f` comes from the activities of stage 3 (step 19). In 600 s, LCG proves the
    optimum of atp-stage2 annotated in about 480 s, its first proof of this instance.
    *Memory:* **bounded**. The RSS of the four long runs: atp-stage2 annotated 76 to 172 MB, lower after the first
    reductions (2.55M conflicts, 124 reductions, 2.37M clauses deleted, then the proof); atp-stage2 `-f` 202 to 219
    MB, in two steps when an array grows, flat between them (2.30M conflicts, 117 reductions); tdtsp `-f` 151 to 155
    MB (574k conflicts, 55 reductions); tdtsp annotated proves in 5 s.
    *For step 26:* `-f` in the LCG mode loses tdtsp to `BacktrackSolver` `-f` (no proof in 120 s against 85 s, and
    12,565 against 9,048), as gate 3 found. Making LCG the default of `-f` loses this instance.

#### Phase 6 — Release (stage 5)

25. **Write the documentation.** `ARCHITECTURE.md`, an `explain` step in the `add-propagator` skill, and the
    changelog.
    *Done* (2026-12-13). `ARCHITECTURE.md`: the modules of `nucs/solvers/lcg/` in the structure, a section *The solve
    loop of `LcgSolver`* (the literals, the implication trail, the propagation, the decisions, the explanations, the
    analysis, the backjump, the store and its reduction), and an entry in *Explored, not adopted* for the blocking
    literal and the deletion of all the unused clauses (step 23). The `add-propagator` skill: a row for
    `explain_<name>` in its optional declarations, and
    `.claude/skills/add-propagator/references/explain.md` (when to write one, the contract, the
    trap of a loop inside one call, the explanation by deletion, the tests). The changelog: an entry for `LcgSolver`,
    and the result of step 26 in the entry of `--lcg` in place of "under construction". Not in the plan, but needed:
    the documentation for the users (`docs/source`: `solvers.rst`, `minizinc.rst` and the reference of the solvers
    give `LcgSolver` and `--lcg`), and the docstring of `LcgSolver`, which still described step 10.
26. **Release.** Run the `release` skill (a minor version if no signature changed). If gate 3 passed, make LCG the
    default of `fzn-nucs -f` (question 5 of 8.2); the annotated search keeps `BacktrackSolver`.
    *The input of the decision* (2026-12-13, at e6d41741, after step 23): LCG `-f` against `BacktrackSolver` `-f` on
    the 16 medium instances, 120 s, with the harness of the gates (after a run of 15 s that warms the cache, on mains
    power); the files are `results_medium_nucs_e6d41741_step26_{f,flcg}.csv`. With the rule of 7.1 (a proof, then the
    objective, then the time), LCG `-f` has **11 wins, 2 ties, 3 losses**:

    | instance | `BacktrackSolver` `-f` | LCG `-f` |
    |---|---|---|
    | atp-stage2 (min) | 8,066,620 | **8,034,490** |
    | community-detection (max) | 85,715 | **317,476** |
    | filters | the optimum in 0.6 s | the optimum in 0.6 s |
    | gbac (min) | 27,192 | **4,052** |
    | gcc-benchmark | no solution | no solution |
    | kitchen (max) | 403 | **448** |
    | multiple-constant-multiplication (min) | 12, no proof | **the optimum in 54.5 s** |
    | nonogram | no solution | **solved in 29 s** |
    | nside (max) | **4,497** | 2,119 |
    | orthorio (min) | no solution | **62** |
    | rect-euler (min) | 3,764 | **3,328** |
    | saeling (min) | 188 | **173** |
    | sdn-chain (min) | no solution | **the optimum in 17.7 s** |
    | spot5 (min) | **184,313** | 285,305 |
    | surface-based-tsp (min) | no solution | **8,684** |
    | tdtsp (min) | **the optimum in 82 s** | 11,446 |

    On four instances (nonogram, orthorio, sdn-chain, surface-based-tsp), only LCG finds a solution. The three
    losses have three causes: tdtsp makes too few choices per second for its proof (element and the walk of the
    clauses, step 23); spot5 takes another path (clauses of about 280 literals, 500 propagator calls for each choice,
    step 23); nside makes few choices per second, so the cost of LCG for each node weighs most. LCG `-f` gives the
    results of the gate of the reduction by use (step 23) again, except saeling (173 against 175). **Decision** (Yan,
    2026-12-13): LCG becomes the default of `fzn-nucs -f` at this step; the loss of tdtsp is known.
    *The default: done* (2026-12-13). `search_options` resolves the solver with the other defaults of the mode
    (`FREE_SEARCH_LCG`): `LcgSolver` with `-f`, `BacktrackSolver` without it, and the command line wins. `--lcg` is a
    flag with a negative form, as `--last-conflict` is: `--no-lcg` gives the free search of `BacktrackSolver`, and
    `nucs.msc` declares it to MiniZinc. A test runs the four cases on a model that fails; it fails when the default
    is `BacktrackSolver`. The documentation (`minizinc.rst`, `ARCHITECTURE.md`, the `compare-solvers` skill) and the
    changelog say it. *The release* waits for the merge of `lcg` into `main`: a release is cut from `main`, and the
    `release` skill decides the level (the changelog has breaking changes, so a minor version is not possible).

### 7.1 Stages

Each stage ends with a measurement. The next stage starts only if the gate passes. The gates use the 16 medium
instances (120 s), with the same harness as the benchmark above (`rerun_arm.py`), and the examples of `nucs/examples`.

| stage | content | gate |
|---|---|---|
| 1. Infrastructure | `LcgSolver`, `itrail` and reasons, decisions as literals, fallback explanations only, 1UIP analysis, backjumping, clause store with two watched literals. The search heuristics stay as they are. | all the tests of 7.2 pass; on most of the instances that both runs solve, the search tree is smaller than without LCG; on the other instances, the best objective or the time to the first solution is better; the number of nodes per second stays above half of the current rate |
| 2. Exact explanations | the propagators of Part 5, in the order of the table | the learned clauses are shorter (mean length); the results move toward Chuffed with annotations (8 / 4 / 4 against NuCS) |
| 3. Search | activity, saved values, restarts; `fzn-nucs -f` in the LCG mode | the results move toward Chuffed `-f` (13 / 1 / 2 against NuCS) |
| 4. Scale | clause database reduction; explanations for `circuit_chains` and `disjunctive` (`cumulative` if a measurement shows the need) | no loss on atp-stage2 and tdtsp; the memory stays bounded on long runs |
| 5. Release | documentation (`ARCHITECTURE.md`, the `add-propagator` skill: the `explain` step), changelog | — |

Stage 1 is the largest. Its result is also the most informative: if a smaller tree does not appear with naive
explanations on problems like sdn-chain (where 97% of the calls go to a propagator whose exact explanation has one
literal), the cause must be found before stage 2.

### 7.2 Tests

The tests follow the `write-tests` skill: oracles where bugs hide in corners, and solver-level counts.

- **Explanations, by brute force** (one test for each `explain` function). For random small boxes: run the
  propagator; for each literal that it sets, get the explanation; build the box of the root domains cut by the
  explanation; enumerate all the tuples of that box that satisfy the constraint; check that each one satisfies the
  literal. For a failure, check that no tuple satisfies the constraint. This extends
  `PropagatorTest.assert_sound_against_brute_force`.
- **Learned clauses are valid.** On small models whose solutions can be enumerated without LCG, run the LCG search
  and check each learned clause against the solutions that it must keep:
  - in a search for the first solution, every solution;
  - during enumeration, only the solutions not found yet when the clause was learned, because the clauses that come
    from the blocking nogoods (4.7) remove the solutions found before;
  - during optimization, only the solutions better than the best one when the clause was learned, because the
    clauses that come from the objective bound remove the others.
- **Same answers.** The number of solutions with and without LCG is the same on the examples (queens, magic_square,
  langford, and so on). The optimum with and without LCG is the same (golomb, knapsack, tsp gr17, jobshop mt06).
- **Without the JIT.** The suite runs with `NUMBA_DISABLE_JIT=1` (the CI does it on each push).
- **Differential tests against Gecode and Chuffed** on random small FlatZinc instances, as for the index-set bugs.

### 7.3 A debug mode for explanations

A wrong explanation gives a wrong learned clause, and a wrong learned clause removes solutions. The answer is then
wrong, and nothing shows it. This is the largest risk of LCG.

The debug mode checks each explanation when the analysis asks for it. It rebuilds the box of the explanation, and
calls the propagator on it until nothing changes. One call is not sufficient, for two reasons: some propagators are
not idempotent (`idempotent=False` in `register_propagator`), and the box of an explanation is larger than the box at
`REASON_POS`, so one call can set a weaker literal.

- If the propagator sets the literal (or fails), the explanation is correct.
- If it does not, the explanation can still be correct: an exact explanation can use reasoning that the propagator
  does not do. On a small box, the debug mode then enumerates the tuples, as the brute-force test of 7.2 does, and
  decides. On a large box, it reports the explanation as suspicious, not as wrong.

The tests run with this mode on. The production runs run with it off.

### 7.4 Measurements

Follow the method of the earlier performance work:

- Measure the solve time and the wall time separately (the Numba compile cost is per process).
- Use `BacktrackSolver` on the same instance as the control (see below). The order of runs moves the results by
  about 5%.
- Count the nodes, the conflicts, the mean length of the learned clauses and the mean LBD. The time alone does not
  show why a stage helps or not.
- Compare with Chuffed with the same flags (`MZN_SOLVER_PATH` must point to the solvers of the MiniZinc IDE bundle).

**The control.** Rule 5 of `design/benchmarking.md` asks for a control model that the change cannot affect, and says
that no model is safe for a change to the engine. LCG is a change to the engine, but `BacktrackSolver` does not
change at any step of 7.0. Thus the control is the same instance, solved by `BacktrackSolver`, in the same session,
with the two solvers in alternate order:

```
BacktrackSolver  instance    control
LcgSolver        instance    subject
LcgSolver        instance    subject
BacktrackSolver  instance    control
```

- **The same shape.** The control has the same propagators, domains and memory use as the subject. A different
  model can drift in a different way, for example under cache pressure. The same instance cannot.
- **The ratio is the result.** The gates of 7.1 compare LCG with `BacktrackSolver` (for example, the nodes per
  second). When the two run in the same session, the drift of the machine goes out of the ratio. If the control moves
  as much as the subject between two builds, discard the comparison (rule 6 of `design/benchmarking.md`).

Some steps change code that the two solvers share: for example, step 7 adds `SIGN_EXPLAIN` and the `explain` argument
of `register_propagator`. At these steps, the control is also a regression test:

- Its counters must be *the same* as in the baseline of step 2. The counters do not change from run to run: the
  baseline gave the same choice counts as the run of 2026-09-19 on the two medium instances whose search ends
  (atp-stage2: 8,775,827; tdtsp: 2,109,982).
- Its time must stay inside the drift of the order of runs. If it moves more, the shared change has a cost for
  `BacktrackSolver`, which stays the default solver.
- Clear the Numba cache before such a run. The cache keys on the date of the file of the function only (rule 4 of
  `design/benchmarking.md`), so a stale cache can show an unchanged control.

**The baseline of step 2** (commit 613c74d, 2026-11-03). The files are in `~/dev/mzn-challenge/2026/`:

| file | content |
|---|---|
| `results_medium_nucs_613c74d.csv`, `stats_medium_nucs_613c74d.json` | the 16 medium instances, 120 s, annotated search: the reference of gates 1 and 2 |
| `results_medium_nucs_613c74d_f.csv`, `stats_medium_nucs_613c74d_f.json` | the same with `-f`: the reference of gate 3 |
| `baseline_examples_613c74d.jsonl` | all the counters of the 22 examples at their default arguments |
| `baseline_arm.py`, `baseline_examples.py` | the scripts that wrote them |

- `baseline_arm.py` calls `rerun_arm.py` and adds a tag to the names of the files. Without flags, `rerun_arm.py`
  writes over `results_medium_nucs.csv`, the run of 2026-09-19.
- bibd has no default arguments: the baseline uses the instance of the README (`-v 8 -b 14 -r 7 -k 4 -l 3
  --find-all`, 92 solutions, 712 choices).
- magic_square uses `RANDOM_VALUE` with no seed: its counters change from run to run. Compare only its solution
  count.
- Most of the examples end in less than 1 ms. They are good for the checks of equal counters (steps 4 to 6), but not
  to measure the nodes per second (step 5): for that, use tsp (45,208 choices; 35,269 since the `inverse` fix of
  step 5), langford (18,632), golomb (11,241 with its own consistency algorithm, 18,986 with `--consistency-algorithm
  BC`, which `LcgSolver` needs) and the medium instances.
- In the annotated arm, 11 of the 16 medium instances stop at the time limit. For them, gate 1 compares the best
  objective, not the size of the tree. Only atp-stage2, tdtsp and filters end their search.

## Part 8 — Risks and open questions

### 8.1 Risks

| risk | effect | answer |
|---|---|---|
| a wrong `explain` function | wrong answers that look correct | brute-force tests for each `explain`; the debug mode; differential tests |
| naive explanations are too long | the learned clauses prune little; memory grows | exact explanations in the order of Part 5; clause reduction |
| the cost per node in the LCG mode | fewer nodes per second | the gate of stage 1; Chuffed shows that a node rate close to the current one is enough |
| watch lists on large domains | a bound of a large-domain variable can have many watches with different values | it happened: 89% to 93% of the time on the two instances that gate 4 loses; one watch list for each value (4.8, step 23) |
| Numba limits | no dynamic lists in nopython code; no recursion for clause minimization | flat arrays with growth statuses, as today; an explicit stack instead of recursion |
| scope | LCG touches the loop, the search, the optimization and every propagator | the stages; the fallback explanation keeps every propagator working at every stage, also the six with Tier B state (Part 2) |

### 8.2 Questions and decisions

The decisions below were taken on 2026-11-02, except question 2, decided on 2026-12-07.

1. **A separate solver class, or a mode of `BacktrackSolver`?** This design proposes a separate class (3.1), for a
   default path with no cost and no API break.
   **Decision:** a separate class, `LcgSolver`.
2. **Activities in the weights array, or a new argument?** (6.1). The first keeps `SIGN_VAR_HEURISTIC`; the second is
   clearer but is a major version.
   **Decision** (Yan, 2026-12-07): a new argument, `variable_activity`. The first option keeps only the Numba type of
   the signature: `weights.py` reads the increment and its growth from the end of the array, and rescales all the
   cells before them, so the activities would need a new layout, and a custom heuristic that reads the weights would
   still compile but read the wrong cells. With an argument of its own, each array keeps one meaning, and an old
   heuristic fails at compile time. The `Unreleased` section of `main` already has a breaking change
   (`propagator_infos`), so the next release is a major in any case.
3. **`EQ` decisions as two levels** (4.2). Chuffed uses equality literals for this. Two bound literals on two levels
   is correct, but it doubles the levels for value-by-value searches. Also, a learned clause can refute only one
   side of `x = v` at once (4.2), so the search visits the values in a different order.
   **Decision:** stage 1 uses two levels, `[x <= v]` first, which keeps the order of the values of `BacktrackSolver`
   (4.2). Gate 1 measures sdn-chain and mcm, the value-by-value searches, and compares the levels and the conflicts
   with Chuffed. The design changes only if they show a problem.
4. **`regular`: explanation or decomposition?** (5.3).
   **Decision:** the fallback explanation first. Stage 2 measures nonogram. If its clauses stay long, compare the
   MDD-style explanation ([gange-mdd]) with a decomposition into clauses at model build.
5. **Should the LCG mode become the default of `fzn-nucs`** when it wins on the 16 medium instances? And of `-f`
   only, or also of the annotated search?
   **Decision:** the default of `-f` only (6.3). The annotated search keeps `BacktrackSolver`, so it still follows
   the search of the model exactly. A flag of `fzn-nucs` selects LCG for the annotated search.
   *Condition met* (2026-12-13): LCG `-f` wins 11, ties 2 and loses 3 against `BacktrackSolver` `-f` on the 16
   medium instances (step 26 gives the table), and Yan confirmed the change of the default for step 26.
6. **Clause minimization** (removing the literals that the other literals of the clause already imply) is standard in
   SAT solvers ([minisat]). It is not in the stages above.
   **Decision:** stage 4, and only if the mean length of the clauses stays high after the exact explanations of
   stage 2.
7. **The six propagators with Tier B state** (Part 2): `lexleq`, `relation` and four `count_*`. Is a call with the
   block reset to zero a correct explanation for each, or does each need an `explain` function from stage 1?
   **Answer:** a call with the trailed prefix at zero is correct for all six, and the fallback explanation does not
   need that call at all (Part 2 gives the reasons). The LCG mode accepts them from stage 1, and none of them needs
   an `explain` function to be correct.

## Reading list

All the links were checked on 2026-10-02. "Free" means a free copy; the other links go to the publisher by DOI.

### Start here (in this order)

1. [Wikipedia, *Conflict-driven clause learning*][cdcl-wiki]: a short worked example of an implication graph, a
   learned clause and a backjump. Read it first.
2. [Stuckey, *There are no CNF problems*, SAT 2013 invited talk, slides][stuckey-sat2013] (free): from slide 46, LCG
   as "propagation with learning", for people who know propagation.
3. [Ohrimenko, Stuckey, Codish, *Propagation = Lazy Clause Generation*, CP 2007][ohrimenko2007] (free): the first LCG
   paper. Examples 9 and 10 explain a linear constraint.
4. [Stuckey, *Search is Dead, Long Live Proof*, PPDP 2013, slides][stuckey-ppdp2013] (free): 39 of its 68 slides are
   about explanations and nogoods. The CP-SAT documentation calls it a complete presentation of its technology.
5. [Marques-Silva, Lynce, Malik, *Conflict-Driven Clause Learning SAT Solvers*, Handbook of Satisfiability,
   chapter 4, 2009][cdcl-handbook] (free, first edition): the best single survey of conflict analysis, watched
   literals, restarts, heuristics and clause deletion. Use it as the reference for Parts 4 and 6.

A shorter student lecture that goes from CP to SAT to LCG: [Lal, *From CP to SAT*, UPenn CIS 1921, 2024][lal-2024]
(free).

### CDCL foundations

- [Marques-Silva, Sakallah, *GRASP*, IEEE Transactions on Computers 48(5), 1999][grasp]: the origin of conflict
  analysis, UIPs and backjumping. Free conference version: [ICCAD 1996][grasp-free].
- [Moskewicz, Madigan, Zhao, Zhang, Malik, *Chaff*, DAC 2001][chaff]: two watched literals and VSIDS.
  Free: [PDF][chaff-free].
- [Eén, Sörensson, *An Extensible SAT-solver* (MiniSat), SAT 2003][minisat]: the clearest blueprint of a CDCL loop,
  and the base of the first LCG solvers. Free: [extended version][minisat-free].

### LCG

- [Ohrimenko, Stuckey, Codish, *Propagation via lazy clause generation*, Constraints 14(3), 2009][ohrimenko2009]: the
  journal version of the main paper.
- [Feydy, Stuckey, *Lazy Clause Generation Reengineered*, CP 2009][feydy2009]: the architecture of a SAT engine inside
  a CP solver, with lazy explanations. It is the closest to this design.
- [Stuckey, *Lazy Clause Generation: Combining the Power of SAT and CP (and MIP?) Solving*, CPAIOR 2010][stuckey-cpaior2010]:
  a 5-page overview.
- [Chu, *Improving Combinatorial Optimization*, PhD thesis, University of Melbourne, 2011][chu-thesis] (free): by the
  author of Chuffed.
- [Lecoutre, Saïs, Tabary, Vidal, *Recording and Minimizing Nogoods from Restarts*, JSAT 1, 2007][lecoutre-jsat]: the
  CP way to nogoods without explanations (the "stage 1" that the gate data made less useful). Free: the shorter
  [IJCAI 2007 version][lecoutre-ijcai].

### Explanations of constraints

- Linear: [ohrimenko2007] (examples 9 and 10), and [Achterberg, *Conflict analysis in mixed integer programming*,
  Discrete Optimization 4(1), 2007][achterberg].
- Alldifferent: [Downing, Feydy, Stuckey, *Explaining alldifferent*, ACSC 2012][downing-alldiff], and
  [*Explaining Flow-Based Propagation*, CPAIOR 2012][downing-flow].
- Regular and MDDs: [Gange, Stuckey, Szymanek, *MDD propagators with explanation*, Constraints 16(4), 2011][gange-mdd].
- Unary resource (`disjunctive`): [Vilím, *Computing Explanations for the Unary Resource Constraint*, CPAIOR
  2005][vilim-unary] (free).
- Cumulative: [Schutt, Feydy, Stuckey, Wallace, *Explaining the cumulative propagator*, Constraints 16(3),
  2011][schutt-cumulative], and [Schutt, Feydy, Stuckey, *Explaining Time-Table-Edge-Finding Propagation*, CPAIOR
  2013][schutt-ttef].
- Circuit: [Francis, Stuckey, *Explaining circuit propagation*, Constraints 19(1), 2014][francis-circuit] (free). It
  is directly about the rules that `circuit_chains` uses.
- Element: no dedicated paper was found.

### Search and the clause database

- [Liang, Ganesh, Poupart, Czarnecki, *Learning Rate Based Branching Heuristic for SAT Solvers* (LRB), SAT
  2016][lrb] (free): compares LRB, VSIDS and CHB.
- [Liang et al., *Exponential Recency Weighted Average Branching Heuristic for SAT Solvers* (CHB), AAAI 2016][chb]
  (free).
- [Audemard, Simon, *Predicting Learnt Clauses Quality in Modern SAT Solvers*, IJCAI 2009][glucose] (free): the LBD
  and the clause reduction of Glucose.
- [Biere et al., CaDiCaL, source code][cadical] (free): the reduction keeps a clause that the search used since the
  last reduction (its `used` mark), the model of the reduction by use of 6.4.

### Data structures

- [Myers, *An applicative random-access stack*, Information Processing Letters 17(5), 1983][myers1983]: the
  skew-binary jump pointers of 4.9, with a search in O(log n) on a linked list.

### Solver code

- [Chuffed][chuffed]: the reference LCG solver, in C++, MIT license. Read it for the details that the papers leave out.
- [OR-Tools CP-SAT, README][cpsat-readme]: CP-SAT describes itself as a CP solver with clause learning on top of a
  SAT solver.

## Glossary

| term | meaning |
|---|---|
| assertion level | the level to which the solver jumps after a conflict; the learned clause then forces one literal |
| asserting clause | a learned clause with exactly one literal of the current level |
| backjumping | going back more than one level, past the decisions that had no part in the conflict |
| bound literal | `[x >= v]` or `[x <= v]` |
| CDCL | conflict-driven clause learning, the algorithm of modern SAT solvers |
| clause | a disjunction of literals |
| conflict | a failure found by a propagator or by a clause |
| decision level | the number of decisions on the current path; 0 is the root. The code calls it the choice point (`choicepoint_top`) |
| explanation | a set of true literals that force a literal through one constraint |
| first UIP (1UIP) | the literal of the current level, closest to the conflict, through which all the paths from the decision to the conflict go |
| implication trail | the ordered list of the literals that became true, with their levels and reasons |
| LBD | literal block distance: the number of distinct levels in a clause; a low LBD predicts a useful clause |
| LCG | lazy clause generation: CDCL inside a CP solver, with clauses made from explanations during the search |
| learned clause | a clause that conflict analysis adds to the problem |
| literal | a fact about the domains that is true, false or unassigned at a node |
| naive explanation | all the current bounds of the variables of a propagator; always correct, often long |
| nogood | a conjunction of literals that must not all hold; the negation of a clause |
| phase saving | choosing the value side that a variable had the last time |
| reason | what made a literal true: a decision, a propagator, a learned clause or a root fact |
| restart | going back to the root, keeping what was learned |
| unit propagation | setting the last literal of a clause whose other literals are all false |
| VSIDS | variable state independent decaying sum: the activity-based variable choice of Chaff |
| watched literals | the two literals of a clause that the solver watches; it visits the clause only when one of them becomes false |


[cdcl-wiki]: https://en.wikipedia.org/wiki/Conflict-driven_clause_learning
[stuckey-sat2013]: https://www.cs.helsinki.fi/group/sat2013/slides/SAT2013-stuckey.pdf
[ohrimenko2007]: https://people.eng.unimelb.edu.au/pstuckey/papers/cp07a.pdf
[stuckey-ppdp2013]: https://people.eng.unimelb.edu.au/pstuckey/PPDP2013.pdf
[cdcl-handbook]: https://www.cs.princeton.edu/~zkincaid/courses/fall18/readings/SATHandbook-CDCL.pdf
[lal-2024]: https://cis.upenn.edu/~cis1921/files24/lecture10/LECTURE_10_SLIDES.pdf
[grasp]: https://doi.org/10.1109/12.769433
[grasp-free]: https://www.cs.cmu.edu/~emc/15-820A/reading/grasp_iccad96.pdf
[chaff]: https://doi.org/10.1145/378239.379017
[chaff-free]: https://www.princeton.edu/~chaff/publication/DAC2001v56.pdf
[minisat]: https://doi.org/10.1007/978-3-540-24605-3_37
[minisat-free]: http://minisat.se/downloads/MiniSat.pdf
[ohrimenko2009]: https://doi.org/10.1007/s10601-008-9064-x
[feydy2009]: https://doi.org/10.1007/978-3-642-04244-7_29
[stuckey-cpaior2010]: https://doi.org/10.1007/978-3-642-13520-0_3
[chu-thesis]: https://hdl.handle.net/11343/36679
[myers1983]: https://doi.org/10.1016/0020-0190(83)90106-0
[lecoutre-jsat]: https://doi.org/10.3233/SAT190009
[lecoutre-ijcai]: https://www.cril.univ-artois.fr/~sais/papers/IJCAI2007NRR.pdf
[achterberg]: https://doi.org/10.1016/j.disopt.2006.10.006
[downing-alldiff]: https://research.monash.edu/en/publications/explaining-alldifferent/
[downing-flow]: https://doi.org/10.1007/978-3-642-29828-8_10
[gange-mdd]: https://doi.org/10.1007/s10601-011-9111-x
[vilim-unary]: https://vilim.eu/petr/cpaior2005.pdf
[schutt-cumulative]: https://doi.org/10.1007/s10601-010-9103-2
[schutt-ttef]: https://doi.org/10.1007/978-3-642-38171-3_16
[francis-circuit]: https://people.eng.unimelb.edu.au/pstuckey/papers/explainingcircuit.pdf
[lrb]: https://cs.uwaterloo.ca/~ppoupart/publications/sat/learning-rate-branching-heuristic-SAT.pdf
[chb]: https://cs.uwaterloo.ca/~ppoupart/publications/sat/sat-erwa.pdf
[glucose]: https://www.ijcai.org/Proceedings/09/Papers/074.pdf
[cadical]: https://github.com/arminbiere/cadical
[chuffed]: https://github.com/chuffed/chuffed
[cpsat-readme]: https://github.com/google/or-tools/blob/stable/ortools/sat/README.md
