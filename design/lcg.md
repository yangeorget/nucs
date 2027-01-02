# Lazy clause generation

This document describes how `LcgSolver` works, and why it works in this way. It is written for a reader who knows
classical constraint programming (propagation, search, Gecode and Choco internals) but not lazy clause generation (LCG)
or SAT solving. [Part 1] explains the concepts, with a worked example. The other parts describe the code.

For the first view of the parts, read
[The solve loop of `LcgSolver`](../ARCHITECTURE.md#the-solve-loop-of-lcgsolver) in `ARCHITECTURE.md`. The modules are
in `nucs/solvers/lcg/`:

| module | subject | sections |
|---|---|---|
| `literals.py` | the bound literals | [1.2], [3.2] |
| `implication_trail.py` | each bound change of the path, with its reason | [3.3], [3.4], [4.9] |
| `lcg_algorithm.py` | the propagation loop | [4.1] |
| `decisions.py` | the decisions as literals, and the assumptions | [4.2], [4.7] |
| `explanations.py` | the explanation of a row, and its debug check | [4.3], [7.3] |
| `conflict_analysis.py` | the first unique implication point | [1.6], [4.5] |
| `clause_store.py` | the clauses of the problem and the learned clauses, their propagation and their reduction | [3.5], [4.4], [4.8], [6.4] |
| `lcg_solver.py` | the search loop, and what follows a conflict | [4.6], [4.7] |

**The numbers of the sections.** The code refers to the sections by number, so do not change a number. They are the
numbers of the [proposal](proposals/lcg.md), which had more parts: this is why Part 2 and the sections 7.0, 7.1 and 7.4
are not here. The proposal is frozen. It has the reasons for LCG, the steps of the implementation, the measurements and
the variants that lost.

## Contents

- [Part 1 — The concepts](#part-1--the-concepts)
- [Part 3 — The data structures](#part-3--the-data-structures)
- [Part 4 — The algorithms](#part-4--the-algorithms)
- [Part 5 — Explanations, propagator by propagator](#part-5--explanations-propagator-by-propagator)
- [Part 6 — Search with learning](#part-6--search-with-learning)
- [Part 7 — Tests and the debug mode](#part-7--tests-and-the-debug-mode)
- [Reading list](#reading-list)
- [Glossary](#glossary)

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
intervals ([Interval domains](data-layout.md#interval-domains)). Thus NuCS needs only
bound literals. That is a real simplification, and [Part 3] depends on it.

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

Each decision opens a new **decision level**. The root is level 0, the first decision is level 1, and so on. In
`LcgSolver`, the decision level is the depth of the choice-point stack (`choicepoint_top`), because each level
has one choice point ([4.2]). This is not true in `BacktrackSolver`: there, an `EQ` decision inside the domain parks
two alternatives and pushes two choice points (`branch` in `choicepoints.py`). The code uses only the name of the
choice point: a row of the implication trail holds its `CHOICEPOINT`, the value of `choicepoint_top` when the row is
written, and level `L` starts at the mark `CHOICEPOINT_ITRAIL_MARK` of choice point `L - 1` ([3.3]).

The **implication trail** is the list of all the literals that became true, in the order in which they became true.
Each entry records:

- the literal (for example `[x >= 3]`),
- its decision level,
- its **reason**: a decision, a propagator, or a learned clause.

NuCS has two trails. The *undo* trail (`utrail_*` in the code) restores the state: it records the old value of a memory
cell, only the first time that the cell changes at a choice point. LCG needs every change, in order, with its reason.
The *implication trail* (`itrail_*`, [3.3]) records them.

### 1.5 Explanations

An **explanation** of a literal `l` is a set of literals, all true *before* `l`, which together force `l` through one
constraint. Example: the propagator of `x + y <= 10` sets `[x <= 6]` because `y >= 4`. The explanation is `[y >= 4]`.
It gives the clause `[y <= 3] or [x <= 6]`, which is true in all solutions.

An explanation must be **correct**: the literals of the explanation must force `l` through the constraint alone, in
every state where they hold. An explanation should also be **small**: a short explanation gives short learned
clauses, and short clauses prune more.

There is always a correct explanation, the **naive explanation**: the current bounds of *all* the variables of the
propagator. It is correct for any sound propagator, but it is long. NuCS uses it as the fallback ([4.3]), so that LCG
works with every propagator.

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
stronger form. Thus a choice point of `LcgSolver` parks no alternative ([4.2], [4.6]).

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

The learning gives a part of the gain, and the search that uses the learning gives the rest
([Why LCG](proposals/lcg.md#why-lcg) has the measurements).

### 1.10 Clause database reduction

The solver learns one clause at each conflict. After millions of conflicts, the clauses use much memory and slow the
propagation. Thus the solver deletes the clauses that do not seem useful. A good measure is the **LBD** (literal block
distance): the number of distinct decision levels in a clause. Clauses with a low LBD are kept ([glucose]). Another
measure is the use of the clause since the last reduction ([cadical]). NuCS uses the two ([6.4]).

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

## Part 3 — The data structures

### 3.1 A separate solver path

`LcgSolver` is a separate solver class, with its own compiled search loop (`run_search_loop` in `lcg_solver.py`) and its
own propagation loop (`lcg_algorithm`). It shares the propagators, the heuristics, the state, the undo trail, the
stack of the choice points and the restarts with `BacktrackSolver`, through their common base class `TreeSearchSolver`
(`tree_search_solver.py`). The two loops also share their inline steps (`propagation_steps.py`, `search_steps.py`).

- **`BacktrackSolver` pays nothing for the learning.** A flag tested in `tighten_at` would add arguments and branches to
  the hottest loop of the solver.
- **The cost is some duplicated code**: the two loops themselves.
- **`LcgSolver` takes no custom consistency algorithm.** Its propagation is always bound consistency: a custom algorithm
  (`register_consistency_algorithm`) gives no reason for the bounds that it changes.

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
| `itrail` | `(L, ITRAIL_WIDTH)` | int32 | one row for each bound change, in the columns below |
| `itrail_top` | `(1,)` | int32 | the number of rows in use |
| `itrail_last` | `(2 * domain_nb,)` | int32 | for each `var_side`, the row of its last change, `-1` when the bound has its root value |
| `choicepoints[:, CHOICEPOINT_ITRAIL_MARK]` | `(H,)` | int32 | for each choice point, the number of rows when it branched |

The columns have the prefix `ITRAIL_` in the code, and the text below leaves it out when it is clear.

| column of `itrail` | holds |
|---|---|
| `ITRAIL_VAR_SIDE`, `ITRAIL_VALUE` | the new bound: "the literal `(VAR_SIDE, VALUE)` became true here" |
| `ITRAIL_PREV` | the row of the previous change of the same `var_side`, or `-1` |
| `ITRAIL_CHOICEPOINT` | the value of `choicepoint_top` when the row was written: its decision level |
| `ITRAIL_REASON_KIND`, `ITRAIL_REASON_DATA`, `ITRAIL_REASON_POS`, `ITRAIL_REASON_VAR_IDX` | the reason ([3.4]) |
| `ITRAIL_NODE` | the last node of watches that is false at the value of the row ([4.8]) |
| `ITRAIL_JUMP`, `ITRAIL_SPAN` | a pointer down the chain, and the number of steps that it crosses ([4.9]) |

- **A row makes true each weaker literal on the same bound**: after `[x >= 5]`, `[x >= 4]` is true too.
- **The rows of one bound make a chain**, through `PREV`. The value of a bound at an earlier row `t` is the value of the
  last row of the chain before `t`, or the root value.
- **The rows of a choice point are contiguous.** Those of choice point `c` start at the mark of choice point `c - 1`,
  and at row 0 for `c = 0` (`itrail_start`).

**The implication trail is not the undo trail.** The undo trail skips a write to a cell that it already saved at the
current choice point (the write barrier in [choicepoints.md](choicepoints.md#the-write-barrier)). That is correct for an
undo log, but conflict analysis needs every change. The undo trail restores `state`; the implication trail only records.

**Writes.** Each call of `tighten_at` in the LCG loop adds one row for each bound that it moves: zero, one or two rows,
because `tighten_at` writes the two bounds together. The write-back puts the final bounds of one propagator call in the
state, so a call that moves a bound several times internally adds only one row for it.

**Backjumping to level `L`.** `itrail_pop` removes the rows down to `choicepoints[L, CHOICEPOINT_ITRAIL_MARK]`, as
`utrail_undo` goes down to `CHOICEPOINT_UTRAIL_MARK` of the same row. For each removed row, it sets
`itrail_last[VAR_SIDE] = PREV`: one step for each removed row, the same as for the undo trail.

**The root.** At each return to the root, `itrail_root` builds the trail again. It is then empty, but for one row for
each bound that is not at its initial value: only the bound of the objective can be. The unit clauses then add their
rows ([4.7]).

**Size.** The implication trail holds only the changes on the current path. It starts with at least 65,536 rows and
doubles when it is full. No propagation step has a fixed number of rows, so `lcg_algorithm` makes sure before each call
that the rows of the call fit, with the rows of the step that follows the propagation (`ITRAIL_STEP_ROW_NB`). If they
do not, it returns `PROBLEM_ITRAIL_FULL` with the propagator still in the queue, and the search continues there after
the growth.

### 3.4 Reasons

| `REASON_KIND` | `REASON_DATA` | `REASON_POS` | `REASON_VAR_IDX` | meaning |
|---|---|---|---|---|
| `REASON_DECISION` | — | — | — | a decision of the search, or an assumption ([4.7]) |
| `REASON_PROPAGATOR` | the propagator | the first row of the propagator call | the index of the variable among the variables of the propagator | a propagator made the change |
| `REASON_CLAUSE` | the clause | — | — | a learned clause made the change |
| `REASON_ROOT` | — | — | — | a fact that holds for the rest of the search, for example the bound of the best objective ([4.7]); never explained |

`REASON_POS` is what makes lazy explanations possible. To explain a change, the solver needs the bounds that the
propagator *read* when it made the change. These are the bounds of its variables at row `REASON_POS`. The solver
rebuilds them from the chains (`bound_at`, [4.9]). It does not store a copy of the domains for each call.

`REASON_VAR_IDX` is necessary because a propagator can have a variable twice. In magic_sequence, `count_eq` has `x[i]`
in its list and as its count, and it can narrow one copy and not the other. The write-back puts the two copies into
one variable, so `VAR_SIDE` does not tell which copy the call narrowed. An exact explanation needs it: the reason of
`[x1 >= 1]` is not the same for `x1` as an element of the list and for `x1` as the count.

### 3.5 The clause store

The store holds the clauses of the problem and the learned clauses. They are in flat arrays, CSR style, as the
propagator tables are:

| array | shape | dtype | holds |
|---|---|---|---|
| `clause_lits` | `(C_LITS, 3)` | int32 | the literals of all the clauses, concatenated: `[VAR_SIDE, VALUE, NODE]`; `LIT_NODE` is the node of the literal ([4.8]), `-1` when it has had no watch since the last rebuild |
| `clause_start` | `(C + 1,)` | int32 | for each clause, its first literal; the clause ends where the next one starts |
| `clause_lbd` | `(C + 1,)` | int32 | the LBD of each clause ([1.10]) |
| `clause_used` | `(C + 1,)` | uint8 | 1 for each clause that set a literal or failed since the last reduction ([6.4]) |
| `watches` | `(2 * C,)` | int32 | for each watch, the next watch of the same node. Clause `c` owns the watches `2c` and `2c + 1`, on its first two literals |
| `nodes`, `bound_head`, `bound_start` | | int32 | the watch lists, one node for each value of a bound ([4.8]) |
| `unit_lits` | `(U, 2)` | int32 | the clauses with one literal: `[VAR_SIDE, VALUE]`; they have no watches ([4.7]) |
| `store_top` | `(STORE_WIDTH,)` | int64 | the numbers of clauses, literals, unit clauses and nodes in use, and the number of conflicts at the next reduction |

**Which bound wakes which watch.** A literal `[x >= v]` becomes false when the *upper* bound of `x` goes below `v`.
Thus its watch belongs to the bound `(x, MAX)`. A literal `[x <= v]` becomes false when the lower bound goes above `v`;
its watch belongs to `(x, MIN)`.

**Growth.** The search adds a clause at each conflict. When an array has no room for one more clause of the largest
length, the conflict stays pending, the compiled loop returns `SOLVER_CLAUSES_FULL`, and the solver doubles the arrays
that are full. The reduction ([6.4]) compacts the store at once: it moves the clauses that it keeps down, so no
clause is marked as deleted.

**Why the clauses are not propagators.** A clause is a constraint, so it could be a propagator: `BacktrackSolver`, which
has no store, gets the clauses of a FlatZinc model as sums (`_post_clause`). The store is better for five reasons. The
first two are for all the clauses, the others for the learned ones:

1. **Wake-up.** The engine wakes a propagator on each `MIN` or `MAX` change of each of its variables. A clause can
   only become unit or fail when one of its literals becomes false: `[x >= 5]` only when `x.max` goes below 5. With
   two watched literals, the solver visits a clause only for its two watches, and only when the bound passes their
   values. The events of NuCS have no threshold, so a clause propagator would run on each bound change of each of its
   variables, and most of these calls would do nothing.
2. **The cost of a call.** The engine spends about 110 ns around each propagator call: the queue, the statistics,
   the gather, the dispatch and the write-back
   ([the engine around each call](proposals/engine-per-call-overhead.md)). A watch visit is a few loads, and a CDCL
   solver makes millions of them.
3. **Static tables.** `Problem` builds `propagator_variables`, `offsets`, `triggers` and the state blocks once. The
   search adds a clause at each conflict, and the reduction deletes many of them. As propagators, each addition and
   each deletion would rebuild these tables and make the trigger lists longer, and the trigger lists are on the hottest
   path of the engine.
4. **No work on backtrack.** The two watches of a clause stay correct after a backtrack, so nothing goes on the
   trail. A clause propagator with trailed state would put its state on the undo trail at each call.
5. **The weights of dom/wdeg.** The weights are kept for each propagator. With learned clauses as propagators, the
   failures of the clauses would go into dom/wdeg, and a variable would get more weight because it is in more
   learned clauses. The activities of [3.6] are kept separately for this reason.

A middle way is one propagator that holds the whole store, as `PropNogoods` does in Choco. In NuCS, that propagator
would need to know which bounds changed, to visit only their watches. NuCS gives no delta to a propagator, because a
delta was [measured slower](experiments.md#giving-the-propagator-a-record-of-the-changes). The implication trail is a
delta for the clauses only, and the propagators do not pay for it.

**The clauses of the problem** come from the `clauses` parameter of `LcgSolver`: the FlatZinc adapter gives it the
clauses of the model ([the measurements](experiments.md#the-clauses-of-the-model-in-the-clause-store)), and redundant
clauses for some of its tables ([5.4]). The degree and the failure weight of a variable count its propagators, so they
do not see these clauses: when the search of the model reads one of the two (`DEGREE_SELECTORS`), the adapter keeps the
clauses of the model as propagators, and adds no redundant one. The free search reads none of them, so a selector of the
model changes nothing there. The clauses of the model are not redundant, so three rules apply:

- **Each search loads them again** (`_store_problem_clauses`), because a new search empties the store ([4.7]).
- **The reduction never deletes them**: they have the LBD of the nogoods of the decisions ([6.4]).
- **They are simplified one time, with the root domains** (`simplify_clauses`). The watches of a clause must be on
  literals that are not false at the root, because no row of the trail tells that such a literal is false. A clause with
  one literal left goes to `unit_lits`, and a clause with no literal left gives a unit clause that is false at the root.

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

1. **The learned clauses propagate first.** Before the loop pops the next propagator, `propagate_clauses` visits the
   watches that the last bound changes made false ([4.4]). Clause propagation is cheap and often fails early, so it has
   the highest priority, as the SAT part has in LCG solvers ([feydy2009]). There is no separate queue of bounds: the
   implication trail is the queue, and `clause_head` is its first row that the walk has not visited.
2. **Before the call of a propagator**, the loop keeps the current number of rows as the `REASON_POS` of the call.
3. **In the write-back**, each moved bound adds a row to `itrail` with `REASON_PROPAGATOR`, the propagator, the
   `REASON_POS` and the index of the copy (`update_domains_with_reasons`). When the propagator has a variable more than
   once, `update_domains_of_copies_with_reasons` also intersects the copies.

When a propagator or a clause fails, the loop writes the conflict in `pending_conflict`: its kind, the propagator or the
clause, and the number of rows when the bounds were read. The analysis ([4.5]) can then ask for the explanation of the
failure. A write-back of copies can fail after it wrote rows, so this number is not always the number of rows in use.

With no learned clause, the search and the counters are those of `bc_algorithm`.

### 4.2 Decisions

Each decision is **one literal** on its own decision level. The domain heuristics stay as they are, and
`decision_literal` maps their results to literals:

| heuristic result | decision literal(s) |
|---|---|
| `DECISION_LE` at `v` | `[x <= v]` |
| `DECISION_GT` at `v` | `[x >= v + 1]` |
| `DECISION_EQ` at `v`, `v` = min | `[x <= v]` |
| `DECISION_EQ` at `v`, `v` = max | `[x >= v]` |
| `DECISION_EQ` at `v`, other `v` | `[x <= v]` on one level, then `[x >= v]` on the next level |

The choice point holds only the marks of the two trails. It parks **no alternative**: the learned clause replaces the
refutation ([1.7]).

**The second literal of an interior `EQ`** waits in `pending_lit` while the first one propagates. The propagation of
`[x <= v]` can change `x`. Then:

- if `[x >= v]` is already true (`x` is fixed to `v`), the solver opens no second level;
- if `[x >= v]` is false (the propagation lowered `x.max` below `v`), the solver opens no second level, and asks the
  heuristics for a new decision.

The solver does not apply `x = v` at once, as `branch` of `BacktrackSolver` does: the first level must end at a fixpoint
of the propagation of `[x <= v]`, or a conflict that needs only `[x <= v]` has no literal at the level of the conflict,
and the 1UIP analysis finds no UIP ([4.5]). This also lets one failure of `[x <= v]` refute `v` and the values below
`v`.

**The order of the two literals.** `[x <= v]` comes first so that the search visits the values in the order of
`BacktrackSolver`: `v`, then the values below `v`, then the values above `v`. A conflict under the second level, with
the decision `[x >= v]` as UIP, gives a clause that asserts `[x <= v - 1]` at the first level, so the values below `v`
come next. The values above `v` come when a later conflict refutes `[x <= v]` itself, so the search stays complete.

`STATS_IDX_SOLVER_CHOICE_NB` counts the decision literals, so an interior `EQ` can count two choices.

### 4.3 Explanations

A propagator can give an explain function to `register_propagator` (`explain_fct`). Its signature is `SIGN_EXPLAIN`
(`propagators.py`): it gets the bounds that the call read, the parameters and the literal to explain, and it writes one
row `[EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE]` for each literal of the explanation. The `add-propagator` skill
gives [the contract](../.claude/skills/add-propagator/references/explain.md) and tells how to write one. The rules that
the analysis needs:

- The explanation must be correct for the **weakest** literal that the analysis asks for. The analysis can ask for
  `[x >= 4]` when the propagator set `[x >= 6]`. A weaker literal often has a shorter explanation.
- The literals of the explanation must be true in the bounds that the call read. The explanation can use only these
  bounds, never a bound that the same call set. A propagator that loops inside one call must take this into account
  ([5.2]).
- With the index `-1`, the function explains a failure: the literals that it writes must not all hold.
- The function does not get the state block of the propagator, which has the values of the current node and not those of
  the call. A function that calls the propagator uses a scratch block at zero. This is correct on any box: zero is the
  value of the block at the root, and a call at the root must be correct on any initial domains.

**The naive explanation.** A propagator without an explain function gets `explain_naive`: the two bounds of each of its
variables. This is correct for every sound propagator. The reason: the propagator removed no solution of its constraint
in the box of these bounds. Thus, in every state inside that box, the constraint forces the same literal (or the same
failure). The naive explanation needs no monotonicity and no idempotence. It is only long. It is also correct for a
propagator with a trailed state block
([Trailed cells](propagators.md#trailed-cells)): the trailed cells hold
only facts that the domains of the path made true, so they are still true in the box of the call.

**What the solver does.** `explain_propagator` rebuilds the bounds of the variables at `REASON_POS`, and calls the
explain function. `explanation_literals` then changes the rows into literals, and removes those that are true at the
root, for each explain function. This happens only during conflict analysis, and only for the rows that the analysis
visits. The cost of the rebuild is one search on a chain for each bound of the propagator ([4.9]).

### 4.4 Clause propagation

`propagate_clauses` takes the rows of the implication trail from `clause_head`. For each row, it visits the watches that
the change of the bound makes false ([4.8] tells how it finds them). For each of these watches:

1. If the other watched literal is true, the clause holds: go to the next watch.
2. Else, look in the clause for another literal that is not false. If there is one, move the watch to it.
3. Else, if the other watched literal is false, the clause fails: a conflict.
4. Else, the other watched literal must become true: `assert_literal` sets it, with `REASON_CLAUSE`.

The rows that step 4 adds are at the end of the trail, so the same walk visits them later. Steps 3 and 4 mark the
clause as used ([6.4]).

The propagation stops at a failure, or when the trail has no room for one more row. The next call then visits the same
row again from its start: a second visit changes nothing that the first one did.

The explanation of a change by a clause is the negation of the other literals of the clause. It needs no explain
function.

### 4.5 Conflict analysis

`analyze_conflict` takes a conflict, and returns a learned clause, the level of the conflict, the assertion level and
the LBD. There are four kinds of conflicts:

| kind | nogood |
|---|---|
| `CONFLICT_PROPAGATOR` | the explanation of the failure of a propagator |
| `CONFLICT_CLAUSE` | the negations of the literals of the clause that failed |
| `CONFLICT_LITERAL` | the explanation of one literal that must not hold: the negation of the bound of the objective, after a solution ([4.7]) or when this bound fails at the level of a backjump ([4.6]) |
| `CONFLICT_DECISIONS` | the decisions of the path: after a solution of an enumeration ([4.7]), or after a wrong explanation (below) |

```
analyze(conflict):
    mark(each literal of the nogood of the conflict)
    if no literal is marked: the clause is empty, and no solution is left
    level = highest level among the marked literals
    walk the rows of itrail from the last one down, while they are of this level:
        if the row is the row of a marked literal:
            if it is the only marked literal of the level that is left:
                the first UIP is this literal; stop
            unmark it, and mark(each literal of its explanation)
    learned clause = negation of the marked literals, with that of the UIP first
    assertion level = highest level among the literals other than the UIP, or 0

mark(literal):
    find the row that made the literal true: the FIRST row of the chain of its bound with a value at least as strong
    if there is no such row, or the row is not before the explained call: the explanation is wrong
    if the row has level 0, or REASON_ROOT: drop the literal (it is always true)
    merge it with a marked literal of the same bound: keep the stronger one
```

Four points are specific to bound literals and to NuCS:

- **The row of a literal is the first row that made it true** (`first_row`), not the last change of the bound.
  `[x >= 3]` became true at the first row of the chain of `(x, MIN)` with a value of at least 3. A later row that set
  `[x >= 5]` has nothing to do with `[x >= 3]`. Using the wrong row gives wrong levels, and wrong assertion levels.
- **Several literals on one bound merge into one.** In a nogood, `[x >= 2]` and `[x >= 3]` together mean `[x >= 3]`.
  Thus one mark for each bound is sufficient (`marks`), and a learned clause has at most one literal for each bound.
- **A conflict can have no literal of the current level.** Example: the objective became fixed at a lower level than
  that of the solution. The level of the analysis is thus the highest level of the nogood, not the current level.
- **A level with several decisions can have no UIP.** Only the level of the assumptions has several ([4.7]). The
  decisions stay in the nogood, and the clause is valid but asserts no literal.

The marks are flat arrays and the walk follows the trail, so there is no recursion and no allocation. A UIP always
exists on a level with one decision, because all the paths of the level start at this decision.

The analysis also raises the activity of each variable that it marked ([6.1]).

**A wrong explanation.** When a literal of an explanation was not true when the call read the bounds, dropping it could
remove solutions, so the analysis gives no clause. The debug mode stops the search ([7.3]). Else the conflict becomes
the nogood of the decisions, which is always valid.

### 4.6 Backjumping

`learn_and_backjump` does the work that follows a conflict. With the assertion level `L`:

1. If the store has no room for one more clause, return: the conflict stays pending while the store grows ([3.5]).
2. Analyze the conflict ([4.5]). If the clause is empty, the problem has no (more) solutions.
3. Add the clause to the store. A clause with one literal goes into `unit_lits` ([4.7]).
4. Go back to level `L` (`backjump`). `utrail_undo` goes down to `choicepoints[L, CHOICEPOINT_UTRAIL_MARK]`, the size
   just before the decision of level `L + 1`: this restores `state` to the end of level `L`. The mark of the choice
   point that opened level `L` (index `L - 1`) is one level too low: it would also undo the decision of level `L`.
   `itrail_pop` goes down to the other mark of the same row ([3.3]), `clause_head` comes down with it, and a pending
   literal ([4.2]) is dropped. Before this, the solver saves the values of the variables that it unbinds ([6.2]).
5. Set the asserting literal (the negation of the UIP). `attach_clause` links the two watches of the clause, on the
   asserting literal and on the literal that became false last, and sets the asserting literal with `REASON_CLAUSE`. For
   a clause with one literal, `L` is 0, and the literal gets `REASON_ROOT`: if it is false there, no solution is left.
6. Apply the bound of the objective again ([4.7]).
7. If all the literals of the clause are false, or if the bound of the objective fails, this is a new conflict: go back
   to step 1.

The propagation then continues at level `L`.

### 4.7 Optimization and enumeration

- **Optimization.** When a solution with objective `f` is found (minimization), the bound `[obj <= f - 1]` holds for
  the rest of the search. It cannot be a row of level 0: a write made deep in the tree is on the undo trail, and a
  backjump removes it. Thus the solver applies the bound again after each backjump, and at the root after each restart.
  Each application adds a row with `REASON_ROOT` at the current level. The analysis drops such a row as it drops a
  level-0 fact ([4.5]), and a backjump below it removes it.

  With `OPTIM_PRUNE`, the solution is a conflict: `[obj >= f]` must not hold. The nogood is the *explanation* of this
  literal, not the literal itself, which would be its own UIP: the search would then jump back to the root after each
  solution. The analysis learns why `obj` was so large, and decides how far to go back. With `OPTIM_RESET`, the search
  goes back to the root after each solution and applies the bound there; the learned clauses stay.
- **Enumeration.** After a solution, the nogood is the set of the decisions of the current path. The learned clause is
  the only record that the search found the solution, so the reduction never deletes it ([6.4]). Enumeration stays
  complete, and no solution comes twice.
- **Restarts.** A restart is in effect a backjump to level 0. The learned clauses and the activities stay. But the
  level-0 facts that the search learned do not stay: `_reset_to_root` writes the initial domains back into `state`. The
  propagation at the root finds again the facts that come from the propagators and from the clauses with two or more
  literals. It does not find the clauses with one literal: they have no second watch, and nothing wakes them. Thus
  `unit_lits` keeps them ([3.5]), and `_record_root` applies them again after each reset, before the root propagation
  (`apply_units`). Without this, the solver of [1.11] would forget `v = 0` at the first restart.
- **A new search** empties the store of its learned clauses. Such a clause is valid only in the search that learned it: it
  can remove the solutions found before it, or those not better than the best one. The clauses of the problem stay
  ([3.5]).
- **Neighborhoods** (Large Neighborhood Search). A fixing at the root would be a fact of level 0, and a clause learned
  from it would remove solutions of the next neighborhoods. Thus the fixings are **assumptions**, as in MiniSat: at
  level 0, before the decisions of the heuristics, `decide_assumptions` fixes all the variables of the neighborhood with
  `REASON_DECISION` rows. A learned clause then has the negation of each fixing that it uses, so it stays true in the
  next neighborhoods, and the empty clause still proves the optimum.

  All the fixings are on *one* level, so that a restart runs one fixpoint and not one for each fixing (30 times
  cheaper on rcpsp-wet, #322). The price is that a conflict at this level can have no UIP. Its clause, the negation of
  the fixings that the conflict uses, then goes to the store and asserts nothing, and the search restarts with a new
  neighborhood. It also restarts when an assumption is false.

### 4.8 Watches by threshold

**The principle.** Each value of a watched literal has a *node* with its own watch list. The nodes of a bound are in
a list in the order in which they become false. A bound change visits only the nodes that it makes false, so each
watch is visited once, when its literal becomes false, as in SAT. This is what a Boolean variable for each literal
gives in Chuffed ([chu-thesis], the lazy literals of an integer variable), with no Boolean variable ([3.2]).

**Why.** One list for each bound mixes the literals of all the values. A bound change from `old` to `new` makes false
only the literals with a value between them, but a walk would read all the list. There is a second loss, particular to
bound literals. In SAT, a false literal stays false until a backtrack, so its list is not visited again. Here, each new
change of `x.max` would visit the list of `x.max` again, with all the watches that earlier changes made false. With one
list for each bound, this walk took about 90% of the time of the search on two instances; the
[proposal][proposal 4.8] has the measurements and the variants that lost.

**The key of a node.** The literal `[x >= v]` is false when `x.max < v`, that is when `-v < -x.max`. The literal
`[x <= v]` is false when `x.min > v`, that is when `v < x.min`. Thus each node has a *key*: the value of its literal
on the `MIN` side of the bound, the negated value on the `MAX` side; and each bound has a key: `x.min`, or `-x.max`
(`bound_key`). A node is false when its key is lower than the key of its bound, and a bound change only makes the key of
the bound larger. The list of a bound is in increasing order of the keys, which is the order in which the nodes become
false, and the two sides use the same code.

| array | shape | dtype | holds |
|---|---|---|---|
| `bound_head` | `(2 * domain_nb,)` | int32 | for each bound, its first node, `-1` when it has none |
| `nodes` | `(C_LITS, NODE_WIDTH)` | int32 | `[KEY, NEXT, WATCH]`: the key, the next node of the same bound, the first watch of the node |
| `bound_start` | `(2 * domain_nb + 1,)` | int32 | after a rebuild (below), the nodes of bound `b` are the rows `bound_start[b]` to `bound_start[b + 1] - 1`, in the order of the keys |

**The walk of a row.** For a row of bound `b`, with the key `k` of its new value:

1. The start: the node after `itrail[PREV, ITRAIL_NODE]`. When `PREV` is `-1`, or `ITRAIL_NODE` of `PREV` is `-1`,
   the start is `bound_head[b]`.
2. While the node is false (`KEY < k`): visit each watch of the node ([4.4]), then go to the next node.
3. Set `ITRAIL_NODE` of the row to the last node of step 2, or to the node of `PREV` when step 2 visits none.

Each node that the row makes false is between the node of `PREV` and the first node that is not false, so the walk
visits each of them, and only these. When the walk stops at a failure or when the implication trail is full, it
writes nothing in `ITRAIL_NODE`.

**Backtracks: no work.** The start of a walk comes from the row of `PREV`. A backjump pops the rows, and the rows
that stay have their `ITRAIL_NODE`. This is why the cursor is a column of `itrail` and not an array for each bound:
an array would have to go on the undo trail.

**New nodes.** `find_node` makes a node when a literal gets a watch and its value has no node in the list of its bound:

- **Lookup.** A binary search on the keys of `bound_start[b]` to `bound_start[b + 1] - 1` gives the last node
  whose key is lower than the key of the literal. Then the lookup follows `NEXT` over the nodes made since the last
  rebuild, while their keys are lower. When the next node has the key of the literal, it is the node; else, a new node
  goes there in the list, or at `bound_head[b]`.
- **The order of the cursors stays correct.** A new node that is not false goes after each node that is false, so a
  walk that starts after the node of `PREV` reaches it. A new node that is false (the second watch of a clause that
  `attach_clause` adds, [4.6]) can go after the node of `PREV`: then the next walk visits it again. This is correct,
  and rare. It can also go before the node of `PREV`: then no later walk visits it. This is also correct, because the
  two watches of the new clause are on literals that got their values at the same level, so a backjump frees both or
  none. When *all* the literals of the clause are false, a backjump can free only one, and `attach_clause` moves
  `clause_head` back to the row that made the second watch false.
- **One lookup for each literal, not for each move.** The node of a literal goes into `LIT_NODE` at its first watch,
  and `swap_lits` moves it with the literal. A watch that moves back to a literal that had a watch finds its node
  with no lookup.
- **Nodes are not deleted between two rebuilds.** A node whose watches all moved stays in its list. A walk crosses it
  with one test.

**The reduction rebuilds the nodes** (`rebuild_nodes`, [6.4]). It sorts the watched literals of the clauses that stay by
bound and by key, and makes one node for each different value: the nodes of a bound get consecutive rows, in the order
of the keys, and `bound_start` is the result. It links the watches in their nodes, sets `LIT_NODE`, and gives each row
of `itrail` its `ITRAIL_NODE` again, with a binary search: the reduction can run at any level. The rebuild also removes
the nodes with no watch, and a walk then reads memory in order.

**Growth.** `nodes` has as many rows as `clause_lits`, and grows with it. A node is made only for a literal of the store
that gets a watch and has no node, and the rebuild makes at most one node for each watched literal. Thus the nodes never
outnumber the literals of the store, and a walk, which can make a node, never finds `nodes` full in the compiled loop,
where no array can grow.

### 4.9 A search in O(log n) on the chain of a bound

Two functions search the chain of a bound (`PREV`, [3.3]) from its last row. `first_row` finds the row that made a
literal true, for each literal of each explanation. `bound_at` gives the value of a bound at `REASON_POS`, for each
bound that a call read. The chain of an objective, or of a variable with a large domain, can have thousands of rows, and
a walk row by row was the largest part of the time on such an instance ([proposal][proposal 4.9]).

**The principle.** Each row gets a second pointer down its chain, a *jump*, as in the skew-binary random-access lists
of [myers1983]. Along a chain, the value of the bound gets weaker and the row number gets lower at each step down, so
"the literal is true at this row" and "this row is at or above `pos`" are each true on a segment that starts at the
last row. A search for the end of such a segment jumps when the target of the jump is still in the segment, and else
goes down one row: this takes O(log n) steps on a chain of n rows.

| column of `itrail` | holds |
|---|---|
| `ITRAIL_JUMP` | a row lower on the chain of the same bound, `-1` past the first row of the chain |
| `ITRAIL_SPAN` | the number of steps down the chain that the jump crosses |

**The push** (`jump_after`). For a new row of a bound whose last row is `p` (its `PREV`):

1. When `p` is `-1`, the jump is `-1` and the span is 1.
2. Else, with `j` the jump of `p`: when `j` is not `-1` and the spans of `p` and `j` are equal, the jump is the jump
   of `j`, and the span is `1 + span(p) + span(j)`.
3. Else, the jump is `p`, and the span is 1.

This is the rule of [myers1983], with the spans in place of the depths: a push reads two rows, `p` and `j`, and needs
no column for the depth. The jumps then cover the chain as the digits of a skew-binary number.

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
returns `found`. `bound_at` uses the test "at or above `pos`", then reads the value of the row below the segment.

**No other work.** `itrail_push` writes the two columns, and each row goes through it. A backtrack pops rows, and the
rows that stay keep their jumps, which point lower: there is nothing to undo. The reduction does not move rows. The
trail grows by doubling, which copies the columns.

## Part 5 — Explanations, propagator by propagator

A propagator with no explain function gets the naive explanation ([4.3]), so each propagator works with `LcgSolver`. An
exact explanation gives shorter clauses, which prune more. The docstring of each `explain_*` function gives its rules;
this part gives the ideas behind them. The propagators have the prefix `ALG_` in the code.

| propagator | explain function | section |
|---|---|---|
| `EQ_C_REIF`, `EQ_C_IMP`, `NEQ_C_REIF`, `NEQ_C_IMP` | `explain_reified_eq_c` | [5.1] |
| `EQ_REIF`, `EQ_IMP`, `NEQ_REIF`, `NEQ_IMP` | `explain_reified_eq` | [5.1] |
| `LEQ_C_REIF`, `LEQ_C_IMP` | `explain_leq_c_reif` | [5.1] |
| `LEQ_C`, `ADD_C_EQ` | `explain_leq_c`, `explain_add_c_eq` | [5.1] |
| `LINEAR_LEQ_C`, `LINEAR_GEQ_C`, `LINEAR_EQ_C`, `SUM_LEQ_C`, `SUM_GEQ_C`, `SUM_EQ_C`, `SUM_EQ` | `explain_linear` | [5.2] |
| `ELEMENT_EQ`, `ELEMENT_L_EQ`, `ELEMENT_L_EQ_C` | `explain_element` | [5.3] |
| `MAX_EQ`, `MIN_EQ` | `explain_extremum` | [5.3] |
| `ARG_MAX`, `ARG_MIN` | `explain_arg_extremum` | [5.3] |
| `COUNT_EQ`, `GCC`, `ALLDIFFERENT`, `ALLDIFFERENT_VALUES`, `BIN_PACKING_LOAD`, `REGULAR`, `DISJUNCTIVE`, `CIRCUIT_CHAINS`, `MUL_EQ`, `CONNECTED`, `TREE`, `CUMULATIVE_GENERAL`, `CUMULATIVE_ENERGY` | `explain_<name>` | [5.3] |

The other propagators have the naive explanation, for example `CUMULATIVE`, `DIFFN`, `LINEAR_NEQ_C`, `MEMBER` and
`RELATION`. For `RELATION`, see [5.4].

**Which one to write next.** The statistics count the explanations of each propagator
(`LCG_PROPAGATOR_EXPLANATION_NB_<NAME>`). A propagator with the naive explanation and a large share of the explanations
of a model is the first candidate.

### 5.1 Reified and half-reified comparisons

The explanations of these propagators have at most five literals. The domains are intervals, so `x != c` can be inferred
only at a bound of `x`.

`LEQ_C_IMP`, `b -> x <= y + c`:

| inference | explanation |
|---|---|
| `[x <= v]` | `[b >= 1]` and `[y <= v - c]` |
| `[y >= v]` | `[b >= 1]` and `[x >= v + c]` |
| `[b <= 0]` | `[x >= x_min]` and `[y <= x_min - c - 1]` |
| failure | `[b >= 1]` and the two literals of the line above |

When `y` is a constant, its literals are true at the root, and the solver removes them.

`EQ_C_IMP`, `b -> x = c`:

| inference | explanation |
|---|---|
| `[x >= c]` and `[x <= c]` | `[b >= 1]` |
| `[b <= 0]` | `[x >= c + 1]`, or `[x <= c - 1]`, whichever holds |
| failure | `[b >= 1]` and (`[x >= c + 1]` or `[x <= c - 1]`) |

The full reifications (`_REIF`) add the inferences in the other direction. For `b <-> x = c`:

| inference | explanation |
|---|---|
| `[b >= 1]` | `[x >= c]` and `[x <= c]` |
| `[x >= c + 1]` | `[b <= 0]` and `[x >= c]` |
| `[x <= c - 1]` | `[b <= 0]` and `[x <= c]` |

The comparisons of two variables (`EQ_REIF` and its variants) follow the same rules, with the bounds of the other
variable in place of `c`. `b <-> x != c` is `b <-> x = c` with the two values of `b` exchanged, so one function explains
the two.

The comparisons with no Boolean, `x <= y + c` and `x + c = y`, need only a bound of the other variable, and two literals
for a failure.

### 5.2 Linear inequalities

For `sum(a_i * x_i) <= c`, the propagator sets the upper bound of `x_j` (for `a_j > 0`) from the minimal contribution of
the other terms. The explanation of `[x_j <= v]` is, for each other term `i`:

- `[x_i >= min_i]` if `a_i > 0`,
- `[x_i <= max_i]` if `a_i < 0`,

where `min_i`, `max_i` are the bounds at `REASON_POS`. The failure has the same explanation over all the terms.

The LCG papers explain this case with examples ([ohrimenko2007], examples 9 and 10). Conflict analysis in MIP
solvers uses the same idea ([achterberg]).

`SUM_GEQ_C`, `SUM_LEQ_C` and the clauses of FlatZinc (`_post_clause`) are the case with all `a_i = 1` over 0/1
variables. For a clause, the explanation is exactly the other literals of the clause.

A wide sum gives a long explanation. The FlatZinc adapter splits the sums of more than 100 terms
([measurements](experiments.md#splitting-a-wide-sum-into-partial-sums)), and one literal on a partial sum then replaces
those of its terms.

**No lifting.** When the slack allows, a weaker bound of some `x_i` still forces the literal, and gives a more general
explanation (the *finesse* option of Chuffed). NuCS does not do this: the clauses were almost as long, and the conflicts
slower ([7.0 of the proposal][proposal 7.0], step 15).

**`LINEAR_EQ_C` and the propagators that loop inside one call.** `LINEAR_EQ_C` is two inequalities, but its
propagator does not apply them one after the other. It loops inside one call until neither side changes a bound. Thus it
can raise `min_k` with the `>=` side, and then use the new `min_k` in the `<=` side to lower `max_j`. The implication
trail gets one row for each bound at the end of the call, and an explanation can use only the bounds at `REASON_POS`
([4.3]). The new `min_k` is not true at `REASON_POS`, so the rule above is **not correct** for this inference.

`explain_linear` thus makes sure that the bounds at `REASON_POS` force the literal through one side. If they do not, the
loop used a bound that the call changed, and the explanation is the naive one.

The same problem applies to each propagator that loops inside one call, or that chains its rules in one call. There are
two correct ways, and [5.3] gives the choice of each propagator:

- fall back to the naive explanation;
- **explain by deletion** (`explain_by_deletion`): widen each bound in turn, and keep it widened when one call of the
  propagator still forces the literal. The propagator itself is the test, so a chain of rules needs no special case. The
  cost is two calls of the propagator for each variable.

A third way is to remove the loop: a propagator that does one pass and is registered with `idempotent=False` needs no
special case. The loops stay: they make `linear_eq_c` and `gcc` faster, because one more pass costs less than one more
round trip of the engine, and they change nothing for the others ([5.2 of the proposal][proposal 5.2] has the
measurements).

### 5.3 The other propagators

- **`ELEMENT_EQ`, `ELEMENT_L_EQ`, `ELEMENT_L_EQ_C`**, `v = l[i]`. The explanation comes from the decomposition of
  `element` into implications (`i = k -> v = l[k]`); there is no dedicated paper. An index is cut when its element and
  `v` have no common value. A bound of `i` is explained by why each index between the two bounds is cut, and a bound of
  `v` by the elements of the indices that are left. Naive when the call fixed `i` and then wrote the element.
- **`MAX_EQ`, `MIN_EQ`**, `y = max(x_i)`. A lower bound of `y` needs one `x_i`, an upper bound needs all of them. A
  minimum is a maximum of the negated values, and the same function explains the two.
- **`ARG_MAX`, `ARG_MIN`**, the first index of the maximum. A position is not a candidate because another `x_k` is
  larger. The explanation uses one threshold for all the excluded positions, the smallest one that excludes them, so
  that the literals are as weak as possible.
- **`COUNT_EQ`**, `sum(x_k = a) = c`. The explanation has the `x_k` that are fixed to `a`, or those that exclude `a`,
  and only as many as the inference needs.
- **`ALLDIFFERENT`**. Each bound comes from a Hall interval, and the explanation is the interval and the variables that
  fill it ([downing-alldiff]).
- **`ALLDIFFERENT_VALUES`**, on the 0/1 variables of the values ([the
  propagator](propagators.md#values-inside-the-domains)). A value is removed because a set of variables needs it: they
  have together as many values as variables (a Hall set). The explanation tells why each variable of this set has no
  other value. For such a value, the literal is the 0/1 variable at 0, and a bound of the variable only when the 0/1
  variable is not at 0 yet. The reverse order gives shorter explanations, but worse clauses: with `-f`, it [lost 20 runs
  of 20](experiments.md#a-domain-consistent-filter-on-the-values-of-an-all_different). Naive when two copies of a 0/1
  variable disagree and the propagator itself does not fail.
- **`GCC`**. As `ALLDIFFERENT`, with an interval that the other variables fill (the upper capacities) or cannot fill
  without `x` (the lower capacities). A failure keeps the naive explanation: an explanation by an interval cost more and
  gave longer clauses. Naive also when a pass used a bound of an earlier pass.
- **`REGULAR`**. The propagator works on a layered graph of the automaton, which is an MDD ([gange-mdd]). The
  explanation keeps dead the states that must stay dead, layer by layer, with the weakest bound at each layer that cuts
  their edges.
- **`BIN_PACKING_LOAD`**. One bin that proves the bound by its subset sums, or else the total weight of the items. Naive
  above a cap of work (`EXPLAIN_WORK_CAP`), for a negative weight, and for a literal that only the chain of the bins in
  one call gives.
- **`DISJUNCTIVE`**. The rules of the unary resource ([vilim-unary]): an overload, the edge finding, the detectable
  precedences and the not-first, with the fewest tasks. By deletion for a literal that only the chain of the rules in
  one call gives. Naive above 32 tasks (`EXPLAIN_TASK_CAP`), because the rules cost O(n³).
- **`CIRCUIT_CHAINS`**. A label is not a possible successor of a node because another node has it, or because it starts
  the fixed chain that the node ends ([francis-circuit]). By deletion for a literal that comes from a successor that the
  same call fixed.
- **`CONNECTED`, `TREE`**. An edge that makes a cycle is explained by the selected edges of the shortest path between
  its ends. Two parts of the graph that no possible edge connects are explained by something selected in each part and
  the cut around one of them: the impossible nodes and edges at its border. The part with the smallest border is the one
  that is kept. A node (or an edge) that must be selected has the same explanation, on the graph without it. A removed
  one is in one of the two parts, and this part needs nothing selected.
- **`CUMULATIVE_GENERAL`**. The pointwise explanation of timetabling ([schutt-cumulative]). An overload is explained at
  one time, by tasks that run at this time whatever their start and that use too many units together. A start that moves
  from a to b is explained at some times with no room, at most one duration apart, so that each start in a..b-1 meets one
  of them. A demand or a duration that is too large has the same explanation: with one unit more, the task has no start.
  The times go from the literal down to the old bound, which gives the weakest bound of the start. A task is there only
  when the overload needs it, first a task that the explanation has already. Naive when two copies of a variable
  disagree.
- **`CUMULATIVE_ENERGY`**. One interval `[t1, t2)` explains each literal ([schutt-ttef]): the tasks use an energy in it,
  whatever their starts, and the energy that is left is too small for the starts that the literal removes. A task that
  runs at least w units of time in the interval gives the two bounds `start >= t1 + w - d` and `start <= t2 - w`. The
  explain function makes the sweep of the filter again, and keeps the interval with the most energy to spare. This
  energy first removes tasks, then makes the bounds of the others weaker. When a start has no value left, two intervals
  explain the failure, one for each bound. Naive when two copies of a variable disagree.
- **`MUL_EQ`**, `x * y = z`. By deletion only: no bound that is left can be removed.

`CUMULATIVE` and `CUMULATIVE_VAR`, which have the two rules in one propagator, have the naive explanation. `fzn-nucs`
does not use them.

### 5.4 Clauses on the values of the variables

`RELATION` has the naive explanation, but a better one would not repair the real limit: a literal is a bound ([1.2]). A
table that forbids the value 3 of `x` in 0..5 cannot say it, and no learned clause can say "`x` is not 3". So the
FlatZinc adapter adds redundant clauses around some tables, on the circuits and on the permutations
(`nucs/fzn/value_clauses.py`), when `LcgSolver` solves the model. The propagators stay.

**A join or an `inverse` starts the clauses of the tables.** Often, some columns of a table are functions of one
variable `x`: the quotient and the remainder of a cell number give the line and the column of the cell. The propagator
of the table then speaks of the line and of the column, and the other constraints speak of the cell. When `int_div`,
`int_mod` and the linear equalities that define a variable show such functions, their columns become one column on `x`:
this is a join. If two columns are left at most, the new table gets clauses. An `inverse` is the other start: a table
that uses one of its variables permits values that are not one interval, and the propagator of the `inverse` cannot see
the holes. The clauses then continue on the same variables. A fixed variable does not count: the model has one variable
for each constant, so two constraints with the same constant would seem linked. A table with a fixed column gives no
clause, but it removes values of its other variable.

- **Table on two variables**, a joined one or another one that has a variable of a join or of an `inverse`: each value
  of one variable needs one of the values that the rows give with it.
- **Inverse**, when a variable has literals: `f[i] = j` iff `invf[j] = i`. When one of the two values is impossible, the
  other one is too.
- **Element**, `y = l[i]`, when the values of `i` have literals: if `i = v`, then `l[v]` and `y` have the same value.
- **Permutation**, an `all_different` with as many values as variables, one of which has literals: one of the variables
  has each value. This is also for a permutation that is too large for the clauses below.

**Each `circuit` and `subcircuit` gets its own clauses**, with a table or not: the literals of the successors, and one
clause for each node, which says that it is the successor of a node. In a `circuit`, no node is its own successor. These
literals start nothing else: the elements that a successor indexes get no clauses from them.

**Each permutation gets its own clauses**, with a table or not. The `all_different` of a sudoku or of a quasigroup is the
usual case. One of the variables has each value, and only one: a clause for each value, and a clause `not (x = v)` or
`not (y = v)` for each pair of variables that can have it. The propagator cannot remove `v` from the inside of the
domain of `y` when `x` takes it, and these clauses do it. First, the values of the fixed variables leave the other
domains, so that they need no literal: on a sudoku of 25 x 25 with 268 clues, 1,491 new variables are left of 8,211.
The pairs are the large part, n²(n - 1)/2 clauses for n variables with n values, so a permutation that needs more than
`MAX_ALL_DIFFERENT_CLAUSE_NB` of them (about 39 variables with all their values) gets none. These literals start nothing
else either.

**The literals.** Each possible value `v` of a variable `x` of these constraints gets a literal, true iff `x = v`. For
the first and the last value it is a bound literal, `[x <= v]` or `[x >= v]`. For another one it is a new 0/1 variable
`b`, with three clauses: `b -> x >= v`, `b -> x <= v`, and `b` or `x <= v - 1` or `x >= v + 1`. When `b` is false, the
third clause moves a bound of `x` that reaches `v` past it. So no propagator links `b` to `x`. The values that no row
permits have no literal: a clause `x <= v` or `x >= w` removes a hole between the values `v` and `w`.

**An `all_different` or an `inverse` with the annotation `:: domain` gets a propagator on the 0/1 variables**, not
clauses for its pairs (`nucs/fzn/value_filters.py`, [Values inside the
domains](propagators.md#values-inside-the-domains)). Each of its values then has a 0/1 variable, also the first and the
last one, and the three clauses link it to the variable. The propagator does the same link, but the clauses do it
sooner, with an explanation of two literals: without them, `-f` loses on `elitserien` in 12 runs of 12.

**The other constraints get no clauses.** Around a join, or between an `inverse` and its tables, the clauses decide
whether the search finds a solution. The measurements refuse the wider rules
([tables](experiments.md#clauses-on-the-values-of-the-variables-of-a-table), [inverses and
circuits](experiments.md#clauses-on-the-values-around-an-inverse-and-on-the-circuits),
[permutations](experiments.md#clauses-on-the-values-of-a-permutation)). On the other tables with two columns, and on an
`all_different` with more values than variables, the clauses win as often as they lose with `-f`. On an `inverse` with no
table, they lose. A table with three columns or more needs one 0/1 variable for each row, and these variables cost more
than they give. The other limits are 200 values for a variable, 2,000 rows for a table and 2,000 clauses for an element
(`MAX_VALUE_NB`, `MAX_ROW_NB`, `MAX_ELEMENT_CLAUSE_NB`). `BacktrackSolver` does not get the clauses: without learning,
they gave fewer failures, but a longer solve.

**The new variables are for the learned clauses, not for the decisions.** They are the last ones of the problem, so the
search of the model fixes them after its own variables, by propagation. With `-f`, they have a last search of their own
([6.3]). Together with the other variables, they would be the first choice while the activities are equal, because a tie
goes to the smallest domain ([6.1]). Such a decision only says that `x` is not `v`.

## Part 6 — Search with learning

### 6.1 Activity

`VAR_HEURISTIC_ACTIVITY` chooses the unbound decision variable with the highest activity ([1.9]). Ties go to the
smallest domain, then to the first variable.

`bump_activities` raises the activity of each variable that the conflict analysis marked, one time for each conflict:
the variables of the learned clause and those that the walk replaced, as in MiniSat. The nogood of the decisions raises
nothing: it blocks a path and tells nothing about the variables. The decay (`activity_decay`, 0.95 by default, the value
of MiniSat) is the growth of the increment ([3.6]).

The heuristics get the activities in an argument of their own, `variable_activity`, not in the array of the weights:
each array keeps one meaning. With `BacktrackSolver`, the activities stay equal, and the heuristic acts as the smallest
domain.

### 6.2 Value choice

Phase saving, adapted to bounds: for each variable, `saved_values` keeps the value that it had in the last solution, or
when a backjump or a restart last unbound it (`save_bound_values`). `DOM_HEURISTIC_SAVED_VALUE` chooses the saved value,
or the nearest bound when the value is out of the domain. Without a saved value, it splits at the middle. This is close
to solution-based phase saving, which Chuffed offers as `--sbps`.

On the objective, this tries the smallest improvement first: after a solution with the value `v`, the nearest bound is
`v - 1`.

### 6.3 Restarts and the free search of `fzn-nucs`

With learning, the restarts (`restart_policies.py`) help more than without it: each descent starts with all that the
earlier descents learned.

The free search, `fzn-nucs -f`, uses `LcgSolver` with the activities, the saved values, last-conflict and the Luby
restarts at the scale 500. It has three searches: the variables of the annotations, the other variables of the model,
and the 0/1 variables of the values ([5.4]). `fzn-nucs -f --no-lcg` uses `BacktrackSolver` with dom/wdeg, last-conflict
and the same restarts. Without `-f`, `fzn-nucs` uses `BacktrackSolver`, so that it follows the search of the model
exactly; `--lcg` selects `LcgSolver`.

### 6.4 Clause database reduction

After a number of conflicts, `reduce_clause_store` deletes half of the clauses that it can delete. The first reduction
comes after 2,000 conflicts, and each interval is 300 conflicts longer than the one before it, as in Glucose
([glucose]).

**At a conflict interval, not at a restart.** At a restart, no clause is the reason of a row that the analysis can
explain, so a reduction there would need no test. But a search can have no restart: most models have no restart
annotation. Thus the reduction runs between two conflicts, at any level, as in MiniSat and Glucose, and it needs four
rules:

- **Locked clauses.** A clause that is the reason of a row of the implication trail (`REASON_CLAUSE`) is kept: the
  analysis can still read it.
- **New numbers.** The compaction moves the clauses down, so the rows with `REASON_CLAUSE` get the new numbers of their
  clauses. The reduction runs only when no conflict is pending, because a pending conflict can name a clause.
- **The nogoods of the decisions.** The clause of a nogood of the decisions, such as the nogood of a solution in an
  enumeration, is the only record that the search found the solution. A learned clause is implied by the constraints and
  by these nogoods, so the search can learn it again; a nogood of a solution is not. A reduction that deleted one would
  let the search find the solution again. These clauses are stored with an LBD of 0 (`KEPT_CLAUSE_LBD`), which the
  reduction always keeps. The test is on the kind of the conflict, so the clauses of the other nogoods of the decisions
  are kept too: the constraints imply them, but they are rare.
- **The clauses of the problem.** No other part of the solver knows them ([3.5]), so they have the same LBD of 0.

**By use.** A reduction keeps what the search uses, and deletes what it does not use first, as the used mark of
CaDiCaL ([cadical]) does:

1. **The mark** (`clause_used`), one byte for each clause. The walk of [4.4] sets it when the clause sets a literal or
   fails; `attach_clause` does not, because each new clause sets its literal once at the backjump. The walk only writes
   the mark, and never reads it.
2. **Kept:** the locked clauses, the clauses of the problem, the nogoods of the decisions, and the clauses that are
   marked and have an LBD of at most 2 (the "glue" clauses, `REDUCTION_GLUE_LBD`).
3. **Candidates:** all the others. The order of deletion: the clauses with no mark first, then the highest LBD, then the
   oldest. The first half goes.
4. **After the reduction**, the marks of the kept clauses are cleared: each window starts again.

Glucose keeps all the glue clauses. With bound literals, an LBD is small more often than in SAT, because one propagation
can set many literals at one level: glue is a weak sign of use here. The unused clauses take most of the visits of the
walk that find a true clause, and one bit is sufficient to separate them from the used ones
([proposal][proposal 6.4]).

The watches and their nodes are made again after each reduction ([4.8]). Each clause keeps its two watched literals at
its first two positions, so the clause propagation continues from `clause_head` as before.

## Part 7 — Tests and the debug mode

### 7.2 Tests

A wrong explanation gives a wrong learned clause, and a wrong learned clause removes solutions. The answer is then
wrong, and nothing shows it. This is the largest risk of LCG, and the tests have an oracle for each step:

- **Explanations, by brute force** (`PropagatorTest`, `tests/propagators/propagator_test.py`). For a small box: run the
  propagator; for each literal that it sets, get the explanation; build the box of the root domains cut by the
  explanation; make sure that each solution of the constraint in that box satisfies the literal. For a failure, make
  sure that the box has no solution. `assert_sound_against_brute_force` does this at each call that it makes, and
  `assert_explanations_against_brute_force` does it on each sub-box of a small root box. `assert_explain` holds one
  explanation to the expected rows: it finds an explanation that is correct but too long.
- **Learned clauses are valid** (`tests/solvers/lcg/test_conflict_analysis.py`). On small models whose solutions can be
  enumerated without LCG, each learned clause must keep these solutions:
  - in a search for the first solution, every solution;
  - during enumeration, only the solutions not found yet when the clause was learned, because the clauses that come
    from the nogoods of the solutions ([4.7]) remove the solutions found before;
  - during optimization, only the solutions better than the best one when the clause was learned, because the
    clauses that come from the objective bound remove the others.
- **The store and the trail against a simple reference.** The clause propagation is compared with a brute force on
  random stores (`test_clause_store.py`), and the searches on the chains with a walk row by row
  (`test_conflict_analysis.py`, `test_explanations.py`).
- **Same answers** (`tests/solvers/lcg/test_lcg_solver.py`). `LcgSolver` and `BacktrackSolver` find the same solutions
  and the same optima, on examples and on random problems, also with frequent reductions and with neighborhoods. The
  trees are different, so the tests do not compare the counters.
- **Differential tests** against Gecode and Chuffed on random MiniZinc models (`tests/fzn/test_differential.py`, and
  `scripts/differential_sweep.py` for a wide sweep).

The tests of the learned clauses, the tests of the same answers and the differential tests use the debug mode ([7.3]).

### 7.3 A debug mode for explanations

`LcgSolver(problem, debug=True)` checks three things during the search, and stops at the first error with an
`AssertionError`:

- **The implication trail** (`itrail_check`). At each node, a replay of the rows from the root must give the bounds of
  the state, and each row must agree with its chain, its choice point and its jump.
- **The explanations** (`check_explanations`). After each propagation, it asks for the explanation of each new row of a
  propagator, and of the failure. For a row, it checks two literals: the literal of the row, and the weakest literal
  that the row makes true, because the analysis can ask for it. The literals of the explanation must be true at
  `REASON_POS`, and sufficient (below).
- **The rows of the propagators**: each one names a propagator and the correct copy of its variable.

It also keeps the learned clauses for the tests (`learned_clauses`).

To know if an explanation is sufficient, `check_explanation` builds the box of the explanation, and calls the propagator
on it until nothing changes. One call is not sufficient, for two reasons: some propagators are not idempotent
(`idempotent=False` in `register_propagator`), and the box of an explanation is larger than the box at `REASON_POS`, so
one call can set a weaker literal.

- If the propagator sets the literal (or fails), the explanation is correct.
- If it does not, the explanation can still be correct: an exact explanation can use reasoning that the propagator
  does not do. When the box has at most 65,536 tuples, the check enumerates them and decides. On a larger box, the
  explanation is *suspicious*. The search stops there too: in the tests, somebody must look at it.

The check is slow, and a normal search does not make it.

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
    literals, restarts, heuristics and clause deletion. Use it as the reference for [Part 4] and [Part 6].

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
  a CP solver, with lazy explanations. It is the closest to `LcgSolver`.
- [Stuckey, *Lazy Clause Generation: Combining the Power of SAT and CP (and MIP?) Solving*, CPAIOR
  2010][stuckey-cpaior2010]: a 5-page overview.
- [Chu, *Improving Combinatorial Optimization*, PhD thesis, University of Melbourne, 2011][chu-thesis] (free): by the
  author of Chuffed.
- [Lecoutre, Saïs, Tabary, Vidal, *Recording and Minimizing Nogoods from Restarts*, JSAT 1, 2007][lecoutre-jsat]: the
  CP way to nogoods without explanations. Free: the shorter [IJCAI 2007 version][lecoutre-ijcai].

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
  last reduction (its `used` mark), the model of the reduction by use of [6.4].

### Data structures

- [Myers, *An applicative random-access stack*, Information Processing Letters 17(5), 1983][myers1983]: the
  skew-binary jump pointers of [4.9], with a search in O(log n) on a linked list.

### Solver code

- [Chuffed][chuffed]: the reference LCG solver, in C++, MIT license. Read it for the details that the papers leave out.
- [OR-Tools CP-SAT, README][cpsat-readme]: CP-SAT describes itself as a CP solver with clause learning on top of a
  SAT solver.

## Glossary

| term | meaning |
|---|---|
| assertion level | the level to which the solver jumps after a conflict; the learned clause then forces one literal |
| asserting clause | a learned clause with exactly one literal of the current level |
| assumption | a fixing of a neighborhood, made as a decision before those of the heuristics ([4.7]) |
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

[Part 1]: #part-1--the-concepts
[1.2]: #12-literals-facts-about-domains
[1.6]: #16-conflict-analysis-and-the-first-uip
[1.7]: #17-backjumping
[1.9]: #19-activity-based-search-and-restarts
[1.10]: #110-clause-database-reduction
[1.11]: #111-a-worked-example
[Part 3]: #part-3--the-data-structures
[3.2]: #32-literal-encoding
[3.3]: #33-the-implication-trail
[3.4]: #34-reasons
[3.5]: #35-the-clause-store
[3.6]: #36-activities
[Part 4]: #part-4--the-algorithms
[4.1]: #41-the-propagation-loop-lcg_algorithm
[4.2]: #42-decisions
[4.3]: #43-explanations
[4.4]: #44-clause-propagation
[4.5]: #45-conflict-analysis
[4.6]: #46-backjumping
[4.7]: #47-optimization-and-enumeration
[4.8]: #48-watches-by-threshold
[4.9]: #49-a-search-in-olog-n-on-the-chain-of-a-bound
[5.1]: #51-reified-and-half-reified-comparisons
[5.2]: #52-linear-inequalities
[5.3]: #53-the-other-propagators
[5.4]: #54-clauses-on-the-values-of-the-variables
[Part 6]: #part-6--search-with-learning
[6.1]: #61-activity
[6.2]: #62-value-choice
[6.3]: #63-restarts-and-the-free-search-of-fzn-nucs
[6.4]: #64-clause-database-reduction
[7.3]: #73-a-debug-mode-for-explanations
[proposal 4.8]: proposals/lcg.md#48-watches-by-threshold-step-23
[proposal 4.9]: proposals/lcg.md#49-a-search-in-olog-n-on-the-chain-of-a-bound-step-23
[proposal 5.2]: proposals/lcg.md#52-linear-inequalities
[proposal 6.4]: proposals/lcg.md#64-clause-database-reduction
[proposal 7.0]: proposals/lcg.md#70-implementation-steps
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
