###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2026 - Yan Georget
###############################################################################
"""
The store of the learned clauses, and their propagation with two watched literals (design/proposals/lcg.md, 1.8, 3.5
and 4.4).

A clause is a disjunction of bound literals. The store keeps the literals of all the clauses, one after the other
(clause_lits), and the first literal of each clause (clause_start), CSR style. Clause c owns the watches 2c and 2c + 1,
which watch its literals 0 and 1: the propagation keeps the two watched literals at the first two positions of the
clause.

A literal [x >= v] becomes false when the upper bound of x goes below v, so its watch belongs to the bound (x, MAX)
(design/proposals/lcg.md, 4.8). Each value of a watched literal has a node with its own list of watches, and the nodes
of a bound are in a list (bound_head) in the order in which they become false: the key of a node is the value of its
literal on the MIN side of the bound and the negated value on the MAX side, and a node is false when its key is lower
than the key of the bound. A bound change visits only the nodes that it makes false, so each watch is visited once,
when its literal becomes false, as in SAT.

The queue of the bounds whose watches must be visited is the implication trail itself: each row is a bound that
changed, and clause_head is the first row whose watches the propagation has not visited yet. This is the propagation
head of a SAT solver. A backtrack moves the head down to the top of the implication trail. After the walk of a row,
the row keeps the last node of its bound that is false at its value (ITRAIL_NODE): the walk of the next change of the
bound starts after it. A backtrack pops rows and has nothing to undo.

A node is made when a literal gets its first watch and its value has no node: a binary search in the nodes that the
last rebuild sorted (bound_start), then a walk over the nodes made since. The literal keeps its node (LIT_NODE), so a
literal looks for its node once. The reduction rebuilds the nodes of the watched literals.

The store deletes clauses to stay small (design/proposals/lcg.md, 6.4, "By use"): the walk marks each clause that
sets a literal or fails (clause_used), and after a number of conflicts that grows at each reduction,
reduce_clause_store deletes clauses, those with no mark first. It keeps a clause that is the reason of a row of the
implication trail, a clause of a nogood of the decisions (KEPT_CLAUSE_LBD), and a clause with an LBD of at most
REDUCTION_GLUE_LBD that has a mark. It then moves the other clauses down, gives the rows of the implication trail the
new numbers of their clauses, rebuilds the nodes, and clears the marks.

A learned clause with one literal has no second watch, and nothing would wake it. It asserts at level 0, where no
backjump undoes it, but a return to the root (a restart, OPTIM_RESET) undoes it too. Thus the store keeps such a clause
in unit_lits, and the search applies it again at each return to the root (design/proposals/lcg.md, 4.7).
"""

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MIN
from nucs.propagators.explanations import INT32_MIN
from nucs.solvers.choicepoints import bounds_after_tightening
from nucs.solvers.lcg.conflict_analysis import first_row
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_NODE,
    ITRAIL_PREV,
    ITRAIL_REASON_DATA,
    ITRAIL_REASON_KIND,
    ITRAIL_VALUE,
    ITRAIL_VAR_SIDE,
    REASON_CLAUSE,
    REASON_ROOT,
    itrail_push_events,
)
from nucs.solvers.lcg.literals import LIT_VALUE, LIT_VAR_SIDE, LIT_WIDTH, lit_is_false, lit_is_true, lit_negate
from nucs.solvers.propagation_steps import update_propagators
from nucs.solvers.state import tighten_at

# The column of clause_lits after the literal: the node of the literal, -1 when the literal has had no watch since the
# last rebuild of the nodes.
LIT_NODE = LIT_WIDTH
CLAUSE_LIT_WIDTH = LIT_WIDTH + 1

# The columns of nodes. Watches is a flat array: clause c owns the watches 2c and 2c + 1, and watches[w] is the next
# watch of the node of w, -1 at the end.
# the value of the literal, negated when the bound of the node is a MAX. It fits in an int32: only [x >= INT32_MIN]
# would not, and this literal is always true, so no clause has it
NODE_KEY = 0
NODE_NEXT = 1  # the next node of the same bound, in the order of the keys, -1 at the end
NODE_WATCH = 2  # the first watch of the node, -1 when the node has none
NODE_WIDTH = 3

# The cells of store_top.
STORE_CLAUSE_NB = 0  # the number of clauses in the store
STORE_LIT_NB = 1  # the number of literals of these clauses
STORE_UNIT_NB = 2  # the number of clauses with one literal, in unit_lits
STORE_REDUCTION_CONFLICT_NB = 3  # the number of conflicts (STATS_LCG_IDX_CONFLICT_NB) at which the next reduction runs
STORE_NODE_NB = 4  # the number of nodes in use
STORE_REDUCED_CLAUSE_NB = 5  # the number of clauses after the last reduction: the clauses after them are new
STORE_WIDTH = 6

# The reductions of the store, as in Glucose: the first one after REDUCTION_FIRST conflicts, and each next one after
# REDUCTION_INCREMENT conflicts more than the interval before it.
REDUCTION_FIRST = 2000
REDUCTION_INCREMENT = 300
REDUCTION_GLUE_LBD = 2  # a clause with an LBD of at most this value is kept while the walk marks it

# The variants of the reduction (design/proposals/lcg.md, 6.4): the candidates are the clauses that are not kept, the
# clauses with no mark first, then the highest LBD first, then the oldest first.
REDUCTION_HALF = 0  # delete the first half of the candidates
REDUCTION_UNUSED = 1  # delete each candidate with no mark, except the clauses learned since the last reduction
REDUCTION_POLICY = REDUCTION_HALF  # the variant of LcgSolver
# the LBD that the store gives the clause of a nogood of the decisions, such as the nogood of a solution: it is at most
# REDUCTION_GLUE_LBD, so the reduction never deletes the clause
KEPT_CLAUSE_LBD = 0

# What propagate_clauses returns when no clause fails; a clause that fails returns its index instead.
CLAUSES_PROPAGATED = -1  # the propagation visited the watches of all the rows
CLAUSES_ITRAIL_FULL = -2  # the implication trail has no room for the next row


@njit(cache=True, inline="always")
def bound_key(side: int, value: int) -> int:
    """
    Returns the key of a value of a bound: the value for a MIN, the negated value for a MAX. A bound change makes the
    key of the bound larger, and a node is false when its key is lower than the key of its bound.

    :param side: the side of the bound, DOMAIN_MIN or DOMAIN_MAX
    :type side: int
    :param value: the value
    :type value: int

    :return: the key
    :rtype: int
    """
    # in 64 bits: the negation of the lowest int32 does not fit in 32 bits
    key = int(np.int64(value))
    return key if side == DOMAIN_MIN else -key


@njit(cache=True, inline="always")
def last_node_below(nodes: NDArray, first: int, end: int, key: int) -> int:
    """
    Returns the last node with a key lower than key among the nodes first to end - 1, which are in the order of their
    keys, or -1 when there is none.

    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param first: the first node of the range
    :type first: int
    :param end: the node after the range
    :type end: int
    :param key: the key
    :type key: int

    :return: the node, or -1
    :rtype: int
    """
    low = first
    high = end
    while low < high:
        middle = (low + high) >> 1
        if nodes[middle, NODE_KEY] < key:
            low = middle + 1
        else:
            high = middle
    return low - 1 if low > first else -1


@njit(cache=True, inline="always")
def find_node(
    bound_head: NDArray, nodes: NDArray, bound_start: NDArray, store_top: NDArray, bound: int, key: int
) -> int:
    """
    Returns the node of a key in the list of a bound, and makes it when the list has none.

    The nodes of the last rebuild are sorted, so a binary search finds the last of them before the key; the nodes made
    since are in the list after it.

    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild, which are in the order of
                        the bounds, then of the keys
    :type bound_start: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param bound: the bound
    :type bound: int
    :param key: the key
    :type key: int

    :return: the node
    :rtype: int
    """
    previous = last_node_below(nodes, bound_start[bound], bound_start[bound + 1], key)
    node = bound_head[bound] if previous < 0 else nodes[previous, NODE_NEXT]
    while node >= 0 and nodes[node, NODE_KEY] < key:
        previous = node
        node = nodes[node, NODE_NEXT]
    if node >= 0 and nodes[node, NODE_KEY] == key:
        return node
    new_node = store_top[STORE_NODE_NB]
    store_top[STORE_NODE_NB] = new_node + 1
    nodes[new_node, NODE_KEY] = key
    nodes[new_node, NODE_NEXT] = node
    nodes[new_node, NODE_WATCH] = -1
    if previous < 0:
        bound_head[bound] = new_node
    else:
        nodes[previous, NODE_NEXT] = new_node
    return new_node


@njit(cache=True, inline="always")
def watch_literal(
    clause_lits: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    store_top: NDArray,
    watch: int,
    lit: int,
) -> None:
    """
    Adds a watch at the head of the list of the node of a literal, and finds the node first when the literal has none.

    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch, -1 at the end of the list of a node
    :type watches: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param watch: the watch
    :type watch: int
    :param lit: the row of the watched literal
    :type lit: int
    """
    node = clause_lits[lit, LIT_NODE]
    if node < 0:
        # the literal [x >= v] becomes false by a change of x.max, and [x <= v] by a change of x.min
        bound = clause_lits[lit, LIT_VAR_SIDE] ^ 1
        node = find_node(
            bound_head, nodes, bound_start, store_top, bound, bound_key(bound & 1, clause_lits[lit, LIT_VALUE])
        )
        clause_lits[lit, LIT_NODE] = node
    watches[watch] = nodes[node, NODE_WATCH]
    nodes[node, NODE_WATCH] = watch


@njit(cache=True, inline="always")
def swap_lits(clause_lits: NDArray, lit: int, other_lit: int) -> None:
    """
    Swaps two literals of the store, with their nodes.

    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param lit: the row of a literal
    :type lit: int
    :param other_lit: the row of the other literal
    :type other_lit: int
    """
    for column in range(CLAUSE_LIT_WIDTH):
        cell = clause_lits[lit, column]
        clause_lits[lit, column] = clause_lits[other_lit, column]
        clause_lits[other_lit, column] = cell


@njit(cache=True, inline="always")
def assert_literal(
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    itrail: NDArray,
    itrail_last: NDArray,
    itrail_sz: int,
    choicepoint: int,
    var_side: int,
    value: int,
    reason_kind: int,
    reason_data: int,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
) -> tuple[bool, int, int]:
    """
    Makes a literal true: it tightens its bound, adds the row of the change, and schedules the propagators that the
    change triggers.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched
    :type mark: int
    :param utrail_sz: the number of entries on the undo trail
    :type utrail_sz: int
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param itrail_sz: the number of rows in use
    :type itrail_sz: int
    :param choicepoint: the current choice point, choicepoint_top[0]
    :type choicepoint: int
    :param var_side: the bound of the literal
    :type var_side: int
    :param value: the value of the literal
    :type value: int
    :param reason_kind: the reason of the row, REASON_CLAUSE or REASON_ROOT
    :type reason_kind: int
    :param reason_data: the clause for REASON_CLAUSE, -1 otherwise
    :type reason_data: int
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray

    :return: false iff the literal is false, and then nothing changes; the new undo trail size; the new number of
             rows of the implication trail
    :rtype: Tuple[bool, int, int]
    """
    if lit_is_false(state, var_side, value):
        return False, utrail_sz, itrail_sz
    variable = var_side >> 1
    cell_idx = variable << 1
    new_min, new_max = bounds_after_tightening(state[cell_idx], state[cell_idx | 1], var_side & 1, value)
    events, utrail_sz = tighten_at(state, utrail_log, utrail_indices, mark, utrail_sz, variable, new_min, new_max)
    if events:
        itrail_sz = itrail_push_events(
            itrail, itrail_last, itrail_sz, state, variable, events, choicepoint, reason_kind, reason_data, -1, -1
        )
        update_propagators(
            triggered_propagators, entailed, triggers, triggers_offsets, propagator_infos, variable, events, -1
        )
    return True, utrail_sz, itrail_sz


@njit(cache=True, inline="always")
def propagate_clauses(
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    itrail: NDArray,
    itrail_last: NDArray,
    itrail_sz: int,
    itrail_reserve: int,
    choicepoint: int,
    clause_head: NDArray,
    clause_lits: NDArray,
    clause_start: NDArray,
    clause_used: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    store_top: NDArray,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
) -> tuple[int, int, int]:
    """
    Visits the watches that the bound changes since clause_head make false, and propagates the clauses (design 4.4 and
    4.8).

    For a row, the walk starts after the node that the previous row of the same bound keeps (ITRAIL_NODE), and visits
    the nodes that the row makes false: those with a key lower than the key of the new value. Each watch of these nodes
    is false: if the other watched literal is true, the clause holds; else the watch moves to a literal of the clause
    that is not false; else, if the other watched literal is false, the clause fails; else the other watched literal
    must be true, and the propagation sets it, with REASON_CLAUSE. A clause that sets a literal or fails gets its mark
    of use (clause_used). At the end of the walk, the row keeps its last false node.

    The propagation stops at a failed clause, or when the implication trail has no room for one more row beside the
    reserve; the head then stays at the row that it visits, and the next call visits this row again, from its start. A
    second visit of a watch changes nothing that the first one did.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched
    :type mark: int
    :param utrail_sz: the number of entries on the undo trail
    :type utrail_sz: int
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param itrail_sz: the number of rows in use
    :type itrail_sz: int
    :param itrail_reserve: the rows to keep free for the step of the search that follows the propagation
    :type itrail_reserve: int
    :param choicepoint: the current choice point, choicepoint_top[0]
    :type choicepoint: int
    :param clause_head: the first row whose watches the propagation has not visited yet, as a one-cell array
    :type clause_head: NDArray
    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param clause_start: the first literal of each clause, and the number of literals after the last clause
    :type clause_start: NDArray
    :param clause_used: 1 for each clause that set a literal or failed since the last reduction, else 0
    :type clause_used: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch, -1 at the end of the list of a node
    :type watches: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray

    :return: CLAUSES_PROPAGATED, CLAUSES_ITRAIL_FULL, or the clause that failed; the new undo trail size; the new
             number of rows of the implication trail
    :rtype: Tuple[int, int, int]
    """
    row = clause_head[0]
    while row < itrail_sz:
        bound = itrail[row, ITRAIL_VAR_SIDE]
        key = bound_key(bound & 1, itrail[row, ITRAIL_VALUE])
        previous_row = itrail[row, ITRAIL_PREV]
        last_node = itrail[previous_row, ITRAIL_NODE] if previous_row >= 0 else -1
        node = bound_head[bound] if last_node < 0 else nodes[last_node, NODE_NEXT]
        while node >= 0 and nodes[node, NODE_KEY] < key:
            previous = -1
            watch = nodes[node, NODE_WATCH]
            while watch >= 0:
                next_watch = watches[watch]
                clause = watch >> 1
                slot = watch & 1
                start = clause_start[clause]
                other = start + 1 - slot
                if lit_is_true(state, clause_lits[other, LIT_VAR_SIDE], clause_lits[other, LIT_VALUE]):
                    previous = watch
                    watch = next_watch
                    continue
                # a literal that is not false takes the place of the watched one
                replacement = start + 2
                end = clause_start[clause + 1]
                while replacement < end and lit_is_false(
                    state, clause_lits[replacement, LIT_VAR_SIDE], clause_lits[replacement, LIT_VALUE]
                ):
                    replacement += 1
                if replacement < end:
                    swap_lits(clause_lits, start + slot, replacement)
                    if previous < 0:
                        nodes[node, NODE_WATCH] = next_watch
                    else:
                        watches[previous] = next_watch
                    # the literal is not false, so its node comes after the nodes of this walk
                    watch_literal(clause_lits, bound_head, nodes, bound_start, watches, store_top, watch, start + slot)
                    watch = next_watch
                    continue
                if lit_is_false(state, clause_lits[other, LIT_VAR_SIDE], clause_lits[other, LIT_VALUE]):
                    clause_used[clause] = 1
                    clause_head[0] = row
                    return clause, utrail_sz, itrail_sz
                if itrail_sz + 1 + itrail_reserve > len(itrail):
                    clause_head[0] = row
                    return CLAUSES_ITRAIL_FULL, utrail_sz, itrail_sz
                clause_used[clause] = 1
                _, utrail_sz, itrail_sz = assert_literal(
                    state,
                    utrail_log,
                    utrail_indices,
                    mark,
                    utrail_sz,
                    itrail,
                    itrail_last,
                    itrail_sz,
                    choicepoint,
                    clause_lits[other, LIT_VAR_SIDE],
                    clause_lits[other, LIT_VALUE],
                    REASON_CLAUSE,
                    clause,
                    triggered_propagators,
                    entailed,
                    triggers,
                    triggers_offsets,
                    propagator_infos,
                )
                previous = watch
                watch = next_watch
            last_node = node
            node = nodes[node, NODE_NEXT]
        itrail[row, ITRAIL_NODE] = last_node
        row += 1
    clause_head[0] = row
    return CLAUSES_PROPAGATED, utrail_sz, itrail_sz


@njit(cache=True, inline="always")
def store_clause(
    clause_lits: NDArray,
    clause_start: NDArray,
    clause_lbd: NDArray,
    clause_used: NDArray,
    store_top: NDArray,
    learned: NDArray,
    lit_nb: int,
    lbd: int,
) -> int:
    """
    Adds a clause of at least two literals to the store, with no watch and no node yet: attach_clause links its
    watches.

    The caller makes sure that the clause fits: nothing here tests the size of the store.

    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param clause_start: the first literal of each clause, and the number of literals after the last clause
    :type clause_start: NDArray
    :param clause_lbd: the LBD of each clause, KEPT_CLAUSE_LBD for a clause that the reduction must keep
    :type clause_lbd: NDArray
    :param clause_used: 1 for each clause that set a literal or failed since the last reduction, else 0
    :type clause_used: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param learned: the clause, one row [LIT_VAR_SIDE, LIT_VALUE] for each literal
    :type learned: NDArray
    :param lit_nb: the number of literals of the clause, at least 2
    :type lit_nb: int
    :param lbd: the LBD of the clause, the number of distinct levels of its literals
    :type lbd: int

    :return: the index of the clause
    :rtype: int
    """
    clause = store_top[STORE_CLAUSE_NB]
    start = store_top[STORE_LIT_NB]
    clause_lits[start : start + lit_nb, :LIT_WIDTH] = learned[:lit_nb]
    clause_lits[start : start + lit_nb, LIT_NODE] = -1
    clause_start[clause + 1] = start + lit_nb
    clause_lbd[clause] = lbd
    clause_used[clause] = 0  # the assertion at the backjump is not a use: each new clause sets its literal once
    store_top[STORE_CLAUSE_NB] = clause + 1
    store_top[STORE_LIT_NB] = start + lit_nb
    return clause


@njit(cache=True, inline="always")
def store_unit(unit_lits: NDArray, store_top: NDArray, var_side: int, value: int) -> None:
    """
    Adds a clause of one literal to the store of the unit clauses.

    The caller makes sure that the clause fits: nothing here tests the size of the store.

    :param unit_lits: the unit clauses, one row [LIT_VAR_SIDE, LIT_VALUE] for each
    :type unit_lits: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param var_side: the bound of the literal
    :type var_side: int
    :param value: the value of the literal
    :type value: int
    """
    unit = store_top[STORE_UNIT_NB]
    unit_lits[unit, LIT_VAR_SIDE] = var_side
    unit_lits[unit, LIT_VALUE] = value
    store_top[STORE_UNIT_NB] = unit + 1


@njit(cache=True)
def attach_clause(
    clause: int,
    clause_lits: NDArray,
    clause_start: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    store_top: NDArray,
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    mark: int,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    clause_head: NDArray,
    choicepoint: int,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
) -> bool:
    """
    Links the watches of a clause that store_clause added, at the level where the search continues, and sets its
    literal when the clause is unit there.

    The two watched literals are the literals that are not false, or, when fewer than two are not false, the false
    literals that became false last: when the search backjumps, these become free first. When exactly one literal is
    not false, the clause sets it, with REASON_CLAUSE. When all the literals are false, the level violates the clause:
    the watches are linked all the same, and the call returns false, so that the caller analyzes the clause as a
    conflict; the propagation then goes back to the row that made the second watch false, so that it finds the clause
    again when a backjump makes it unit.

    :param clause: the clause
    :type clause: int
    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param clause_start: the first literal of each clause, and the number of literals after the last clause
    :type clause_start: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch, -1 at the end of the list of a node
    :type watches: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched
    :type mark: int
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param clause_head: the first row whose watches the clause propagation has not visited yet, as a one-cell array
    :type clause_head: NDArray
    :param choicepoint: the current choice point, choicepoint_top[0]
    :type choicepoint: int
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray

    :return: false iff all the literals of the clause are false
    :rtype: bool
    """
    start = clause_start[clause]
    end = clause_start[clause + 1]
    # the rank of a literal: the row that made it false, and above all the rows for a literal that is not false
    first = second = -1
    first_rank = second_rank = -2
    free_nb = 0
    for lit in range(start, end):
        var_side = clause_lits[lit, LIT_VAR_SIDE]
        value = clause_lits[lit, LIT_VALUE]
        if lit_is_false(state, var_side, value):
            negation_var_side, negation_value = lit_negate(var_side, value)
            rank = first_row(itrail, itrail_last, negation_var_side, negation_value)
        else:
            rank = len(itrail)
            free_nb += 1
        if rank > first_rank:
            second, second_rank = first, first_rank
            first, first_rank = lit, rank
        elif rank > second_rank:
            second, second_rank = lit, rank
    # the two best literals go to the first two positions; the first swap can move the second best literal
    swap_lits(clause_lits, start, first)
    swap_lits(clause_lits, start + 1, first if second == start else second)
    for slot in range(2):
        watch_literal(
            clause_lits, bound_head, nodes, bound_start, watches, store_top, (clause << 1) | slot, start + slot
        )
    if free_nb == 0:
        # the caller analyzes the clause as a conflict, then backjumps. A backjump that keeps the second watch false and
        # frees the first one makes the clause unit, and no later change of the bound of the second watch visits it:
        # the walks start after the node of the last row of the bound (design/proposals/lcg.md, 4.8). Thus the
        # propagation goes back to the row that made the second watch false, and visits it again
        if second_rank >= 0:
            clause_head[0] = min(clause_head[0], second_rank)
        return False
    if free_nb == 1:
        _, utrail_sz, itrail_sz = assert_literal(
            state,
            utrail_log,
            utrail_indices,
            mark,
            utrail_top[0],
            itrail,
            itrail_last,
            itrail_top[0],
            choicepoint,
            clause_lits[start, LIT_VAR_SIDE],
            clause_lits[start, LIT_VALUE],
            REASON_CLAUSE,
            clause,
            triggered_propagators,
            entailed,
            triggers,
            triggers_offsets,
            propagator_infos,
        )
        utrail_top[0] = utrail_sz
        itrail_top[0] = itrail_sz
    return True


@njit(cache=True)
def apply_units(
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    mark: int,
    unit_lits: NDArray,
    unit_nb: int,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    choicepoint: int,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
) -> bool:
    """
    Applies the unit clauses at the root, after a return to the root, with REASON_ROOT: they hold for the rest of the
    search.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched, 0 at the root
    :type mark: int
    :param unit_lits: the unit clauses, one row [LIT_VAR_SIDE, LIT_VALUE] for each
    :type unit_lits: NDArray
    :param unit_nb: the number of unit clauses
    :type unit_nb: int
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param choicepoint: the current choice point, choicepoint_top[0]
    :type choicepoint: int
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray

    :return: false iff a unit clause is false at the choice point, which then holds no solution
    :rtype: bool
    """
    utrail_sz = utrail_top[0]
    itrail_sz = itrail_top[0]
    for unit in range(unit_nb):
        holds, utrail_sz, itrail_sz = assert_literal(
            state,
            utrail_log,
            utrail_indices,
            mark,
            utrail_sz,
            itrail,
            itrail_last,
            itrail_sz,
            choicepoint,
            unit_lits[unit, LIT_VAR_SIDE],
            unit_lits[unit, LIT_VALUE],
            REASON_ROOT,
            -1,
            triggered_propagators,
            entailed,
            triggers,
            triggers_offsets,
            propagator_infos,
        )
        if not holds:
            utrail_top[0] = utrail_sz
            itrail_top[0] = itrail_sz
            return False
    utrail_top[0] = utrail_sz
    itrail_top[0] = itrail_sz
    return True


@njit(cache=True, inline="always")
def store_has_room(
    clause_lits: NDArray,
    clause_start: NDArray,
    watches: NDArray,
    unit_lits: NDArray,
    store_top: NDArray,
    max_lit_nb: int,
) -> bool:
    """
    Returns whether the store has room for one more clause of at most max_lit_nb literals.

    :param clause_lits: the literals of the clauses
    :type clause_lits: NDArray
    :param clause_start: the first literal of each clause, and the number of literals after the last clause
    :type clause_start: NDArray
    :param watches: the watches
    :type watches: NDArray
    :param unit_lits: the unit clauses
    :type unit_lits: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param max_lit_nb: the largest number of literals of a clause
    :type max_lit_nb: int

    :return: true iff each array of the store has room for one more clause
    :rtype: bool
    """
    clause_nb = store_top[STORE_CLAUSE_NB]
    return (
        store_top[STORE_LIT_NB] + max_lit_nb <= len(clause_lits)
        and clause_nb + 2 <= len(clause_start)
        and (clause_nb + 1) << 1 <= len(watches)
        and store_top[STORE_UNIT_NB] + 1 <= len(unit_lits)
    )


@njit(cache=True)
def reduce_clause_store(
    clause_lits: NDArray,
    clause_start: NDArray,
    clause_lbd: NDArray,
    clause_used: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    store_top: NDArray,
    itrail: NDArray,
    itrail_sz: int,
    policy: int,
) -> int:
    """
    Deletes clauses that the store can delete, by use (design/proposals/lcg.md, 6.4, "By use"). A clause that is the
    reason of a row of the implication trail is locked: the conflict analysis can still read it. A clause of a nogood
    of the decisions (KEPT_CLAUSE_LBD) is kept, and so is a clause with an LBD of at most REDUCTION_GLUE_LBD that has a
    mark of use. The others are candidates, in this order: the clauses with no mark first, then the highest LBD first,
    then the oldest first. REDUCTION_HALF deletes the first half of the candidates; REDUCTION_UNUSED deletes each
    candidate with no mark, except the clauses learned since the last reduction, which have not had a full window.
    After the reduction, the marks are cleared.

    The other clauses move down, in the same order, with their literals in the same order: the two watched literals
    stay at the first two positions. The rows with REASON_CLAUSE get the new numbers of their clauses, and the nodes
    are made again (rebuild_nodes). A watch only tells which literals of a clause are watched, so the propagation of
    the clauses (clause_head) continues as before.

    The caller calls it only when no conflict is pending: a pending conflict can name a clause.

    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param clause_start: the first literal of each clause, and the number of literals after the last clause
    :type clause_start: NDArray
    :param clause_lbd: the LBD of each clause
    :type clause_lbd: NDArray
    :param clause_used: 1 for each clause that set a literal or failed since the last reduction, else 0
    :type clause_used: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch, -1 at the end of the list of a node
    :type watches: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_sz: the number of rows in use
    :type itrail_sz: int

    :param policy: REDUCTION_HALF or REDUCTION_UNUSED
    :type policy: int

    :return: the number of deleted clauses
    :rtype: int
    """
    clause_nb = store_top[STORE_CLAUSE_NB]
    kept = np.ones(clause_nb, dtype=np.bool_)
    for row in range(itrail_sz):
        if itrail[row, ITRAIL_REASON_KIND] == REASON_CLAUSE:
            kept[itrail[row, ITRAIL_REASON_DATA]] = False  # locked: not a candidate, and kept below
    lbds = clause_lbd[:clause_nb]
    used = clause_used[:clause_nb] != 0
    candidates = np.nonzero(kept & (lbds > KEPT_CLAUSE_LBD) & np.logical_not(used & (lbds <= REDUCTION_GLUE_LBD)))[0]
    if policy == REDUCTION_UNUSED:
        deleted = candidates[np.logical_not(used[candidates]) & (candidates < store_top[STORE_REDUCED_CLAUSE_NB])]
    else:
        # the clauses with no mark first, then the highest LBD: a stable sort keeps the oldest first among equals
        order_keys = used[candidates].astype(np.int64) * (np.int64(1) << 32) - lbds[candidates]
        deleted = candidates[np.argsort(order_keys, kind="mergesort")[: len(candidates) >> 1]]
    kept[:] = True
    kept[deleted] = False
    new_clauses = np.full(clause_nb, -1, dtype=np.int64)
    clause_sz = 0
    lit_nb = 0
    for clause in range(clause_nb):
        if kept[clause]:
            start = clause_start[clause]
            end = clause_start[clause + 1]
            # the literals move down, never up: a copy in increasing order reads each cell before it writes it
            for lit in range(start, end):
                clause_lits[lit_nb + lit - start, LIT_VAR_SIDE] = clause_lits[lit, LIT_VAR_SIDE]
                clause_lits[lit_nb + lit - start, LIT_VALUE] = clause_lits[lit, LIT_VALUE]
            lit_nb += end - start
            # clause_sz + 1 <= clause + 1: the cell of the next clause is still read after this write
            clause_start[clause_sz + 1] = lit_nb
            clause_lbd[clause_sz] = clause_lbd[clause]
            clause_used[clause_sz] = 0  # a new window starts for each clause that the reduction keeps
            new_clauses[clause] = clause_sz
            clause_sz += 1
    store_top[STORE_CLAUSE_NB] = clause_sz
    store_top[STORE_LIT_NB] = lit_nb
    store_top[STORE_REDUCED_CLAUSE_NB] = clause_sz
    for row in range(itrail_sz):
        if itrail[row, ITRAIL_REASON_KIND] == REASON_CLAUSE:
            itrail[row, ITRAIL_REASON_DATA] = new_clauses[itrail[row, ITRAIL_REASON_DATA]]
    rebuild_nodes(clause_lits, clause_start, bound_head, nodes, bound_start, watches, store_top, itrail, itrail_sz)
    return len(deleted)


@njit(cache=True)
def rebuild_nodes(
    clause_lits: NDArray,
    clause_start: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    store_top: NDArray,
    itrail: NDArray,
    itrail_sz: int,
) -> None:
    """
    Makes the nodes again from the watched literals of the store, and gives each row of the implication trail the last
    node of its bound that is false at its value (design/proposals/lcg.md, 4.8).

    The nodes of a bound get consecutive rows, in the order of their keys, and bound_start tells where they start: the
    lookups of find_node search them by bisection. A node with no watch goes away. The literals that are not watched
    lose their node. The rows of the implication trail can be at any level, and the next walk of a bound starts after
    the node of its last row.

    :param clause_lits: the literals of the clauses, one row [LIT_VAR_SIDE, LIT_VALUE, LIT_NODE] for each
    :type clause_lits: NDArray
    :param clause_start: the first literal of each clause, and the number of literals after the last clause
    :type clause_start: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch, -1 at the end of the list of a node
    :type watches: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes, and the conflicts of the next
                      reduction, in the STORE_* cells
    :type store_top: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_sz: the number of rows in use
    :type itrail_sz: int
    """
    clause_nb = store_top[STORE_CLAUSE_NB]
    clause_lits[: store_top[STORE_LIT_NB], LIT_NODE] = -1
    # one sort key for each watch: its bound in the high 32 bits, the key of its literal, made positive, in the low ones
    watch_keys = np.empty(clause_nb << 1, dtype=np.int64)
    for watch in range(clause_nb << 1):
        lit = clause_start[watch >> 1] + (watch & 1)
        bound = clause_lits[lit, LIT_VAR_SIDE] ^ 1
        watch_keys[watch] = (np.int64(bound) << 32) | (bound_key(bound & 1, clause_lits[lit, LIT_VALUE]) - INT32_MIN)
    bound_head[:] = -1
    bound_start[:] = 0
    node = -1
    previous_watch_key = -1
    for watch in np.argsort(watch_keys, kind="mergesort"):
        watch_key = watch_keys[watch]
        if watch_key != previous_watch_key:
            bound = watch_key >> 32
            node += 1
            nodes[node, NODE_KEY] = (watch_key & 0xFFFFFFFF) + INT32_MIN
            nodes[node, NODE_NEXT] = -1
            nodes[node, NODE_WATCH] = -1
            if node > 0 and previous_watch_key >> 32 == bound:
                nodes[node - 1, NODE_NEXT] = node
            else:
                bound_head[bound] = node
            bound_start[bound + 1] += 1
            previous_watch_key = watch_key
        clause_lits[clause_start[watch >> 1] + (watch & 1), LIT_NODE] = node
        watches[watch] = nodes[node, NODE_WATCH]
        nodes[node, NODE_WATCH] = watch
    store_top[STORE_NODE_NB] = node + 1
    for bound in range(len(bound_head)):
        bound_start[bound + 1] += bound_start[bound]
    for row in range(itrail_sz):
        bound = itrail[row, ITRAIL_VAR_SIDE]
        itrail[row, ITRAIL_NODE] = last_node_below(
            nodes, bound_start[bound], bound_start[bound + 1], bound_key(bound & 1, itrail[row, ITRAIL_VALUE])
        )


def allocate_clause_store(
    domain_nb: int,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]:
    """
    Allocates an empty store of learned clauses.

    The store has as many nodes as literals: a node is made only for a literal that gets a watch and has no node yet,
    and the rebuild makes at most one node for each watched literal, so the nodes never outnumber the literals. When
    clause_lits grows, nodes must grow with it.

    :param domain_nb: the number of variables of the problem
    :type domain_nb: int

    :return: clause_lits; clause_start; clause_lbd and clause_used, as long as clause_start so that store_has_room
             tests them;
             bound_head; nodes; bound_start; watches; unit_lits; store_top, with the first reduction after
             REDUCTION_FIRST conflicts; clause_head
    :rtype: Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]
    """
    clause_nb = 1 << 10
    # a learned clause has at most one literal for each bound
    lit_nb = max(1 << 14, 2 * (domain_nb << 1))
    clause_lits = np.empty((lit_nb, CLAUSE_LIT_WIDTH), dtype=np.int32)
    clause_start = np.zeros(clause_nb + 1, dtype=np.int32)
    clause_lbd = np.zeros(clause_nb + 1, dtype=np.int32)
    clause_used = np.zeros(clause_nb + 1, dtype=np.uint8)
    bound_head = np.full(domain_nb << 1, -1, dtype=np.int32)
    nodes = np.empty((lit_nb, NODE_WIDTH), dtype=np.int32)
    bound_start = np.zeros((domain_nb << 1) + 1, dtype=np.int32)
    watches = np.empty(clause_nb << 1, dtype=np.int32)
    unit_lits = np.empty((1 << 6, LIT_WIDTH), dtype=np.int32)
    store_top = np.zeros(STORE_WIDTH, dtype=np.int64)
    store_top[STORE_REDUCTION_CONFLICT_NB] = REDUCTION_FIRST
    clause_head = np.zeros(1, dtype=np.int64)
    return (
        clause_lits,
        clause_start,
        clause_lbd,
        clause_used,
        bound_head,
        nodes,
        bound_start,
        watches,
        unit_lits,
        store_top,
        clause_head,
    )
