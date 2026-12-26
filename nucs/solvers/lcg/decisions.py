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
The decisions of lazy clause generation as literals (design/proposals/lcg.md, 4.2).

Each decision is one literal on its own choice point. decision_literal maps the result of a domain heuristic:

- DECISION_LE at v gives [x <= v], and DECISION_GT at v gives [x >= v + 1];
- DECISION_EQ at the min or the max of the domain gives one literal, [x <= v] or [x >= v];
- DECISION_EQ at an interior v gives two literals on two choice points: [x <= v], then [x >= v].

The second literal waits in pending_lit while the first one propagates; no choice point opens for it when the
propagation makes it true or false.

This keeps the value order of BacktrackSolver: v, then the values below v, then above v. A choice point holds only
the marks of the two trails: the learned clause gives the next branch.

The assumptions come before the decisions of the heuristics: the fixings of a neighborhood (see
LcgSolver._apply_neighborhood). decide_assumptions decides all of them on one choice point, the level of the
assumptions, so that the descent propagates them in one fixpoint. A learned clause has the negation of each fixing
that it uses, so it stays true in the next neighborhoods. A level with more than one decision gives no UIP to a
conflict at that level: learn_and_backjump then ends the neighborhood.
"""

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DECISION_EQ, DECISION_LE, DOMAIN_MAX, DOMAIN_MIN
from nucs.numba_helper import njit_no_refcount
from nucs.solvers.choicepoints import CHOICEPOINT_ITRAIL_MARK, CHOICEPOINT_UTRAIL_MARK
from nucs.solvers.lcg.clause_store import assert_literal
from nucs.solvers.lcg.implication_trail import ITRAIL_STEP_ROW_NB, REASON_DECISION, itrail_push_events
from nucs.solvers.lcg.literals import lit_is_unassigned
from nucs.solvers.propagation_steps import update_propagators
from nucs.solvers.state import tighten_at

# The cells of pending_lit, the second literal of an interior EQ: its var_side (-1 when none) and its value.
PENDING_LIT_VAR_SIDE = 0
PENDING_LIT_VALUE = 1

# The columns of the assumptions: a variable of the neighborhood and the value that fixes it.
ASSUMPTION_VARIABLE = 0
ASSUMPTION_VALUE = 1
ASSUMPTION_WIDTH = 2

# What decide_assumptions returns.
ASSUMPTIONS_TRUE = 0  # all the assumptions are true: no choice point
ASSUMPTIONS_DECIDED = 1  # the assumptions that were not true are decided on a new choice point
ASSUMPTIONS_FALSE = 2  # an assumption is false: the neighborhood holds no better solution
ASSUMPTIONS_ROOM = 3  # the implication trail has no room for their rows: the caller grows it and calls again


@njit(cache=True, inline="always")
def decision_literal(
    domain_min: int, domain_max: int, variable: int, kind: int, value: int, pending_lit: NDArray
) -> tuple[int, int]:
    """
    Returns the literal of a decision of a domain heuristic, and writes the second literal of an interior EQ in
    pending_lit.

    An EQ value at or outside a bound gives one literal at that bound, as branch clamps the value.

    :param domain_min: the min of the domain of the variable
    :type domain_min: int
    :param domain_max: the max of the domain of the variable
    :type domain_max: int
    :param variable: the variable of the decision
    :type variable: int
    :param kind: the kind of split, one of DECISION_LE, DECISION_GT and DECISION_EQ
    :type kind: int
    :param value: the value the domain is split at
    :type value: int
    :param pending_lit: the second literal of an interior EQ, see PENDING_LIT_*; it does not change for the other
                        decisions
    :type pending_lit: NDArray

    :return: the var_side and the value of the literal to apply now
    :rtype: Tuple[int, int]
    """
    if kind == DECISION_EQ:
        if value >= domain_max:
            return (variable << 1) | DOMAIN_MIN, domain_max
        if value <= domain_min:
            return (variable << 1) | DOMAIN_MAX, domain_min
        pending_lit[PENDING_LIT_VAR_SIDE] = (variable << 1) | DOMAIN_MIN
        pending_lit[PENDING_LIT_VALUE] = value
        return (variable << 1) | DOMAIN_MAX, value
    if kind == DECISION_LE:
        return (variable << 1) | DOMAIN_MAX, value
    return (variable << 1) | DOMAIN_MIN, value + 1


@njit(cache=True, inline="always")
def take_pending_lit(state: NDArray, pending_lit: NDArray) -> tuple[int, int]:
    """
    Returns the second literal of an interior EQ when it is still a decision to make, and clears it.

    :param state: all the backtrackable state, whose head holds the bounds of the domains
    :type state: NDArray
    :param pending_lit: the second literal of an interior EQ, see PENDING_LIT_*
    :type pending_lit: NDArray

    :return: the var_side and the value of the literal, or a var_side of -1 when there is none, or when the
             propagation of the first literal made it true or false
    :rtype: Tuple[int, int]
    """
    var_side = pending_lit[PENDING_LIT_VAR_SIDE]
    value = pending_lit[PENDING_LIT_VALUE]
    pending_lit[PENDING_LIT_VAR_SIDE] = -1
    if var_side < 0 or not lit_is_unassigned(state, var_side, value):
        return -1, 0
    return var_side, value


@njit(cache=True, inline="always")
def open_choicepoint(utrail_top: NDArray, choicepoints: NDArray, choicepoint_top: NDArray, itrail_top: NDArray) -> int:
    """
    Opens a choice point above the current one: a new level.

    The current choice point records the sizes of the two trails, and a backjump to it goes back to them. The new one
    gets the same undo trail mark. Unlike branch, it parks no alternative: the learned clause gives the next branch.

    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param itrail_top: the number of rows of the implication trail in use, as a one-cell array
    :type itrail_top: NDArray

    :return: the new choice point
    :rtype: int
    """
    level = choicepoint_top[0]
    choicepoint = level + 1
    choicepoints[level, CHOICEPOINT_ITRAIL_MARK] = itrail_top[0]
    choicepoints[level, CHOICEPOINT_UTRAIL_MARK] = utrail_top[0]
    choicepoints[choicepoint, CHOICEPOINT_UTRAIL_MARK] = utrail_top[0]
    choicepoint_top[0] = choicepoint
    return choicepoint


@njit_no_refcount
def decide(
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
    var_side: int,
    value: int,
) -> None:
    """
    Makes a decision literal true on a new choice point.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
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
    :param var_side: the bound of the decision literal, (variable << 1) | side
    :type var_side: int
    :param value: the value of the decision literal
    :type value: int
    """
    mark = utrail_top[0]  # the choice point is pushed at the mark
    choicepoint = open_choicepoint(utrail_top, choicepoints, choicepoint_top, itrail_top)
    _, utrail_sz, itrail_sz = assert_literal(
        state,
        utrail_log,
        utrail_indices,
        mark,
        mark,
        itrail,
        itrail_last,
        itrail_top[0],
        choicepoint,
        var_side,
        value,
        REASON_DECISION,
        -1,
        triggered_propagators,
        entailed,
        triggers,
        triggers_offsets,
        propagator_infos,
    )
    utrail_top[0] = utrail_sz
    itrail_top[0] = itrail_sz


@njit_no_refcount
def decide_assumptions(
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
    assumptions: NDArray,
) -> int:
    """
    Fixes each variable of the assumptions that is not bound to its value, on one new choice point.

    Each fixing adds REASON_DECISION rows on that choice point, so the level holds more than one decision.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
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
    :param assumptions: the variables to fix and their values, in the ASSUMPTION_* columns
    :type assumptions: NDArray

    :return: ASSUMPTIONS_TRUE, ASSUMPTIONS_DECIDED, ASSUMPTIONS_FALSE or ASSUMPTIONS_ROOM
    :rtype: int
    """
    open_nb = 0
    for idx in range(len(assumptions)):
        cell_idx = assumptions[idx, ASSUMPTION_VARIABLE] << 1
        value = assumptions[idx, ASSUMPTION_VALUE]
        if value < state[cell_idx] or value > state[cell_idx | 1]:
            return ASSUMPTIONS_FALSE
        if state[cell_idx] < state[cell_idx | 1]:
            open_nb += 1
    if open_nb == 0:
        return ASSUMPTIONS_TRUE
    itrail_sz = itrail_top[0]
    # two rows for each fixing, and the rows of the next step
    if itrail_sz + 2 * open_nb + ITRAIL_STEP_ROW_NB > len(itrail):
        return ASSUMPTIONS_ROOM
    mark = utrail_top[0]
    choicepoint = open_choicepoint(utrail_top, choicepoints, choicepoint_top, itrail_top)
    utrail_sz = mark
    for idx in range(len(assumptions)):
        variable = assumptions[idx, ASSUMPTION_VARIABLE]
        value = assumptions[idx, ASSUMPTION_VALUE]
        if state[variable << 1] == state[(variable << 1) | 1]:
            continue
        events, utrail_sz = tighten_at(state, utrail_log, utrail_indices, mark, utrail_sz, variable, value, value)
        itrail_sz = itrail_push_events(
            itrail, itrail_last, itrail_sz, state, variable, events, choicepoint, REASON_DECISION, -1, -1, -1
        )
        update_propagators(
            state, triggered_propagators, entailed, triggers, triggers_offsets, propagator_infos, variable, events, -1
        )
    utrail_top[0] = utrail_sz
    itrail_top[0] = itrail_sz
    return ASSUMPTIONS_DECIDED
