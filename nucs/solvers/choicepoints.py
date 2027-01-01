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
# Copyright 2024-2027 - Yan Georget
###############################################################################

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    BB_BOUND,
    BB_VALUE,
    BB_VARIABLE,
    DECISION_EQ,
    DECISION_GT,
    DECISION_LE,
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_NONE,
)
from nucs.numba_helper import njit_no_refcount
from nucs.problems.problem import OFFSETS_STATE, OFFSETS_STATE_HINT
from nucs.solvers.propagation_steps import update_propagators
from nucs.solvers.state import tighten_at, unbound_index, utrail_undo
from nucs.statistics import STATS_IDX_SOLVER_BACKTRACK_NB

# The columns of a choice point: the trail sizes when it branched, and the tightening that the search applies when it
# resumes it. They are not trailed, because backtrack must apply the alternative after the undo. LcgSolver writes only
# the two marks: its learned clauses give the next branch.
CHOICEPOINT_UTRAIL_MARK = 0  # the size that utrail_undo restores
CHOICEPOINT_VARIABLE = 1
CHOICEPOINT_BOUND = 2
CHOICEPOINT_VALUE = 3
# the size that itrail_pop restores, LcgSolver only
CHOICEPOINT_ITRAIL_MARK = 4
CHOICEPOINT_WIDTH = 5


@njit(cache=True)
def choicepoint_init(
    state: NDArray,
    entailed: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    domains: NDArray,
    unbound_variable_nb: int,
    offsets: NDArray,
) -> None:
    """
    Initializes the choice points.

    utrail_indices must be cleared: an old index can fall in the new live range and skip a write that needs trailing.
    The trailed prefix of each state block is cleared, because the undo trail is dropped and zero is the root value of a
    block. The hint suffixes stay: a hint is valid at any node, and the warm permutations of alldifferent and gcc are
    worth keeping. The prefixes are cleared one by one, because they are interleaved with the hints.

    :param state: all the backtrackable state
    :type state: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per cell
    :type utrail_indices: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param domains: the domains
    :type domains: NDArray
    :param unbound_variable_nb: the number of unbound variables
    :type unbound_variable_nb: int
    :param offsets: the CSR offsets, whose OFFSETS_STATE and OFFSETS_STATE_HINT columns delimit the
                    trailed prefix of each propagator's state block
    :type offsets: NDArray
    """
    for variable in range(len(domains)):
        cell_idx = variable << 1
        state[cell_idx] = domains[variable, DOMAIN_MIN]
        state[cell_idx | 1] = domains[variable, DOMAIN_MAX]
    state[unbound_index(state)] = unbound_variable_nb
    for propagator in range(len(offsets) - 1):
        state[offsets[propagator, OFFSETS_STATE] : offsets[propagator, OFFSETS_STATE_HINT]] = 0
    entailed.fill(0)
    utrail_indices.fill(-1)
    choicepoints[0, CHOICEPOINT_UTRAIL_MARK] = utrail_top[0] = choicepoint_top[0] = 0


@njit(cache=True, inline="always")
def park_alternative(choicepoints: NDArray, choicepoint: int, mark: int, variable: int, bound: int, value: int) -> None:
    """
    Records on a choice point the alternative to apply when the search resumes it.

    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint: the choice point
    :type choicepoint: int
    :param mark: the undo trail size when the choice point branched
    :type mark: int
    :param variable: the variable of the alternative
    :type variable: int
    :param bound: the side of its domain the alternative tightens
    :type bound: int
    :param value: the value the alternative tightens that side to
    :type value: int
    """
    choicepoints[choicepoint, CHOICEPOINT_UTRAIL_MARK] = mark
    choicepoints[choicepoint, CHOICEPOINT_VARIABLE] = variable
    choicepoints[choicepoint, CHOICEPOINT_BOUND] = bound
    choicepoints[choicepoint, CHOICEPOINT_VALUE] = value


@njit(cache=True, inline="always")
def bounds_after_tightening(domain_min: int, domain_max: int, bound: int, value: int) -> tuple[int, int]:
    """
    Returns a domain after one of its bounds is tightened to a value.

    A value that does not tighten the bound leaves it. The result can be empty: the caller decides what that means.

    :param domain_min: the min of the domain
    :type domain_min: int
    :param domain_max: the max of the domain
    :type domain_max: int
    :param bound: the side of the domain to tighten, DOMAIN_MIN or DOMAIN_MAX
    :type bound: int
    :param value: the value to tighten that side to
    :type value: int

    :return: the new min and the new max of the domain
    :rtype: Tuple[int, int]
    """
    if bound == DOMAIN_MIN:
        return max(value, domain_min), domain_max
    return domain_min, min(value, domain_max)


@njit_no_refcount
def branch(
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    variable: int,
    kind: int,
    value: int,
) -> int:
    """
    Applies a decision: explores one branch and parks the alternatives.

    A push copies nothing: it records the undo trail position and the alternative to apply on return, a single-bound
    tightening, which is safe to apply again. Only the explored branch is written.

    The alternatives are parked on the choice points below the explored one, deepest first, so that backtrack meets them
    in that order; DECISION_EQ parks two. The choice point above gets the same mark, because the search works there
    next.

    An EQ value outside the domain is clamped into it (min_cost returns -1 when no value has a positive cost): the split
    stays a partition, so the enumeration is complete.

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
    :param variable: the variable being branched on
    :type variable: int
    :param kind: the kind of split, one of DECISION_LE, DECISION_GT and DECISION_EQ
    :type kind: int
    :param value: the value the domain is split at
    :type value: int

    :return: the events triggered in the explored branch
    :rtype: int
    """
    choicepoint = choicepoint_top[0]
    cell_idx = variable << 1
    domain_min = state[cell_idx]
    domain_max = state[cell_idx | 1]
    mark = utrail_top[0]
    if kind == DECISION_EQ:
        value = min(max(value, domain_min), domain_max)
        # an EQ at a bound of the domain is a two-way split
        if value == domain_min:
            kind = DECISION_LE
        elif value == domain_max:
            kind = DECISION_GT
            value = domain_max - 1
    if kind == DECISION_LE:
        park_alternative(choicepoints, choicepoint, mark, variable, DOMAIN_MIN, value + 1)
        choicepoints[choicepoint + 1, CHOICEPOINT_UTRAIL_MARK] = mark
        choicepoint_top[0] = choicepoint + 1
        new_min, new_max = domain_min, value
    elif kind == DECISION_GT:
        park_alternative(choicepoints, choicepoint, mark, variable, DOMAIN_MAX, value)
        choicepoints[choicepoint + 1, CHOICEPOINT_UTRAIL_MARK] = mark
        choicepoint_top[0] = choicepoint + 1
        new_min, new_max = value + 1, domain_max
    else:
        # the search resumes the alternative with the smaller depth last
        park_alternative(choicepoints, choicepoint, mark, variable, DOMAIN_MIN, value + 1)
        park_alternative(choicepoints, choicepoint + 1, mark, variable, DOMAIN_MAX, value - 1)
        choicepoints[choicepoint + 2, CHOICEPOINT_UTRAIL_MARK] = mark
        choicepoint_top[0] = choicepoint + 2
        new_min, new_max = value, value
    # the choice point was pushed at the mark
    events, utrail_sz = tighten_at(state, utrail_log, utrail_indices, mark, mark, variable, new_min, new_max)
    utrail_top[0] = utrail_sz
    return events


@njit(cache=True, inline="always")
def strictly_better(value: int, bound: int) -> int:
    """
    Returns the bound that a solution must reach to be strictly better than a value of the objective.

    :param value: the best value of the objective so far
    :type value: int
    :param bound: the side of the domain of the objective that the bound tightens: DOMAIN_MAX when minimizing
    :type bound: int

    :return: value - 1 when minimizing, value + 1 when maximizing
    :rtype: int
    """
    return value + 1 if bound == DOMAIN_MIN else value - 1


@njit(cache=True, inline="always")
def tighten_objective(
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    mark: int,
    variable: int,
    value: int,
    bound: int,
) -> int:
    """
    Applies a branch-and-bound bound to one choice point, and empties it when no better solution is left.

    The bound holds for all the remaining search: backtrack applies it to each choice point that the search resumes. The
    tightening is monotone and idempotent, so a second application does nothing. OPTIM_RESET calls this at the root with
    a mark of 0; the clamp is redundant there, but it keeps the function safe for all callers.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the choice point being tightened branched, 0 at the root
    :type mark: int
    :param variable: the variable being optimized
    :type variable: int
    :param value: the best value found so far for that variable
    :type value: int
    :param bound: the side of its domain the bound tightens
    :type bound: int

    :return: the events triggered by the tightening, EVENT_MASK_NONE when it changed nothing,
             -1 when the choice point wipes out
    :rtype: int
    """
    cell_idx = variable << 1
    better = strictly_better(value, bound)
    new_min, new_max = bounds_after_tightening(state[cell_idx], state[cell_idx | 1], bound, better)
    if new_min > new_max:
        return -1
    events, utrail_sz = tighten_at(state, utrail_log, utrail_indices, mark, utrail_top[0], variable, new_min, new_max)
    utrail_top[0] = utrail_sz
    return events


@njit_no_refcount
def backtrack(
    statistics: NDArray,
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    entailed: NDArray,
    triggered_propagators: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
    bb: NDArray,
) -> bool:
    """
    Backtracks to the deepest choice point that can still hold a solution.

    A pop replays the undo log back to the mark, then applies the parked alternative through the write barrier, so that
    a later backtrack undoes it. The undo also reactivates the entailed propagators: the entailment flags are cells of
    the state.

    When optimizing, the objective bound is applied again to the resumed choice point; a choice point that it empties
    cannot hold a better solution, and the search pops again.

    :param statistics: the statistics array
    :type statistics: NDArray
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
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param triggered_propagators: the set propagators that are currently triggered as a Numpy array
    :type triggered_propagators: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator
    :type propagator_infos: NDArray
    :param bb: the branch-and-bound bound as a Numpy array of variable, bound and value,
               whose variable is -1 when not optimizing
    :type bb: NDArray

    :return: true iff it is possible to backtrack
    :rtype: bool
    """
    optimized_variable = bb[BB_VARIABLE]
    while choicepoint_top[0] > 0:
        choicepoint_top[0] -= 1
        choicepoint = choicepoint_top[0]
        statistics[STATS_IDX_SOLVER_BACKTRACK_NB] += 1
        mark = choicepoints[choicepoint, CHOICEPOINT_UTRAIL_MARK]
        utrail_undo(state, utrail_log, utrail_indices, utrail_top, mark)
        variable = choicepoints[choicepoint, CHOICEPOINT_VARIABLE]
        cell_idx = variable << 1
        new_min, new_max = bounds_after_tightening(
            state[cell_idx],
            state[cell_idx | 1],
            choicepoints[choicepoint, CHOICEPOINT_BOUND],
            choicepoints[choicepoint, CHOICEPOINT_VALUE],
        )
        events, utrail_sz = tighten_at(
            state, utrail_log, utrail_indices, mark, utrail_top[0], variable, new_min, new_max
        )
        utrail_top[0] = utrail_sz
        if events != EVENT_MASK_NONE:
            update_propagators(
                state,
                triggered_propagators,
                entailed,
                triggers,
                triggers_offsets,
                propagator_infos,
                variable,
                events,
                -1,
            )
        if optimized_variable < 0:
            return True
        events = tighten_objective(
            state,
            utrail_log,
            utrail_top,
            utrail_indices,
            mark,
            optimized_variable,
            bb[BB_VALUE],
            bb[BB_BOUND],
        )
        if events < 0:  # the choice point cannot hold a better solution
            continue
        if events != EVENT_MASK_NONE:
            update_propagators(
                state,
                triggered_propagators,
                entailed,
                triggers,
                triggers_offsets,
                propagator_infos,
                optimized_variable,
                events,
                -1,
            )
        return True
    return False
