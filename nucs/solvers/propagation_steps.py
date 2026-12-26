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
The steps of one propagator call, which bc_algorithm and lcg_algorithm share. update_propagators also schedules the
propagators that a decision or a backtrack wakes.

Each step is inlined: the two loops are compiled without the refcount runtime (see bc_algorithm).
"""

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, EVENT_NB, PROP_FLAG_LOCAL_GUARDS
from nucs.problems.problem import INFO_PRIORITY
from nucs.propagators.guards import GUARD_BIAS
from nucs.solvers.buckets import STORAGE_OFFSET, buckets_add
from nucs.solvers.state import tighten_at, utrail_push, utrail_set
from nucs.statistics import (
    STATS_ALG_IDX_FILTER_NO_CHANGE_NB,
    STATS_IDX_PROPAGATOR_FILTER_NO_CHANGE_NB,
)


@njit(cache=True, inline="always")
def gather_domains(
    prop_domains: NDArray, propagator_variables: NDArray, prop_var_start: int, prop_var_end: int, state: NDArray
) -> None:
    """
    Copies the domains of the variables of a propagator into its scratch buffer, as scalars.

    A row assignment becomes a generic array copy whose setup costs much more than the eight bytes that it moves: scalar
    stores took magic sequence from 90 ms to 59 ms, and reading from state to 55 ms.

    :param prop_domains: the scratch buffer, sized to the propagator's arity
    :type prop_domains: NDArray
    :param propagator_variables: the variables of every propagator, concatenated
    :type propagator_variables: NDArray
    :param prop_var_start: where the propagator's variables start in propagator_variables
    :type prop_var_start: int
    :param prop_var_end: where they end
    :type prop_var_end: int
    :param state: all the backtrackable state
    :type state: NDArray
    """
    for var_idx in range(prop_var_end - prop_var_start):
        cell_idx = propagator_variables[prop_var_start + var_idx] << 1
        prop_domains[var_idx, DOMAIN_MIN] = state[cell_idx]
        prop_domains[var_idx, DOMAIN_MAX] = state[cell_idx | 1]


@njit(cache=True, inline="always")
def utrail_state_prefix(
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    prop_state_start: int,
    prop_state_hint: int,
    flags: int,
) -> int:
    """
    Trails the trailed prefix of the state block of a propagator before it runs.

    utrail_set does nothing for a cell already trailed at this choice point, so the propagator can write its block
    directly. The cost is one load per trailed cell per call.

    The call can replace the local guards of the propagator, which are not trailed. So the cell that tells if they are
    valid becomes 0 before the trail logs it: a backtrack over this call also gives 0.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched
    :type mark: int
    :param utrail_sz: the number of entries currently on the undo trail
    :type utrail_sz: int
    :param prop_state_start: where the block starts in state
    :type prop_state_start: int
    :param prop_state_hint: where its untrailed hint suffix starts, the end of the prefix
    :type prop_state_hint: int
    :param flags: the PROP_FLAG_* of the algorithm of the propagator
    :type flags: int

    :return: the new undo trail size
    :rtype: int
    """
    if flags & PROP_FLAG_LOCAL_GUARDS:
        state[np.uint64(prop_state_hint - 1)] = 0
    for cell in range(prop_state_start, prop_state_hint):
        utrail_sz = utrail_set(state, utrail_log, utrail_indices, mark, utrail_sz, cell, state[cell], state[cell])
    return utrail_sz


@njit(cache=True, inline="always")
def record_entailment(
    entailed: NDArray, utrail_log: NDArray, utrail_indices: NDArray, utrail_sz: int, entailed_idx: int, prop_idx: int
) -> int:
    """
    Sets the entailment flag of a propagator and trails it.

    Entailment is monotone in a branch and the flag was clear, so it is trailed at most once per choice point.

    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param utrail_sz: the number of entries currently on the undo trail
    :type utrail_sz: int
    :param entailed_idx: where the entailment flags start in state
    :type entailed_idx: int
    :param prop_idx: the propagator
    :type prop_idx: int

    :return: the new undo trail size
    :rtype: int
    """
    if not entailed[prop_idx]:
        utrail_sz = utrail_push(utrail_log, utrail_indices, utrail_sz, entailed_idx + prop_idx, 0)
        entailed[prop_idx] = 1
    return utrail_sz


@njit(cache=True, inline="always")
def count_no_change(statistics: NDArray, algorithm_stats: int) -> None:
    """
    Counts a call that changed no domain, globally and for its algorithm.

    :param statistics: the statistics array
    :type statistics: NDArray
    :param algorithm_stats: where the algorithm's tail of the statistics array starts
    :type algorithm_stats: int
    """
    statistics[STATS_IDX_PROPAGATOR_FILTER_NO_CHANGE_NB] += 1
    statistics[algorithm_stats + STATS_ALG_IDX_FILTER_NO_CHANGE_NB] += 1


# inlined: LLVM does not inline a function this size, and this is the hot path of each propagator call
@njit(cache=True, inline="always")
def update_domains(
    skip_prop_idx: int,
    prop_var_start: int,
    prop_var_end: int,
    prop_domains: NDArray,
    propagator_variables: NDArray,
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
) -> tuple[bool, int]:
    """
    Applies a propagator's computed prop_domains and schedules the propagators triggered by the changes.

    :param skip_prop_idx: the propagator whose domains these are when it is idempotent, so that its own writes do
                          not schedule it again; -1 when it is not, so that it is rescheduled like any other
    :type skip_prop_idx: int
    :param prop_var_start: where the propagator's variables start in propagator_variables
    :type prop_var_start: int
    :param prop_var_end: where they end
    :type prop_var_end: int
    :param prop_domains: the domains computed by the propagator
    :type prop_domains: NDArray
    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param state: all the backtrackable state: the domain bounds, the unbound-variable count and,
                  from there on, whatever else is trailed
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched
    :type mark: int
    :param utrail_sz: the number of entries currently on the undo trail
    :type utrail_sz: int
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

    :return: true iff no domain was changed, and the new undo trail size
    :rtype: Tuple[bool, int]
    """
    no_changes = True
    for var_idx in range(prop_var_end - prop_var_start):
        variable = propagator_variables[prop_var_start + var_idx]
        # read the bounds from state, so that the compiler sees that tighten_at reloads them
        cell_idx = variable << 1
        if state[cell_idx] != state[cell_idx | 1]:
            events, utrail_sz = tighten_at(
                state,
                utrail_log,
                utrail_indices,
                mark,
                utrail_sz,
                variable,
                prop_domains[var_idx, DOMAIN_MIN],
                prop_domains[var_idx, DOMAIN_MAX],
            )
            if events:
                update_propagators(
                    state,
                    triggered_propagators,
                    entailed,
                    triggers,
                    triggers_offsets,
                    propagator_infos,
                    variable,
                    events,
                    skip_prop_idx,
                )
                no_changes = False
    return no_changes, utrail_sz


# inlined: it is a callee of bc_algorithm, which is compiled without the refcount runtime
@njit(cache=True, inline="always")
def update_domains_of_copies(
    skip_prop_idx: int,
    prop_var_start: int,
    prop_var_end: int,
    prop_domains: NDArray,
    propagator_variables: NDArray,
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
) -> tuple[bool, bool, int]:
    """
    Applies prop_domains for a propagator that has a variable more than once, and schedules the triggered propagators.

    The propagator narrows each copy soundly, but can give the copies different bounds, even disjoint ones, and not
    fail. update_domains would let a later copy undo an earlier one. So this write-back:

    - intersects each copy with the current bounds, and fails on an empty intersection;
    - does not skip a fixed variable: a later copy must still agree with it;
    - schedules the propagator again when a copy that it wrote is wider than the final bounds, even when it is
      idempotent: it did not see these bounds. When each copy equals them, an idempotent propagator is not scheduled.

    The test uses the final bounds: when copy 0 writes min 1 and copy 1 then min 2, no write is clipped, but the
    propagator saw min 1 on copy 0.

    :param skip_prop_idx: the propagator whose domains these are when it is idempotent, so that its own writes
                          schedule it again only when its copies disagree; -1 when it is not, so that it is
                          rescheduled like any other
    :type skip_prop_idx: int
    :param prop_var_start: where the propagator's variables start in propagator_variables
    :type prop_var_start: int
    :param prop_var_end: where they end
    :type prop_var_end: int
    :param prop_domains: the domains computed by the propagator
    :type prop_domains: NDArray
    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param state: all the backtrackable state: the domain bounds, the unbound-variable count and,
                  from there on, whatever else is trailed
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param mark: the undo trail size when the current choice point branched
    :type mark: int
    :param utrail_sz: the number of entries currently on the undo trail
    :type utrail_sz: int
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

    :return: false iff the copies of a variable have an empty intersection, true iff no domain was changed, and the
             new undo trail size
    :rtype: Tuple[bool, bool, int]
    """
    no_changes = True
    for var_idx in range(prop_var_end - prop_var_start):
        variable = propagator_variables[prop_var_start + var_idx]
        cell_idx = variable << 1
        new_min = max(state[cell_idx], prop_domains[var_idx, DOMAIN_MIN])
        new_max = min(state[cell_idx | 1], prop_domains[var_idx, DOMAIN_MAX])
        if new_min > new_max:
            return False, no_changes, utrail_sz
        events, utrail_sz = tighten_at(state, utrail_log, utrail_indices, mark, utrail_sz, variable, new_min, new_max)
        if events:
            update_propagators(
                state,
                triggered_propagators,
                entailed,
                triggers,
                triggers_offsets,
                propagator_infos,
                variable,
                events,
                skip_prop_idx,
            )
            no_changes = False
    schedule_if_copies_disagree(
        skip_prop_idx,
        prop_var_start,
        prop_var_end,
        prop_domains,
        propagator_variables,
        state,
        triggered_propagators,
        entailed,
        propagator_infos,
    )
    return True, no_changes, utrail_sz


@njit(cache=True, inline="always")
def schedule_if_copies_disagree(
    skip_prop_idx: int,
    prop_var_start: int,
    prop_var_end: int,
    prop_domains: NDArray,
    propagator_variables: NDArray,
    state: NDArray,
    triggered_propagators: NDArray,
    entailed: NDArray,
    propagator_infos: NDArray,
) -> None:
    """
    Schedules an idempotent propagator again when a copy that it wrote is not equal to the bounds after the write-back
    of its copies.

    The write-back intersects the copies, so a wider copy means that the propagator did not see its new bounds.

    :param skip_prop_idx: the propagator whose domains these are when it is idempotent; -1 when it is not, and then
                          nothing is done, because its own writes already scheduled it
    :type skip_prop_idx: int
    :param prop_var_start: where the propagator's variables start in propagator_variables
    :type prop_var_start: int
    :param prop_var_end: where they end
    :type prop_var_end: int
    :param prop_domains: the domains computed by the propagator
    :type prop_domains: NDArray
    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param state: all the backtrackable state, with the bounds after the write-back
    :type state: NDArray
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray
    """
    if skip_prop_idx >= 0 and not entailed[skip_prop_idx]:
        for var_idx in range(prop_var_end - prop_var_start):
            cell_idx = propagator_variables[prop_var_start + var_idx] << 1
            if (
                state[cell_idx] != prop_domains[var_idx, DOMAIN_MIN]
                or state[cell_idx | 1] != prop_domains[var_idx, DOMAIN_MAX]
            ):
                buckets_add(
                    triggered_propagators,
                    propagator_infos[skip_prop_idx, INFO_PRIORITY],
                    skip_prop_idx,
                    STORAGE_OFFSET + len(propagator_infos),
                )
                break


@njit(cache=True, inline="always")
def update_propagators(
    state: NDArray,
    triggered_propagators: NDArray,
    entailed: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
    variable: int,
    events: int,
    skip_prop_idx: int,
) -> None:
    """
    Schedules the propagators that the events on a variable trigger.

    An entailed or queued propagator is not scheduled. Neither is skip_prop_idx: the idempotent propagator that raised
    the events. The other callers pass -1. Nor is a propagator whose guard of the variable tells that a call would
    change nothing (see nucs.propagators.guards).

    :param state: the state, which already has the change: the domains, and the guards of the propagators
    :type state: NDArray
    :param triggered_propagators: the propagation queue
    :type triggered_propagators: NDArray
    :param entailed: whether each propagator is entailed
    :type entailed: NDArray
    :param triggers: the propagators to wake, grouped by (variable, event mask), then the cells of the guard of each one
                     (see Problem.init_triggers)
    :type triggers: NDArray
    :param triggers_offsets: the offsets of each (variable, event mask) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray
    :param variable: the variable whose domain changed
    :type variable: int
    :param events: the events of the change, a mask of EVENT_MASK_*
    :type events: int
    :param skip_prop_idx: a propagator not to schedule, -1 for none
    :type skip_prop_idx: int
    """
    offset = (variable << EVENT_NB) | events
    membership_offset = STORAGE_OFFSET + len(propagator_infos)
    entry_nb = triggers_offsets[len(triggers_offsets) - 1]
    x_min = state[variable << 1]
    x_max = state[(variable << 1) | 1]
    for entry in range(triggers_offsets[np.uint64(offset)], triggers_offsets[np.uint64(offset + 1)]):
        prop_idx = triggers[np.uint64(entry)]
        if not (
            triggered_propagators[np.uint64(membership_offset + prop_idx)]
            or prop_idx == skip_prop_idx
            or entailed[np.uint64(prop_idx)]
        ):
            guard = triggers[np.uint64(entry_nb + entry)]
            if guard < 0:
                # a local guard: the third part of triggers has the index of the cell that tells if it is valid
                guard = -guard if state[np.uint64(triggers[np.uint64(2 * entry_nb + entry)])] else 0
            if guard > 0 and x_min < (state[np.uint64(guard)] ^ GUARD_BIAS) and x_max > state[np.uint64(guard + 1)]:
                continue
            priority = propagator_infos[np.uint64(prop_idx), INFO_PRIORITY]
            buckets_add(triggered_propagators, priority, prop_idx, membership_offset)
