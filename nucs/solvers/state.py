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

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import EVENT_MASK_GROUND, EVENT_MASK_MAX, EVENT_MASK_MIN, EVENT_MASK_NONE
from nucs.numba_helper import njit_no_refcount

# The undo trail entries that one call of tighten_at can write: the two bounds and the unbound count. The solver sizes
# the undo trail from it: keep it in step with tighten_at.
TIGHTENING_UTRAIL_ENTRY_NB = 3


@njit(cache=True, inline="always")
def unbound_index(state: NDArray) -> int:
    """
    Returns the index of the unbound-variable count, the last cell of the state.

    At the end, so that its index does not depend on the number of propagators.

    :param state: all the backtrackable state
    :type state: NDArray

    :return: the index of the count in state
    :rtype: int
    """
    return len(state) - 1


@njit(cache=True, inline="always")
def utrail_push(utrail_log: NDArray, utrail_indices: NDArray, utrail_sz: int, cell_idx: int, old: int) -> int:
    """
    Records the old value of a cell and its position, with no test.

    For a caller that already knows that the entry is needed: an entailment flag changes only once per choice point. The
    position is recorded, so that utrail_undo clears it.

    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per cell
    :type utrail_indices: NDArray
    :param utrail_sz: the number of entries currently on the undo trail
    :type utrail_sz: int
    :param cell_idx: the index of the cell in state
    :type cell_idx: int
    :param old: the value currently in that cell
    :type old: int

    :return: the new undo trail size
    :rtype: int
    """
    entry = np.uint64(utrail_sz)
    utrail_log[entry, 0] = cell_idx
    utrail_log[entry, 1] = old
    utrail_indices[np.uint64(cell_idx)] = utrail_sz
    return utrail_sz + 1


@njit(cache=True, inline="always")
def utrail_set(
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    cell_idx: int,
    old: int,
    value: int,
) -> int:
    """
    Writes a cell of the state, and records its old value if this choice point did not already.

    The rule: a write can skip the undo trail only when the trail has a live entry for this cell at or above the mark of
    the choice point. An extra entry is safe (the undo is LIFO); a missing one corrupts the state.

    utrail_undo clears the position of each popped entry, so a stale position is always -1, and the barrier needs no
    extra read to check the owner of the entry. The rule is positional, so there is no generation counter to forget.
    Only the lower half of the range test decides today; the upper half protects against a future pop that does not
    clear.

    The caller passes and gets the undo trail size, so that it stays in a register.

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
    :param cell_idx: the index of the cell in state
    :type cell_idx: int
    :param old: the value currently in that cell, which every caller has already had to read
    :type old: int
    :param value: the value to write
    :type value: int

    :return: the new undo trail size
    :rtype: int
    """
    entry = utrail_indices[np.uint64(cell_idx)]
    if not mark <= entry < utrail_sz:  # no entry for this cell at this choice point
        utrail_sz = utrail_push(utrail_log, utrail_indices, utrail_sz, cell_idx, old)
    state[np.uint64(cell_idx)] = value
    return utrail_sz


@njit_no_refcount
def utrail_undo(state: NDArray, utrail_log: NDArray, utrail_indices: NDArray, utrail_top: NDArray, mark: int) -> None:
    """
    Restores each cell that the undo trail recorded since a mark, and clears their positions.

    One loop for all the cells: the bounds, the unbound count and the entailment flags are cells of one array. A cleared
    position is -1, which no range test accepts, so the barrier can trust a position in range.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_indices: the index of the last undo trail entry per cell
    :type utrail_indices: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param mark: the undo trail size to restore to
    :type mark: int
    """
    idx = utrail_top[0]
    while idx > mark:
        idx -= 1
        entry = np.uint64(idx)
        cell_idx = np.uint64(utrail_log[entry, 0])
        state[cell_idx] = utrail_log[entry, 1]
        utrail_indices[cell_idx] = -1
    utrail_top[0] = mark


@njit(cache=True, inline="always")
def tighten_at(
    state: NDArray,
    utrail_log: NDArray,
    utrail_indices: NDArray,
    mark: int,
    utrail_sz: int,
    variable: int,
    new_min: int,
    new_max: int,
) -> tuple[int, int]:
    """
    Writes the domain of a variable and returns the events of the write; the caller passes and gets the undo trail size.

    This is the only place where a domain is written, so the groundness test, the unbound count and the write barrier
    are always consistent.

    The propagation loop calls this for each variable of each propagator: with the size in a register, a narrowed bound
    needs no load and store. A caller outside that loop loads the size before and stores it after.

    The caller schedules the propagators (update_propagators), and tests for an empty domain: the propagation loop never
    empties a domain, so it does not pay for the test.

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
    :param variable: the variable
    :type variable: int
    :param new_min: the new min of the domain
    :type new_min: int
    :param new_max: the new max of the domain
    :type new_max: int

    :return: the events triggered by the write and the new undo trail size
    :rtype: Tuple[int, int]
    """
    # the barrier is per bound: a guard per variable would skip the second write of a choice point and never restore it
    cell_idx = variable << 1
    old_min = state[cell_idx]
    old_max = state[cell_idx | 1]
    events = EVENT_MASK_NONE
    if old_min != new_min:
        utrail_sz = utrail_set(state, utrail_log, utrail_indices, mark, utrail_sz, cell_idx, old_min, new_min)
        events = EVENT_MASK_MIN
    if old_max != new_max:
        utrail_sz = utrail_set(state, utrail_log, utrail_indices, mark, utrail_sz, cell_idx | 1, old_max, new_max)
        events |= EVENT_MASK_MAX
    if events != EVENT_MASK_NONE and old_min != old_max and new_min == new_max:
        events |= EVENT_MASK_GROUND
        unbound_idx = unbound_index(state)
        old_unbound = state[np.uint64(unbound_idx)]
        utrail_sz = utrail_set(
            state, utrail_log, utrail_indices, mark, utrail_sz, unbound_idx, old_unbound, old_unbound - 1
        )
    return events, utrail_sz
