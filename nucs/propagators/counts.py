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
The state block and the steps of the propagators that count the variables equal to a value a: count_eq, count_eq_c,
count_geq_c and count_leq_c.

count_min is the number of the x_i fixed to a, and count_max is the number of the x_i that can be a. An x_i is
undetermined while a is in its domain and it is not fixed to a.

Each step has two forms, with a different cost: one reads all the x_i, and one (*_live_set) reads only the undetermined
ones. LIVE_SET_MIN_ARITY tells from which arity a propagator has a live set.
"""

from collections.abc import Sequence

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, LIVE_SET_MIN_ARITY

STATE_LIVE_NB = 0  # trailed: the undetermined x_i, plus 1, so that 0 means "cold"
STATE_COUNT_MIN = 1  # trailed: the x_i fixed to a
STATE_LIVE_SET_REPORT = 2  # the change report: it must be the first hint cell
STATE_LIVE = 3  # the undetermined x_i are in the first STATE_LIVE_NB - 1 places

# How a scan stopped: at the end of the x_i, or at a threshold.
SCAN_DONE = 0
SCAN_COUNT_MAX_BELOW = 1
SCAN_COUNT_MIN_ABOVE = 2


def get_state_count(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: two trailed counters, the change report, and a permutation of the x_i whose
    live prefix holds the undetermined ones.

    Domains only narrow, so an x_i that is no longer undetermined does not come back in the branch.

    Only the size of the live prefix is trailed: a leaving x_i is swapped to the end of the prefix, so restoring the
    size restores the set. count_max is count_min + live_nb, so the trailed prefix has only two cells.

    :param n: the number of variables; count_eq has one x_i less, and does not use the last cell
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (2, 1 + n), or (0, 1) when the propagator is too narrow for a live set
    :rtype: tuple[int, int]
    """
    if n < LIVE_SET_MIN_ARITY:
        return 0, 1
    return 2, 1 + n


@njit(cache=True, inline="always")
def scan_count(x: NDArray, a: int, count_max_low: int, count_min_high: int) -> tuple[int, int, int]:
    """
    Counts the x_i that can be a, and those fixed to a.

    The scan stops as soon as count_max is below count_max_low or count_min is above count_min_high: each propagator maps
    these two stops to its own status. When it does not stop, count_max_low <= count_max and count_min <= count_min_high.

    :param x: the domains of the x_i
    :type x: NDArray
    :param a: the counted value
    :type a: int
    :param count_max_low: the scan stops when count_max is below this value
    :type count_max_low: int
    :param count_min_high: the scan stops when count_min is above this value
    :type count_min_high: int

    :return: count_min, count_max, and SCAN_DONE, SCAN_COUNT_MAX_BELOW or SCAN_COUNT_MIN_ABOVE
    :rtype: tuple[int, int, int]
    """
    count_min = 0
    count_max = len(x)
    if count_max < count_max_low:
        return count_min, count_max, SCAN_COUNT_MAX_BELOW
    if count_min > count_min_high:
        return count_min, count_max, SCAN_COUNT_MIN_ABOVE
    for x_i in x:
        x_i_min = x_i[DOMAIN_MIN]
        x_i_max = x_i[DOMAIN_MAX]
        if x_i_min > a or x_i_max < a:  # a is not in the domain
            count_max -= 1
            if count_max < count_max_low:
                return count_min, count_max, SCAN_COUNT_MAX_BELOW
        elif x_i_min == a and x_i_max == a:
            count_min += 1
            if count_min > count_min_high:
                return count_min, count_max, SCAN_COUNT_MIN_ABOVE
    return count_min, count_max, SCAN_DONE


@njit(cache=True, inline="always")
def scan_count_live_set(
    x: NDArray, prop_state: NDArray, a: int, count_max_low: int, count_min_high: int
) -> tuple[int, int, int, int]:
    """
    Does the same as scan_count, but reads only the undetermined x_i, and saves the live set.

    An x_i that excludes a, or that is fixed to a, leaves the live prefix: it is swapped past its end, so the scan gets
    shorter in the branch. In a branch, count_min only rises and count_max only falls, so the counts of the previous call
    can stop the scan before it starts.

    :param x: the domains of the x_i
    :type x: NDArray
    :param prop_state: the state block of the propagator; when it is cold (zero at init and after a restart), all the x_i
        are live
    :type prop_state: NDArray
    :param a: the counted value
    :type a: int
    :param count_max_low: the scan stops when count_max is below this value
    :type count_max_low: int
    :param count_min_high: the scan stops when count_min is above this value
    :type count_min_high: int

    :return: live_nb, count_min, count_max, and SCAN_DONE, SCAN_COUNT_MAX_BELOW or SCAN_COUNT_MIN_ABOVE
    :rtype: tuple[int, int, int, int]
    """
    if prop_state[STATE_LIVE_NB] == 0:  # cold
        live_nb = len(x)
        count_min = 0
        for i in range(live_nb):
            prop_state[STATE_LIVE + i] = i
    else:
        live_nb = prop_state[STATE_LIVE_NB] - 1
        count_min = prop_state[STATE_COUNT_MIN]
    count_max = count_min + live_nb
    if count_max < count_max_low:
        return live_nb, count_min, count_max, SCAN_COUNT_MAX_BELOW
    if count_min > count_min_high:
        return live_nb, count_min, count_max, SCAN_COUNT_MIN_ABOVE
    stop = SCAN_DONE
    k = 0
    while k < live_nb:
        i = prop_state[STATE_LIVE + k]
        x_i = x[i]
        x_i_min = x_i[DOMAIN_MIN]
        x_i_max = x_i[DOMAIN_MAX]
        if x_i_min > a or x_i_max < a:  # a is not in the domain
            count_max -= 1
            live_nb -= 1
            prop_state[STATE_LIVE + k] = prop_state[STATE_LIVE + live_nb]
            prop_state[STATE_LIVE + live_nb] = i
            if count_max < count_max_low:
                stop = SCAN_COUNT_MAX_BELOW
                break
        elif x_i_min == a and x_i_max == a:
            count_min += 1
            live_nb -= 1
            prop_state[STATE_LIVE + k] = prop_state[STATE_LIVE + live_nb]
            prop_state[STATE_LIVE + live_nb] = i
            if count_min > count_min_high:
                stop = SCAN_COUNT_MIN_ABOVE
                break
        else:
            k += 1
    prop_state[STATE_LIVE_NB] = live_nb + 1
    prop_state[STATE_COUNT_MIN] = count_min
    return live_nb, count_min, count_max, stop


@njit(cache=True, inline="always")
def exclude_value(x: NDArray, a: int) -> tuple[bool, bool]:
    """
    Removes a from the domains of the x_i that are not fixed to a, when a is a bound: no more x_i can be equal to a.

    :param x: the domains of the x_i
    :type x: NDArray
    :param a: the counted value
    :type a: int

    :return: True when no undetermined x_i is left, and True when a domain changed
    :rtype: tuple[bool, bool]
    """
    all_different = True
    changed = False
    for x_i in x:
        x_i_min = x_i[DOMAIN_MIN]
        x_i_max = x_i[DOMAIN_MAX]
        if x_i_min == a:
            if x_i_max > a:
                x_i[DOMAIN_MIN] = a + 1
                changed = True
        elif x_i_min < a:
            if x_i_max == a:
                x_i[DOMAIN_MAX] = a - 1
                changed = True
            elif x_i_max > a:
                all_different = False
    return all_different, changed


@njit(cache=True, inline="always")
def exclude_value_live_set(x: NDArray, prop_state: NDArray, live_nb: int, a: int) -> tuple[bool, bool]:
    """
    Does the same as exclude_value, but reads only the undetermined x_i.

    :param x: the domains of the x_i
    :type x: NDArray
    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param live_nb: the number of the undetermined x_i
    :type live_nb: int
    :param a: the counted value
    :type a: int

    :return: True when no undetermined x_i is left, and True when a domain changed
    :rtype: tuple[bool, bool]
    """
    all_different = True
    changed = False
    for k in range(live_nb):
        x_i = x[prop_state[STATE_LIVE + k]]
        if x_i[DOMAIN_MIN] == a:  # live, so its max is above a
            x_i[DOMAIN_MIN] = a + 1
            changed = True
        elif x_i[DOMAIN_MAX] == a:  # live, so its min is below a
            x_i[DOMAIN_MAX] = a - 1
            changed = True
        else:  # a is inside the domain
            all_different = False
    return all_different, changed


@njit(cache=True, inline="always")
def force_value(x: NDArray, a: int) -> None:
    """
    Fixes to a each x_i that can be a: no more x_i can be different from a.

    :param x: the domains of the x_i
    :type x: NDArray
    :param a: the counted value
    :type a: int
    """
    for x_i in x:
        if x_i[DOMAIN_MIN] <= a <= x_i[DOMAIN_MAX]:
            x_i[:] = a


@njit(cache=True, inline="always")
def force_value_live_set(x: NDArray, prop_state: NDArray, live_nb: int, a: int) -> None:
    """
    Does the same as force_value, but reads only the undetermined x_i.

    :param x: the domains of the x_i
    :type x: NDArray
    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param live_nb: the number of the undetermined x_i
    :type live_nb: int
    :param a: the counted value
    :type a: int
    """
    for k in range(live_nb):
        x[prop_state[STATE_LIVE + k]][:] = a
