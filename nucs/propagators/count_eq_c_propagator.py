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
from collections.abc import Sequence

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    LIVE_SET_MIN_ARITY,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)

STATE_LIVE_NB = 0  # trailed: the undetermined x_i, plus 1, so that 0 means "cold"
STATE_COUNT_MIN = 1  # trailed: the x_i fixed to a
STATE_REPORT = 2  # the change report: it must be the first hint cell
STATE_LIVE = 3  # the undetermined x_i are in the first STATE_LIVE_NB - 1 places

# How _scan_count_live_set stopped: at the end of the live set, or at a threshold.
SCAN_DONE = 0
SCAN_COUNT_MAX_BELOW = 1
SCAN_COUNT_MIN_ABOVE = 2


def get_state_count_eq_c(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: two trailed counters, the change report, and a permutation of the x_i whose
    live prefix holds the undetermined ones.

    The same layout as count_eq (see get_state_count_eq).

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (2, 1 + n)
    :rtype: tuple[int, int]
    """
    if n < LIVE_SET_MIN_ARITY:
        return 0, 1
    return 2, 1 + n


# inlined: a short constraint takes this path at each call
@njit(cache=True, inline="always")
def _compute_domains_count_eq_c_plain(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Scans all the variables: the plain path, for a propagator too narrow for a live set.

    Implements :math:`\\sum_i (x_i == a) = c`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is the first parameter, c is the second parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    a = int(parameters[0])
    c = int(parameters[1])
    count_max = len(domains)
    count_min = 0
    # the live path does this test before its scan
    if count_min > c or count_max < c:
        return PROP_INCONSISTENCY
    for domain in domains:
        domain_min = domain[DOMAIN_MIN]
        domain_max = domain[DOMAIN_MAX]
        if domain_min > a or domain_max < a:
            count_max -= 1
            if count_max < c:
                return PROP_INCONSISTENCY
        elif domain_min == a and domain_max == a:
            count_min += 1
            if count_min > c:
                return PROP_INCONSISTENCY
    if count_min == c:
        if count_max == c:
            return PROP_ENTAILMENT
        # no more domains can be equal to a
        all_different = True
        changed = False
        for domain in domains:
            domain_min = domain[DOMAIN_MIN]
            domain_max = domain[DOMAIN_MAX]
            if domain_min == a:
                if domain_max > a:
                    domain[DOMAIN_MIN] = a + 1
                    changed = True
            elif domain_min < a:
                if domain_max == a:
                    domain[DOMAIN_MAX] = a - 1
                    changed = True
                elif domain_max > a:
                    all_different = False
        if all_different:
            return PROP_ENTAILMENT
        if changed:
            return PROP_CONSISTENCY
    elif count_max == c:  # no more domains can be different from a
        for domain in domains:
            if domain[DOMAIN_MIN] <= a <= domain[DOMAIN_MAX]:
                domain[:] = a
        return PROP_ENTAILMENT
    prop_state[0] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit(cache=True)
def compute_domains_count_eq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i (x_i == a) = c`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is the first parameter, c is the second parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    if len(prop_state) < STATE_LIVE + len(domains):
        return _compute_domains_count_eq_c_plain(domains, parameters, prop_state)
    a = int(parameters[0])
    c = int(parameters[1])
    n = len(domains)
    live_nb, count_min = _load_count_live_set(prop_state, n)
    count_max = count_min + live_nb
    # count_min only rises in a branch and count_max only falls, so a carried count can prove the constraint false
    # before the scan
    if count_min > c or count_max < c:
        return PROP_INCONSISTENCY
    live_nb, count_min, count_max, stop = _scan_count_live_set(
        domains, prop_state, a, live_nb, count_min, count_max, c, c
    )
    if stop != SCAN_DONE:
        return PROP_INCONSISTENCY
    if count_min == c:
        if count_max == c:
            return PROP_ENTAILMENT
        # no more domains can be equal to a
        all_different = True
        changed = False
        for k in range(live_nb):
            domain = domains[prop_state[STATE_LIVE + k]]
            if domain[DOMAIN_MIN] == a:  # live, so its max is above a
                domain[DOMAIN_MIN] = a + 1
                changed = True
            elif domain[DOMAIN_MAX] == a:  # live, so its min is below a
                domain[DOMAIN_MAX] = a - 1
                changed = True
            else:  # a is inside the domain
                all_different = False
        if all_different:
            return PROP_ENTAILMENT
        if changed:
            return PROP_CONSISTENCY
    elif count_max == c:  # no more domains can be different from a
        for k in range(live_nb):
            domains[prop_state[STATE_LIVE + k]][:] = a
        return PROP_ENTAILMENT
    prop_state[STATE_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def _load_count_live_set(prop_state: NDArray, n: int) -> tuple[int, int]:
    """
    Loads the live set of a count_*_c propagator: the number of the undetermined x_i, and count_min.

    A cold block (zero at init and after a restart) gets the identity permutation and count_min = 0.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param n: the number of variables
    :type n: int

    :return: the number of the undetermined x_i, and the number of the x_i fixed to a
    :rtype: tuple[int, int]
    """
    live_nb = prop_state[STATE_LIVE_NB]
    if live_nb == 0:
        for i in range(n):
            prop_state[STATE_LIVE + i] = i
        return n, 0
    return live_nb - 1, prop_state[STATE_COUNT_MIN]


@njit(cache=True, inline="always")
def _scan_count_live_set(
    domains: NDArray,
    prop_state: NDArray,
    a: int,
    live_nb: int,
    count_min: int,
    count_max: int,
    count_max_low: int,
    count_min_high: int,
) -> tuple[int, int, int, int]:
    """
    Scans the undetermined x_i of a count_*_c propagator, and saves the live set.

    An x_i that excludes a, or that is fixed to a, leaves the live prefix: it is swapped past its end. The scan stops
    as soon as count_max falls below count_max_low or count_min rises above count_min_high: each propagator maps these
    two stops to its own status.

    :param domains: the domains of the variables
    :type domains: NDArray
    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param a: the counted value
    :type a: int
    :param live_nb: the number of the undetermined x_i
    :type live_nb: int
    :param count_min: the number of the x_i fixed to a
    :type count_min: int
    :param count_max: the number of the x_i that can be a
    :type count_max: int
    :param count_max_low: the scan stops when count_max falls below this value
    :type count_max_low: int
    :param count_min_high: the scan stops when count_min rises above this value
    :type count_min_high: int

    :return: live_nb, count_min, count_max, and SCAN_DONE, SCAN_COUNT_MAX_BELOW or SCAN_COUNT_MIN_ABOVE
    :rtype: tuple[int, int, int, int]
    """
    stop = SCAN_DONE
    k = 0
    while k < live_nb:
        i = prop_state[STATE_LIVE + k]
        domain = domains[i]
        domain_min = domain[DOMAIN_MIN]
        domain_max = domain[DOMAIN_MAX]
        if domain_min > a or domain_max < a:
            count_max -= 1
            live_nb -= 1
            prop_state[STATE_LIVE + k] = prop_state[STATE_LIVE + live_nb]
            prop_state[STATE_LIVE + live_nb] = i
            if count_max < count_max_low:
                stop = SCAN_COUNT_MAX_BELOW
                break
        elif domain_min == a and domain_max == a:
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
