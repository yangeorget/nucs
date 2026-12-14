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
    EVENT_MASK_MIN_MAX,
    LIVE_SET_MIN_ARITY,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)

STATE_LIVE_NB = 0  # trailed: how many x_i are still undetermined, biased by 1 so 0 reads as "cold"
STATE_COUNT_MIN = 1  # trailed: how many x_i are already fixed to a
STATE_REPORT = 2  # the engine's change-report cell, which must be the first cell of the hint suffix
STATE_LIVE = 3  # the live permutation: the undetermined x_i occupy its first STATE_LIVE_NB - 1 places


def get_state_count_eq_c(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: two trailed counters, the change-report cell, and a
    permutation of the x_i whose live prefix is the ones still undetermined.

    Laid out exactly like count_eq's. See get_state_count_eq for why only the size of the live prefix is
    trailed and why count_max is derived rather than stored.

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


def get_complexity_count_eq_c(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return n


@njit(cache=True)
def get_triggers_count_eq_c(n: int, variable: int, parameters: NDArray) -> int:
    """
    This propagator is triggered whenever there is a change in the domain of a variable.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


# inlined into the dispatch above: the narrow path is the one a short constraint takes on every
# call, and the call itself was measurable against it
@njit(cache=True, inline="always")
def _compute_domains_count_eq_c_plain(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Scans every variable: the plain path, for a propagator too narrow to carry a live set.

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
    # the test that the live path makes before its scan: the scan tests a count only when a domain moves it, so a c
    # outside 0..n reached no test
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
        # we cannot have more domains equal to a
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
    elif count_max == c:  # we cannot have more domains different from a
        for domain in domains:
            if domain[DOMAIN_MIN] <= a <= domain[DOMAIN_MAX]:
                domain[:] = a
        return PROP_ENTAILMENT
    prop_state[0] = 0  # nothing written: the engine can skip the write-back scan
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
    live_nb = prop_state[STATE_LIVE_NB]
    if live_nb == 0:  # cold: a zeroed block, which is what the solver allocates and what a restart restores
        for i in range(n):
            prop_state[STATE_LIVE + i] = i
        live_nb = n
        count_min = 0
    else:
        live_nb -= 1  # stored biased by 1
        count_min = prop_state[STATE_COUNT_MIN]
    count_max = count_min + live_nb
    # count_min only rises down a branch and count_max only falls, so either carried count can put the
    # constraint out of reach on its own, before anything is scanned
    if count_min > c or count_max < c:
        return PROP_INCONSISTENCY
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
            if count_max < c:
                prop_state[STATE_LIVE_NB] = live_nb + 1
                prop_state[STATE_COUNT_MIN] = count_min
                return PROP_INCONSISTENCY
        elif domain_min == a and domain_max == a:
            count_min += 1
            live_nb -= 1
            prop_state[STATE_LIVE + k] = prop_state[STATE_LIVE + live_nb]
            prop_state[STATE_LIVE + live_nb] = i
            if count_min > c:
                prop_state[STATE_LIVE_NB] = live_nb + 1
                prop_state[STATE_COUNT_MIN] = count_min
                return PROP_INCONSISTENCY
        else:
            k += 1
    prop_state[STATE_LIVE_NB] = live_nb + 1
    prop_state[STATE_COUNT_MIN] = count_min
    if count_min == c:
        if count_max == c:
            return PROP_ENTAILMENT
        # we cannot have more domains equal to a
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
            else:  # a is strictly inside, so this domain cannot be pushed off it
                all_different = False
        if all_different:
            return PROP_ENTAILMENT
        if changed:
            return PROP_CONSISTENCY
    elif count_max == c:  # we cannot have more domains different from a
        for k in range(live_nb):
            domains[prop_state[STATE_LIVE + k]][:] = a
        return PROP_ENTAILMENT
    prop_state[STATE_REPORT] = 0  # nothing written: the engine can skip the write-back scan
    return PROP_CONSISTENCY
