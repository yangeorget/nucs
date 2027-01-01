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

from nucs.constants import PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY, STATE_REPORT
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.counts import (
    SCAN_DONE,
    STATE_LIVE,
    STATE_LIVE_SET_REPORT,
    exclude_value,
    exclude_value_live_set,
    force_value,
    force_value_live_set,
    scan_count,
    scan_count_live_set,
)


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
    :param prop_state: this propagator's state block, whose first hint cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    a = int(parameters[0])
    c = int(parameters[1])
    count_min, count_max, stop = scan_count(domains, a, c, c)
    if stop != SCAN_DONE:
        return PROP_INCONSISTENCY
    changed = False
    if count_min == c:
        if count_max == c:
            return PROP_ENTAILMENT
        all_different, changed = exclude_value(domains, a)
        if all_different:
            return PROP_ENTAILMENT
    elif count_max == c:
        force_value(domains, a)
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit_no_refcount
def compute_domains_count_eq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i (x_i == a) = c`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is the first parameter, c is the second parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first hint cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    if len(prop_state) < STATE_LIVE + len(domains):
        return _compute_domains_count_eq_c_plain(domains, parameters, prop_state)
    a = int(parameters[0])
    c = int(parameters[1])
    live_nb, count_min, count_max, stop = scan_count_live_set(domains, prop_state, a, c, c)
    if stop != SCAN_DONE:
        return PROP_INCONSISTENCY
    changed = False
    if count_min == c:
        if count_max == c:
            return PROP_ENTAILMENT
        all_different, changed = exclude_value_live_set(domains, prop_state, live_nb, a)
        if all_different:
            return PROP_ENTAILMENT
    elif count_max == c:
        force_value_live_set(domains, prop_state, live_nb, a)
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_LIVE_SET_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY
