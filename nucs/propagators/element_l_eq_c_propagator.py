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
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.element_l_eq_propagator import STATE_ELEMENT_REPORT, explain_element, guard_element


@njit_no_refcount
def compute_domains_element_l_eq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Enforces :math:`l_i = c`.

    :param domains: the domains of the variables, l is the list of the first n-1 domains, i is the last domain
    :type domains: NDArray
    :param parameters: the parameters of the propagator, c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose cells are STATE_ELEMENT_*, then the guards
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    l = domains[:-1]
    i = domains[-1]
    c = int(parameters[0])
    # only i can narrow before the write to l, so a copy of its bounds gives the change report
    old_i_min = i[DOMAIN_MIN]
    old_i_max = i[DOMAIN_MAX]
    i[DOMAIN_MIN] = max(i[DOMAIN_MIN], 0)
    i[DOMAIN_MAX] = min(i[DOMAIN_MAX], len(l) - 1)
    if i[DOMAIN_MIN] > i[DOMAIN_MAX]:
        return PROP_INCONSISTENCY  # no index of l is left
    non_intersecting_idx = -1
    for idx in range(i[DOMAIN_MIN], i[DOMAIN_MAX] + 1):
        if c < l[idx, DOMAIN_MIN] or c > l[idx, DOMAIN_MAX]:
            if non_intersecting_idx == -1:
                non_intersecting_idx = idx
            if idx == i[DOMAIN_MIN]:
                i[DOMAIN_MIN] += 1
        else:
            non_intersecting_idx = -1
    if non_intersecting_idx >= 0:
        i[DOMAIN_MAX] = non_intersecting_idx - 1
        if i[DOMAIN_MAX] < i[DOMAIN_MIN]:
            return PROP_INCONSISTENCY
    if i[DOMAIN_MIN] == i[DOMAIN_MAX]:
        l[i[DOMAIN_MIN]] = c
        return PROP_ENTAILMENT
    if i[DOMAIN_MIN] == old_i_min and i[DOMAIN_MAX] == old_i_max:
        prop_state[STATE_ELEMENT_REPORT] = 0  # no write: the engine skips the scan
    guard_element(prop_state, len(domains), len(l), i, c, c, i[DOMAIN_MIN], i[DOMAIN_MAX])
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_element_l_eq_c(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of l[i] = c, where l and i are variables and c is a constant.

    :param domains: the bounds that the call read: l, then i
    :type domains: NDArray
    :param parameters: c
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    return explain_element(domains, parameters, False, True, var_idx, side, value, out)
