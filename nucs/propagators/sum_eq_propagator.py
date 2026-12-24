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

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
    STATE_REPORT,
)
from nucs.propagators.linear_leq_c_propagator import LINEAR_RELATION_EQ, LINEAR_TERMS_SUM_EQ, explain_linear


@njit(cache=True)
def compute_domains_sum_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i x_i = x_{n-1}`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains) - 1
    y_min = domains[-1, DOMAIN_MIN]
    y_max = domains[-1, DOMAIN_MAX]
    domain_sum_min = -y_min
    domain_sum_max = -y_max
    unbound_count = 0 if y_min == y_max else 1
    for i in range(n):
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        domain_sum_min += x_max
        domain_sum_max += x_min
        if x_min < x_max:
            unbound_count += 1
    if unbound_count == 0:
        return PROP_ENTAILMENT if domain_sum_min == 0 else PROP_INCONSISTENCY
    changed = False
    for i in range(n):
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        if x_min == x_max:
            continue
        new_min = x_max - domain_sum_min
        new_max = x_min - domain_sum_max
        if new_min > x_min:
            domains[i, DOMAIN_MIN] = new_min
            changed = True
        if new_max < x_max:
            domains[i, DOMAIN_MAX] = new_max
            changed = True
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    if y_min < y_max:
        new_min = y_max + domain_sum_max
        new_max = y_min + domain_sum_min
        if new_min > y_min:
            domains[-1, DOMAIN_MIN] = new_min
            changed = True
        if new_max < y_max:
            domains[-1, DOMAIN_MAX] = new_max
            changed = True
        if domains[-1, DOMAIN_MIN] > domains[-1, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    if unbound_count == 1:
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_sum_eq(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of x_0 + ... + x_{n-2} = x_{n-1}.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: unused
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
    return explain_linear(domains, parameters, LINEAR_TERMS_SUM_EQ, LINEAR_RELATION_EQ, var_idx, side, value, out)
