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
    EVENT_MASK_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
    STATE_REPORT,
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.linear_leq_c_propagator import LINEAR_RELATION_GEQ, LINEAR_TERMS_ONES, explain_linear


@njit(cache=True)
def get_triggers_sum_geq_c(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers for this propagator.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index
    :type variable: int
    :param parameters: the parameters
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MAX


@njit_no_refcount
def compute_domains_sum_geq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i x_i >= c`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    sum_min = sum_max = -int(parameters[0])
    unbound_count = 0
    for i in range(n):
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        sum_min += x_min
        sum_max += x_max
        if x_min < x_max:
            unbound_count += 1
    if sum_min >= 0:
        return PROP_ENTAILMENT
    if unbound_count == 0:
        return PROP_INCONSISTENCY
    changed = False
    for i in range(n):
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        if x_min == x_max:
            continue
        new_min = x_max - sum_max
        if new_min > x_min:
            domains[i, DOMAIN_MIN] = new_min
            changed = True
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    if unbound_count == 1:
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_sum_geq_c(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of sum(x_i) >= c.

    :param domains: the bounds that the call read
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
    return explain_linear(domains, parameters, LINEAR_TERMS_ONES, LINEAR_RELATION_GEQ, var_idx, side, value, out)
