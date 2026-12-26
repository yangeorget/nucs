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

from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
    STATE_REPORT,
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.guards import guard_inner_value, guard_unbound


@njit_no_refcount
def compute_domains_linear_neq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i a_i * x_i \\neq a_{n}`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is an alias for parameters
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    factors = parameters[:-1]
    c = parameters[-1]
    n = len(factors)
    # sum_min and sum_max bound the expression; unbound is the only unbound variable with a factor (when unbound_count
    # == 1)
    sum_min = sum_max = 0
    unbound_count = 0
    unbound = -1
    for i in range(n):
        factor = factors[i]
        if factor == 0:
            continue
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        if factor > 0:
            sum_min += factor * x_min
            sum_max += factor * x_max
        else:
            sum_min += factor * x_max
            sum_max += factor * x_min
        if x_min < x_max:
            unbound_count += 1
            unbound = i
    # c is outside the range: the constraint always holds
    if c < sum_min or c > sum_max:
        return PROP_ENTAILMENT
    if unbound_count == 0:
        # the expression is fixed to c
        return PROP_INCONSISTENCY
    if unbound_count > 1:
        for i in range(n):
            if domains[i, DOMAIN_MIN] < domains[i, DOMAIN_MAX]:
                guard_unbound(prop_state, n, i, domains[i])
        prop_state[STATE_REPORT] = 0  # this path never writes a domain
        return PROP_CONSISTENCY
    # one unbound variable: its forbidden value is (c - rest) / factor, which can go only when it is on a bound
    factor = factors[unbound]
    rest = c
    for i in range(n):
        if i != unbound and factors[i] != 0:
            rest -= factors[i] * domains[i, DOMAIN_MIN]
    if rest % factor != 0:
        return PROP_ENTAILMENT
    v = rest // factor
    if domains[unbound, DOMAIN_MIN] == v:
        domains[unbound, DOMAIN_MIN] = v + 1
    elif domains[unbound, DOMAIN_MAX] == v:
        domains[unbound, DOMAIN_MAX] = v - 1
    else:
        guard_inner_value(prop_state, n, unbound, v)
        prop_state[STATE_REPORT] = 0  # this path never writes a domain
        return PROP_CONSISTENCY
    return PROP_ENTAILMENT
