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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY
from nucs.propagators.comparisons import filter_neq
from nucs.propagators.guards import guard_inner_value, guard_unbound


@njit(cache=True)
def compute_domains_neq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x \\neq y`.

    :param domains: the domains of the variables, x is the first domain, y the second
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guards of x and y
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    x = domains[0]
    y = domains[1]
    status = filter_neq(x, y)
    if status == PROP_CONSISTENCY:
        if x[DOMAIN_MIN] == x[DOMAIN_MAX]:
            guard_inner_value(prop_state, 2, 1, x[DOMAIN_MIN])
        elif y[DOMAIN_MIN] == y[DOMAIN_MAX]:
            guard_inner_value(prop_state, 2, 0, y[DOMAIN_MIN])
        else:
            guard_unbound(prop_state, 2, 0, x)
            guard_unbound(prop_state, 2, 1, y)
    return status
