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
)


@njit(cache=True)
def compute_domains_eq_imp(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the half reification :math:`b \\rightarrow x = y`.

    It enforces x = y when b is true, and b false when x and y are disjoint; it never forces b true or separates x and
    y.

    :param domains: the domains of the variables, b is the first domain, x the second, y the third
    :type domains: NDArray
    :param parameters: unused
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    y = domains[2]
    if b[DOMAIN_MAX] == 0:  # b is false: the implication is true
        return PROP_ENTAILMENT
    if b[DOMAIN_MIN] == 1:  # b is true: x = y
        new_min = max(x[DOMAIN_MIN], y[DOMAIN_MIN])
        new_max = min(x[DOMAIN_MAX], y[DOMAIN_MAX])
        if new_min > new_max:
            return PROP_INCONSISTENCY
        x[DOMAIN_MIN] = y[DOMAIN_MIN] = new_min
        x[DOMAIN_MAX] = y[DOMAIN_MAX] = new_max
        return PROP_ENTAILMENT if new_min == new_max else PROP_CONSISTENCY
    # b is free: only the contrapositive can fire
    if x[DOMAIN_MAX] < y[DOMAIN_MIN] or y[DOMAIN_MAX] < x[DOMAIN_MIN]:  # x = y is impossible: b is false
        b[:] = 0
        return PROP_ENTAILMENT
    if (
        x[DOMAIN_MIN] == x[DOMAIN_MAX] and y[DOMAIN_MIN] == y[DOMAIN_MAX] and x[DOMAIN_MIN] == y[DOMAIN_MIN]
    ):  # x = y is entailed: the implication holds
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
