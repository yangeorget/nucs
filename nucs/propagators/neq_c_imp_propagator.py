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
def compute_domains_neq_c_imp(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the half reification :math:`b \\rightarrow x \\neq c` for a constant c.

    It enforces x != c when b is true, and b false when x = c is forced; it never forces b true or fixes x to c.

    :param domains: the domains of the variables, b is the first domain, x the second
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    c = int(parameters[0])
    if b[DOMAIN_MAX] == 0:  # b is false: the implication is true
        return PROP_ENTAILMENT
    if x[DOMAIN_MIN] > c or x[DOMAIN_MAX] < c:  # x != c is entailed: the implication holds
        return PROP_ENTAILMENT
    if b[DOMAIN_MIN] == 1:  # b is true: x != c (only a bound can remove c)
        if x[DOMAIN_MIN] == c:
            if x[DOMAIN_MAX] == c:  # x = c: a step past an int32 limit overflows
                return PROP_INCONSISTENCY
            x[DOMAIN_MIN] = c + 1
        elif x[DOMAIN_MAX] == c:
            x[DOMAIN_MAX] = c - 1
        if x[DOMAIN_MIN] > c or x[DOMAIN_MAX] < c:
            return PROP_ENTAILMENT
        return PROP_CONSISTENCY
    # b is free: only the contrapositive can fire
    if x[DOMAIN_MIN] == c and x[DOMAIN_MAX] == c:  # x = c is forced: b is false
        b[:] = 0
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
