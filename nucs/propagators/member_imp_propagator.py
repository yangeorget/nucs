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
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.member_propagator import allowed_window


@njit_no_refcount
def compute_domains_member_imp(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the half reification :math:`b \\rightarrow x \\in \\{a_0, ..., a_{n-1}\\}`.

    When b is true, the bounds of x move to the allowed values; b becomes false when no allowed value is left. It never
    forces b true or removes the allowed values from x.

    :param domains: the domains of the variables, b is the first domain, x is the second domain
    :type domains: NDArray
    :param parameters: the allowed values, in strictly ascending order
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    if b[DOMAIN_MAX] == 0:  # b is false: the implication is true
        return PROP_ENTAILMENT
    lo, hi = allowed_window(x, parameters)
    if lo > hi:  # no allowed value is in range: b is false
        if b[DOMAIN_MIN] == 1:
            return PROP_INCONSISTENCY
        b[:] = 0
        return PROP_ENTAILMENT
    if b[DOMAIN_MIN] == 1:  # x is in the set: move the bounds to the ends of the window
        x[DOMAIN_MIN] = parameters[lo]
        x[DOMAIN_MAX] = parameters[hi]
    # x has as many values as the window: x is always in the set
    if hi - lo == x[DOMAIN_MAX] - x[DOMAIN_MIN]:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
